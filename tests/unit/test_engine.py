"""Test posterior sampling, link constraints and input validation."""

from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from math import inf, log
import unittest

import numpy as np
from numba import njit

from linkage import LinkResult, link


@njit
def flat_prior(theta):
    """No unknown parameters in the discrete example."""
    return 0.0


@njit
def group_score(rows, partners, theta, data):
    """A weighted assignment with an extra term coupling two copies."""
    weights, = data
    score = 0.0
    for i in range(len(rows)):
        score += log(weights[rows[i], partners[i]])
    if len(rows) == 2 and partners[0] + partners[1] == 3:
        score += log(5.0)
    return score


@njit
def binary_prior(theta):
    """Allow a probability and an auxiliary parameter sampled by a callback."""
    if 0 < theta[0] < 1 and 0 < theta[1] < 1:
        return 0.0
    return -inf


@njit
def binary_likelihood(rows, partners, theta, data):
    """Count each group exactly once, even when it has several known rows."""
    if not 0 < theta[0] < 1:
        raise AssertionError("The prior must screen invalid proposals")
    outcomes, = data
    return log(theta[0]) if outcomes[rows[0]] else log(1 - theta[0])


@njit
def draw_auxiliary(theta, links, groups, data):
    """Exercise Numba's RNG and leave the first coordinate to the engine."""
    if groups.max() != 3 or groups.min() != 0 or groups[0] != groups[2]:
        raise AssertionError("Expected four dense group labels")
    theta[1] = np.random.random()
    return np.array([False, True])


class EngineTest(unittest.TestCase):
    def test_exact_discrete_posterior(self):
        """Enumerate every valid assignment and check empirical link frequencies."""
        weights = np.array([[1., 2., 4., 3.], [2., 1., 3., 1.], [3., 1., 2., 2.]])
        exact = np.zeros_like(weights)
        for x, y, z in permutations(range(4), 3):
            mass = weights[0, x] * weights[1, y] * weights[2, z]
            if x + z == 3:
                mass *= 5
            exact[np.arange(3), [x, y, z]] += mass
        exact /= exact.sum(axis=1, keepdims=True)

        # Interleaved copies exercise local row positions and immediate reuse
        # of B rows freed by an earlier update in the same sweep.
        result = link(group_score, flat_prior, (weights,), 3, 4, [], 12000,
                      groups=[8, -2, 8], seed=42)
        empirical = np.array([np.bincount(col, minlength=4) / len(col)
                              for col in result.links[0, 1000:].T])
        np.testing.assert_allclose(empirical, exact, atol=0.035)

    def test_equal_sizes_with_known_link(self):
        """Check the swap kernel against all six permutations of the unknown links."""
        weights = np.array([[1., 2., 4., 3.], [2., 1., 3., 1.],
                            [3., 1., 2., 2.], [2., 3., 1., 2.]])
        result = link(group_score, flat_prior, (weights,), 4, 4, [], 8000,
                      groups=[8, 7, 8, 7], known_links=[-1, 1, -1, -1], seed=5)
        draws = result.links[0, 500:]
        self.assertTrue((draws[:, 1] == 1).all())
        self.assertTrue((np.sort(draws, axis=1) == np.arange(4)).all())

        # The known link contributes to the joint likelihood of its group.
        # Count both groups once, even on proposals that swap siblings.
        mass = []
        empirical = []
        for x, y, z in permutations([0, 2, 3]):
            weight = weights[0, x] * weights[2, y] * weights[3, z]
            weight *= 5 if x + y == 3 else 1
            weight *= 5 if 1 + z == 3 else 1
            mass.append(weight)
            empirical.append((draws == [x, 1, y, z]).all(axis=1).mean())
        np.testing.assert_allclose(empirical, np.array(mass) / sum(mass), atol=0.035)

    def test_equal_sizes_recover_permutation(self):
        """An ungrouped square problem should move away from its random start."""
        weights = np.full((5, 5), 1e-3)
        truth = np.array([3, 0, 4, 1, 2])
        weights[np.arange(5), truth] = 1.0
        result = link(group_score, flat_prior, (weights,), 5, 5, [], 250, seed=11)
        best, prob = result.best_links(50)
        np.testing.assert_array_equal(best, truth)
        self.assertTrue((prob > 0.95).all())

    def test_within_group_swaps(self):
        """Exchange occupied partners even when the spare candidate is implausible."""
        # A0 and A2 share a group with a fixed link A1 -> B3. Both strongly
        # prefer B0 and B1 over B2. A0 prefers B1 by a factor of three.
        weights = np.array([[1., 3., 1e-30, 1.],
                            [1., 1., 1., 1.],
                            [1., 1., 1e-30, 1.]])
        result = link(group_score, flat_prior, (weights,), 3, 4, [], 4000,
                      groups=[7, 7, 7], known_links=[-1, 3, -1],
                      within_group_swaps=True, seed=11)
        draws = result.links[0, 100:]
        self.assertTrue((draws[:, 1] == 3).all())
        self.assertTrue((np.sort(draws[:, [0, 2]], axis=1) == [0, 1]).all())
        # The two assignments have relative weights 3 and 1. Scoring the
        # group twice would incorrectly turn this into a 9-to-1 choice.
        self.assertAlmostEqual((draws[:, 0] == 1).mean(), 0.75, delta=0.03)

    def test_partial_updates_known_groups_and_seeding(self):
        """Three positive groups and one negative give Beta(4, 2) under a flat prior."""
        theta = np.array([0.5, 0.25])
        known = np.array([4, 1, 0, 2, 5, 3])
        outcomes = np.array([1, 1, 1, 0, 1, 0])

        def sample():
            """Restart both the Python and compiled random streams."""
            return link(binary_likelihood, binary_prior, (outcomes,), 6, 7,
                        theta, 1800, groups=[9, 4, 9, 20, -1, 20], known_links=known,
                        n_chains=2, seed=2, update_params=draw_auxiliary)

        result = sample()
        np.testing.assert_array_equal(result.theta, sample().theta)
        self.assertFalse(np.array_equal(result.theta[0], result.theta[1]))
        self.assertTrue((result.links == known).all())
        np.testing.assert_array_equal(theta, [0.5, 0.25])
        draws = result.theta[:, 100:, 0]
        self.assertAlmostEqual(draws.mean(), 4 / 6, delta=0.02)
        self.assertAlmostEqual(draws.var(), 8 / (36 * 7), delta=0.005)
        self.assertAlmostEqual(result.theta[:, :, 1].mean(), 0.5, delta=0.02)

    def test_best_links(self):
        """Drop burn-in per chain, pool retained draws and break ties by first visit."""
        links = np.array([[[0, 1], [3, 2], [1, 2]], [[0, 1], [1, 2], [3, 0]]])
        result = LinkResult(links, np.empty((2, 3, 0)))
        best, probability = result.best_links(1)
        np.testing.assert_array_equal(best, [3, 2])
        np.testing.assert_array_equal(probability, [0.5, 0.75])
        for bad in (-1, 3):
            with self.assertRaises(ValueError):
                result.best_links(bad)

    def test_report_excludes_unlabelled_rows(self):
        """Grade nonconsecutive rows and distinguish true and modal frequencies."""
        links = np.array([[[1, 2, 0], [0, 2, 1], [0, 2, 1], [1, 2, 3]]])
        result = LinkResult(links, np.empty((1, 4, 0)))
        with redirect_stdout(StringIO()):
            correct, mean_true = result.report([0, -1, 3], "abc", "wxyz", burn_in=1)
        self.assertEqual(correct, 1)
        self.assertAlmostEqual(mean_true, 0.5)

    def test_invalid_inputs(self):
        """Reject malformed indices and initial parameters before scoring."""
        args = dict(loglik=binary_likelihood, log_prior=binary_prior, data=(),
                    n_a=2, n_b=3, theta0=[0.5, 0.5], n_iter=1)
        for change in (dict(n_b=1), dict(known_links=[0, 0]), dict(known_links=[-2, 2]),
                       dict(known_links=[3, -1]), dict(groups=[1]), dict(groups=[1.5, 2]),
                       dict(theta0=[0.0, 0.5]), dict(n_iter=0), dict(n_chains=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                link(**(args | change))

    def test_bad_callback_outputs(self):
        """Missing scores and malformed parameter masks should fail loudly."""
        for bad in (-inf, inf, np.nan):
            with self.subTest(score=bad), self.assertRaisesRegex(ValueError, "scores"):
                link(lambda *args: bad, flat_prior, (), 1, 3, [], 1)
        with self.assertRaisesRegex(ValueError, "boolean mask"):
            link(lambda *args: 0, flat_prior, (), 1, 3, [0.0], 1,
                 update_params=lambda *args: np.array([1]))
