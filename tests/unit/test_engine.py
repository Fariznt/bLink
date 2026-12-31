"""Test posterior sampling, link constraints and input validation."""

from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from math import inf, log
import unittest
import warnings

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
    def test_joint_link_and_parameter_posterior(self):
        """Check that a saved parameter draw corresponds to the link in the same sweep."""
        @njit
        def likelihood(rows, partners, theta, data):
            return -0.5 * (data[0][partners[0]] - theta[0])**2

        @njit
        def prior(theta):
            return -0.5 * theta[0]**2

        # With unit prior and noise variances, integrating out theta gives
        # N(0, 2) evidence. The two observations have odds 1 : 3. Given
        # the selected observation y, theta is N(y/2, 1/2).
        y = np.array([2 * np.sqrt(log(3)), 0.])
        result = link(likelihood, prior, (y,), 1, 2, [0.], 16000, seed=73, burn_in=1000)
        b = result.links[0, result.burn_in:, 0]
        theta = result.theta[0, result.burn_in:, 0]
        self.assertAlmostEqual(b.mean(), 0.75, delta=0.025)
        for i in (0, 1):
            draws = theta[b == i]
            self.assertAlmostEqual(draws.mean(), y[i] / 2, delta=0.05)
            self.assertAlmostEqual(draws.var(), 0.5, delta=0.05)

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
        with redirect_stdout(StringIO()) as output:
            correct, mean_true = result.report([0, -1, 3], "abc", "wxyz", burn_in=1)
        self.assertEqual(correct, 1)
        self.assertAlmostEqual(mean_true, 0.5)
        self.assertIn("c -> x  [miss, true value = z]", output.getvalue())
        self.assertNotIn("b ->", output.getvalue())

    def test_report_rejects_ungradable_data(self):
        result = LinkResult(np.array([[[0, 2]]]), np.empty((1, 1, 0)))
        for truth in ([-1, -1], [0, -2], [0, 3]):
            with self.subTest(truth=truth), self.assertRaisesRegex(ValueError, "truth"):
                result.report(truth, "ab", "xyz")
        for a, b in (("a", "xyz"), ("ab", "xy")):
            with self.subTest(a=a, b=b), self.assertRaisesRegex(ValueError, "Display"):
                result.report([0, -1], a, b)

    def test_invalid_inputs(self):
        """Reject malformed indices and initial parameters before scoring."""
        args = dict(loglik=binary_likelihood, log_prior=binary_prior, data=(np.array([1, 0]),),
                    n_a=2, n_b=3, theta0=[0.5, 0.5], n_iter=1)
        for change in (dict(n_b=1), dict(known_links=[0, 0]), dict(known_links=[-2, 2]),
                       dict(known_links=[3, -1]), dict(groups=[1]), dict(groups=[1.5, 2]),
                       dict(theta0=[0.0, 0.5]), dict(theta0=[[0.5, 0.5]]),
                       dict(theta0=[np.nan, 0.5]), dict(n_iter=0), dict(n_chains=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                link(**(args | change))

    def test_bad_scores(self):
        """Reject NaN, positive infinity and entirely excluded candidates."""
        @njit
        def constant_score(rows, partners, theta, data):
            return data[0][0]

        # An invalid choice must also stop a square swap or a restricted
        # cycle, where no ordinary candidate sweep runs.
        for n_a, n_b, candidates in ((1, 3, None), (2, 2, None), (2, 2, [[0, 1], [0, 1]])):
            for bad in (-inf, inf, np.nan):
                with self.subTest(n_a=n_a, edges=candidates, score=bad):
                    with self.assertRaisesRegex(ValueError, "scores"):
                        link(constant_score, flat_prior, (np.array([bad]),), n_a, n_b,
                             [], 1, candidates=candidates, seed=2)

        # Fixed links bypass candidate scoring. The same values now fail
        # during the first slice draw, including an impossible start.
        for bad, message in ((-inf, "finite current"), (inf, "log posterior"), (np.nan, "log posterior")):
            with self.subTest(score=bad), self.assertRaisesRegex(ValueError, message):
                link(constant_score, flat_prior, (np.array([bad]),), 1, 1, [0.], 1)

    def test_log_weight_shifts(self):
        """A common log offset cannot change draws, even if exp(offset) overflows."""
        @njit
        def score(rows, partners, theta, data):
            return data[0][partners[0]]

        weights = np.array([-inf, -2., -inf, 0., -inf])

        def sample(offset):
            return link(score, flat_prior, (weights + offset,), 1, 5, [], 200, seed=7).links

        baseline = sample(0.)
        self.assertEqual(set(baseline.ravel()), {1, 3})
        for offset in (-10000., 10000.):
            np.testing.assert_array_equal(sample(offset), baseline)


@njit
def scaled_prior(theta):
    """Return the joint log prior for two normal variables with very different scales."""
    return -0.5 * ((theta[0] / 0.01)**2 + (theta[1] / 100)**2)


@njit
def neutral(rows, partners, theta, data):
    """Return zero so that only the prior determines the parameter draws."""
    return 0.


class TuningTest(unittest.TestCase):
    def test_different_scales(self):
        """Check that tuning recovers both scales and respects its sweep limit."""
        args = dict(loglik=neutral, log_prior=scaled_prior, data=(), n_a=1, n_b=1,
                    theta0=[0., 0.], n_iter=6000, n_chains=2, seed=17)
        r = link(**args)
        self.assertTrue(0 < r.tuning <= 400)
        scaled = r.theta[:, 400:] / [0.01, 100.]
        np.testing.assert_allclose(scaled.mean(1), 0., atol=.06)
        np.testing.assert_allclose(scaled.std(1), 1., atol=.06)
        self.assertEqual(r.burn_in, 1200)

    def test_burn_in_limits_tuning(self):
        """Check the requested cutoff, the one-fifth cap and the raw chain length."""
        args = dict(loglik=neutral, log_prior=scaled_prior, data=(), n_a=1, n_b=1,
                    theta0=[0., 0.], n_iter=100, seed=17)
        for cutoff, stop in [(0, 0), (7, 7), (20, 20), (50, 20)]:
            with self.subTest(burn_in=cutoff):
                result = link(**args, burn_in=cutoff)
                self.assertEqual((result.burn_in, result.tuning), (cutoff, stop))
                self.assertEqual(result.links.shape, (1, 100, 1))
                self.assertEqual(result.theta.shape, (1, 100, 2))
        for bad in (-1, 0.5, True, args["n_iter"]):
            with self.assertRaisesRegex(ValueError, "burn_in"):
                link(**args, burn_in=bad)

    def test_summary_cutoffs(self):
        """Allow overrides and warn only if the retained draws include tuning."""
        links = np.array([[[1], [1], [1], [0], [0]]])
        result = LinkResult(links, np.zeros((1, 5, 1)), burn_in=3, tuning=2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for cutoff, expected in [(None, 1.), (2, 2/3), (4, 1.)]:
                modes, prob = result.best_links(cutoff)
                self.assertEqual(modes[0], 0)
                self.assertAlmostEqual(prob[0], expected)
                with redirect_stdout(StringIO()):
                    self.assertEqual(result.report([0], ['a'], ['b', 'c'], cutoff), (1, expected))
        with self.assertWarnsRegex(UserWarning, "sweep 2"):
            modes, prob = result.best_links(0)
        self.assertEqual(modes[0], 1)
        self.assertAlmostEqual(prob[0], 3/5)
        with self.assertWarnsRegex(UserWarning, "sweep 2"), redirect_stdout(StringIO()):
            self.assertEqual(result.report([0], ['a'], ['b', 'c'], 0), (0, 2/5))
        self.assertEqual(result.burn_in, 3)

    def test_no_slice_draws(self):
        """Do not warn about overrides when the model has no parameters to tune."""
        result = link(neutral, flat_prior, (), 1, 1, [], 20, burn_in=10)
        self.assertEqual(result.tuning, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result.best_links(0)

    def test_early_stop_across_chains(self):
        """Warn up to the last actual tuning sweep, even when both chains stop early."""
        @njit
        def standard_normal(theta):
            return -0.5 * (theta[0]**2 + theta[1]**2)

        result = link(neutral, standard_normal, (), 1, 1, [0., 0.], 2000,
                      burn_in=800, n_chains=2, seed=0)
        self.assertTrue(0 < result.tuning < 400)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result.best_links(result.tuning)
        with self.assertWarns(UserWarning):
            result.best_links(result.tuning - 1)
