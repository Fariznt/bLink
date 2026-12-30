"""Test the C sampler bindings and Numba callbacks."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from unittest.mock import patch

from numba import njit
import numpy as np

from linkage import _bindings, link
from profiling.profile_engine import profile_chain_runs
from tests.unit.test_engine import flat_prior, group_score


@njit
def prior(theta):
    return -0.5 * (theta[0] ** 2 + theta[1] ** 2)


@njit
def likelihood(rows, partners, theta, data):
    values, flags = data
    score = 0.0
    for k in range(len(rows)):
        a, b = rows[k], partners[k]
        score -= (values[a, b] - theta[0]) ** 2
        if flags[b]:
            score += theta[1]
    return score


@njit
def batch(rows, partners, pos, candidates, theta, data, out):
    trial = partners.copy()
    for i, candidate in enumerate(candidates):
        trial[pos] = candidate
        out[i] = likelihood(rows, trial, theta, data)


@njit
def update(theta, links, groups, data):
    theta[1] = np.random.normal()
    return np.array([False, True])


@njit
def incomplete(rows, partners, pos, candidates, theta, data, out):
    out[0] = 0.0


@njit
def invalid_mask(theta, links, groups, data):
    return np.ones(len(theta), np.int64)


@njit
def raising(rows, partners, theta, data):
    if len(rows):
        raise ValueError("bad record")
    return 0.0


def problem(n_b=6):
    # Intentionally non-contiguous, with different ranks and dtypes.
    values = np.arange(4 * n_b, dtype=float).reshape(n_b, 4).T / 10
    return dict(loglik=likelihood, log_prior=prior, n_a=4, n_b=n_b,
                data=(values[:, ::-1], np.arange(n_b) % 2 == 0),
                theta0=[0.0, 0.5], groups=[8, 2, 8, 2], known_links=[-1, 0, -1, -1],
                within_group_swaps=True, n_iter=25, n_chains=2, seed=42)


class BindingsTest(unittest.TestCase):
    def test_reference_draws(self):
        """Four seeded sweeps recorded with the Python sampler using the free array order."""
        result = link(**dict(problem(), n_iter=4, n_chains=1, burn_in=0))
        np.testing.assert_array_equal(result.links[0], [
            [5, 0, 2, 4], [1, 0, 2, 5], [4, 0, 2, 1], [4, 0, 2, 1],
        ])
        np.testing.assert_allclose(result.theta[0], [
            [1.3545505901686554, 2.9532731250922257],
            [1.3461685651497404, 2.723693189064401],
            [1.5461799971116856, 3.3733270919809515],
            [1.0719629481849882, 3.0253584804299187],
        ], rtol=1e-12)

    def test_scoring_paths(self):
        """Check both swap modes with shared wrappers across different shapes."""
        for n_b in (6, 4):
            for hand in (None, update):
                with self.subTest(n_b=n_b, update=bool(hand)):
                    args = dict(problem(n_b), update_params=hand)
                    scalar = link(**args)
                    batched = link(**args, score_row=batch)
                    np.testing.assert_array_equal(scalar.links, batched.links)
                    np.testing.assert_array_equal(scalar.theta, batched.theta)

    def test_live_arrays_and_fixed_model(self):
        weights = np.ones((2, 3))
        args = dict(loglik=group_score, log_prior=flat_prior, data=(weights,),
                    n_a=2, n_b=3, theta0=[], n_iter=20, seed=1)
        before = link(**args)
        weights[1, 2] = 1000.0
        after = link(**args)
        self.assertFalse(np.array_equal(before.links, after.links))
        self.assertGreater((after.links[:, :, 1] == 2).mean(), 0.8)
        self.assertEqual(after.theta.shape, (1, 20, 0))

    def test_uncompiled_callbacks(self):
        for name in ("loglik", "log_prior", "score_row", "update_params"):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, name + ".*@njit"):
                link(**(problem() | {name: lambda *args: 0.0}))

    def test_concurrent_independent_calls(self):
        def sample(seed):
            return link(**dict(problem(), update_params=update, seed=seed))
        expected = [sample(i) for i in range(4)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for actual, reference in zip(pool.map(sample, range(4)), expected):
                np.testing.assert_array_equal(actual.links, reference.links)
                np.testing.assert_array_equal(actual.theta, reference.theta)

    def test_parallel_chains(self):
        """Scheduling must preserve chain order, random updates and tuning."""
        for args in (problem(), problem(4), dict(problem(), score_row=batch, update_params=update),
                     dict(problem(4), candidates=[[1, 2], [0], [2, 3], [1, 3]])):
            args["n_chains"] = 5
            expected = link(**args)
            for threads in (2, 5, np.int64(8)):
                with self.subTest(threads=threads, n_b=args["n_b"], batch="score_row" in args):
                    actual = link(**args, n_threads=threads)
                    self.assertEqual(expected.links.tobytes(), actual.links.tobytes())
                    self.assertEqual(expected.theta.tobytes(), actual.theta.tobytes())
                    self.assertEqual(expected.tuning, actual.tuning)

    def test_worker_limit(self):
        """Two running chains must be able to enter the sampler together."""
        barrier = Barrier(2, timeout=10)
        original = _bindings.Sampler.run

        def run(sampler, *args):
            barrier.wait()
            return original(sampler, *args)

        with patch.object(_bindings.Sampler, "run", run):
            link(**dict(problem(), n_chains=4, n_threads=2))
        with patch("linkage.engine.ThreadPoolExecutor", side_effect=AssertionError):
            link(**problem())
            link(**dict(problem(), n_chains=1, n_threads=8))

    def test_thread_arguments_and_failures(self):
        for value in (True, 0, -1, 1.5, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "n_threads"):
                link(**problem(), n_threads=value)
        with self.assertRaisesRegex(RuntimeError, "loglik raised an exception"):
            link(raising, flat_prior, (), 1, 2, [], 1, n_chains=3, n_threads=2)
        with self.assertRaisesRegex(ValueError, "boolean mask"):
            link(**problem(), update_params=invalid_mask, n_threads=2)

    def test_parallel_timers(self):
        args = dict(problem(), n_chains=5, score_row=batch, update_params=update)
        expected = link(**args)
        actual, trial = profile_chain_runs(dict(args, n_threads=2), ons=True)
        np.testing.assert_array_equal(expected.theta, actual.theta)
        np.testing.assert_array_equal(expected.links, actual.links)
        self.assertNotIn("other_s", trial)
        self.assertEqual(len(trial["chains"]), 5)
        for times in trial["chains"]:
            self.assertGreater(times["link_sampling_s"], 0)
            self.assertGreater(times["name_model_s"], 0)
            self.assertLessEqual(times["name_model_s"], times["parameter_sampling_s"])
            self.assertLess(times["start_s"], times["end_s"])
            self.assertLessEqual(times["end_s"], trial["total_s"])

    def test_callback_errors(self):
        with self.assertRaisesRegex(ValueError, "scores"):
            link(**dict(problem(), score_row=incomplete))
        with self.assertRaisesRegex(ValueError, "boolean mask"):
            link(**dict(problem(), update_params=invalid_mask))
        with self.assertRaisesRegex(RuntimeError, "loglik raised an exception"):
            link(raising, flat_prior, (), 1, 2, [], 1)

    def test_phase_timings(self):
        """Profiling must leave the seeded draws unchanged."""
        args = dict(problem(), score_row=batch, update_params=update)
        expected = link(**args)
        for ons in (False, True):
            with self.subTest(ons=ons):
                result, trial = profile_chain_runs(args, ons)
                np.testing.assert_array_equal(result.links, expected.links)
                np.testing.assert_array_equal(result.theta, expected.theta)
                self.assertIn("link_sampling_s", trial)
                self.assertIn("parameter_sampling_s", trial)
                self.assertEqual("name_model_s" in trial, ons)
                if ons:
                    self.assertGreater(trial["name_model_s"], 0)
                    self.assertLessEqual(trial["name_model_s"], trial["parameter_sampling_s"])
