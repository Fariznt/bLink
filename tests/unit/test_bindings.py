"""Test the C sampler bindings and Numba callbacks."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from unittest.mock import patch

from numba import njit
import numpy as np

from linkage import _bindings, link
from profiling.profile_engine import profile_chain_runs
from tests.unit.test_engine import binary_prior, flat_prior, neutral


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

    def test_square_files_skip_batch_scoring(self):
        """Only swaps are possible, so the batch callback must never run."""
        @njit
        def forbidden(rows, partners, pos, candidates, theta, data, out):
            raise AssertionError("unexpected batch")

        result = link(**problem(4), score_row=forbidden)
        self.assertGreater(len(np.unique(result.links[0], axis=0)), 1)

    def test_live_arrays_and_fixed_model(self):
        """Reuse one compiled callback across new shapes and unaligned input data."""
        @njit
        def match_value(rows, partners, theta, data):
            target, values = data
            return 0. if target[()] == values[partners[0]] else -np.inf

        target = np.array(1.)
        for n in (3, 5):
            values = np.ndarray(n, dtype=np.float64, buffer=bytearray(8 * n + 1), offset=1)
            values[:] = np.arange(n)
            values.setflags(write=False)
            for b in (1, n - 1):
                target[()] = b
                result = link(match_value, flat_prior, (target, values), 1, n, [], 5, seed=1)
                np.testing.assert_array_equal(result.links, b)
                self.assertEqual(result.theta.shape, (1, 5, 0))

    def test_uncompiled_callbacks(self):
        with patch.object(_bindings.config, "DISABLE_JIT", True):
            with self.assertRaisesRegex(RuntimeError, "NUMBA_DISABLE_JIT"):
                link(**problem())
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
        # All links fixed, so loglik can only fail inside the slice sampler.
        with self.assertRaisesRegex(RuntimeError, "loglik raised an exception"):
            link(raising, flat_prior, (), 1, 1, [0.], 1)

    def test_prior_during_slice(self):
        """A valid start must not hide malformed priors at proposed points."""
        @njit
        def fails_on_proposal(theta):
            # Bracket endpoints outside support are normal rejections.
            # An exception after shrinking into the support must propagate.
            if abs(theta[0]) > 0.01:
                return -np.inf
            if theta[0] != 0:
                raise ValueError("undefined prior")
            return 0.

        @njit
        def invalid_left(theta):
            return np.nan if theta[0] < 0 else -theta[0]

        @njit
        def invalid_right(theta):
            return np.inf if theta[0] > 0 else theta[0]

        with self.assertRaisesRegex(RuntimeError, "log_prior raised"):
            link(neutral, fails_on_proposal, (), 1, 1, [0.], 1, seed=7)
        for fn in (invalid_left, invalid_right):
            with self.subTest(fn=fn), self.assertRaisesRegex(ValueError, "log_prior"):
                link(neutral, fn, (), 1, 1, [0.], 5, seed=7)

    def test_invalid_custom_updates(self):
        """Validate the entire update even if it leaves no parameters to slice."""
        @njit
        def replace(theta, links, groups, data):
            theta[0] = data[0][0]
            if theta[0] == 2.:
                raise ValueError("bad update")
            return data[1]

        mask = np.ones(2, dtype=bool)
        for value, returned, error, message in (
            (0.5, mask[:1], ValueError, "boolean mask"),
            (0.5, mask[None, :], ValueError, "boolean mask"),
            (np.nan, mask, ValueError, "finite"),
            (1., mask, ValueError, "prior support"),
            (2., mask, RuntimeError, "update_params raised"),
        ):
            with self.subTest(value=value, mask=returned), self.assertRaisesRegex(error, message):
                link(neutral, binary_prior, (np.array([value]), returned), 1, 1, [0.5, 0.5],
                     1, update_params=replace)

    def test_update_mask_changes_each_sweep(self):
        @njit
        def alternate(theta, links, groups, data):
            theta[0] = 1. - theta[0]
            if theta[0] == 1.:
                theta[1] = 0.
            return np.array([True, theta[0] == 1.])

        r = link(neutral, prior, (), 1, 1, [0., 0.], 20, update_params=alternate, seed=8)
        np.testing.assert_array_equal(r.theta[0, ::2], np.tile([1., 0.], (10, 1)))
        np.testing.assert_array_equal(r.theta[0, 1::2, 0], 0.)
        self.assertTrue((r.theta[0, 1::2, 1] != 0.).all())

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
