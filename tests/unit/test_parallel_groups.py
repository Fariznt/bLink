"""Verify group scoring within a single slice proposal."""

import os
import subprocess
import sys
import unittest

import numpy as np
from numba import njit

from bblink import _bindings, link
from profiling.profile_engine import profile_chain_runs
from tests.unit.test_bindings import batch, likelihood, prior, update
from tests.unit.test_engine import binary_likelihood, binary_prior, flat_prior


@njit
def cancellation(rows, partners, theta, data):
    # With two chunks of 12, adding the last term to a chunk subtotal
    # would round it away. In group order the large constants cancel first.
    if rows[0] == 0:
        return 1e20
    if rows[0] == 12:
        return -1e20
    if rows[0] == 23:
        return -100.0 * theta[0]
    return 0.0


@njit
def fail_last_group(rows, partners, theta, data):
    if rows[0] == 48:
        raise ValueError("last worker failed")
    return 0.0


@njit
def invalid_last_group(rows, partners, theta, data):
    return np.nan if rows[0] == 48 else 0.0


@njit
def update_all(theta, links, groups, data):
    theta[0] = np.random.normal()
    return np.ones(len(theta), dtype=np.bool_)


def problem(n_a, n_b):
    values = np.random.default_rng(7).normal(size=(n_a, n_b))
    return dict(loglik=likelihood, log_prior=prior, data=(values, np.arange(n_b) % 2 == 0),
                n_a=n_a, n_b=n_b, n_iter=12, theta0=[0.0, 0.5], seed=98)


class GroupThreadsTest(unittest.TestCase):
    def compare(self, args, threads, expected_workers):
        serial = link(**args)
        result, trial = profile_chain_runs(dict(args, n_threads=threads), False)
        self.assertEqual(serial.links.tobytes(), result.links.tobytes())
        self.assertEqual(serial.theta.tobytes(), result.theta.tobytes())
        self.assertEqual(serial.tuning, result.tuning)
        for chain in trial.get("chains", [trial]):
            self.assertEqual(chain["group_workers"], expected_workers)
            self.assertEqual(chain["parallel_densities"] > 0, expected_workers > 1)
        return trial

    def test_original_addition_order(self):
        self.compare(dict(loglik=cancellation, log_prior=binary_prior, data=(),
                          n_a=24, n_b=24, known_links=np.arange(24), n_iter=20,
                          theta0=[0.4, 0.6], seed=7), 2, 2)

    def test_fixed_links_and_prior_screening(self):
        # The binary likelihood raises if the prior fails to screen a proposal.
        for count, workers in ((12, 1), (23, 1), (24, 2), (35, 2), (36, 3), (107, 8)):
            with self.subTest(groups=count):
                args = dict(loglik=binary_likelihood, log_prior=binary_prior,
                            data=(np.arange(count) % 2,), n_a=count, n_b=count,
                            known_links=np.arange(count), n_iter=20, theta0=[0.4, 0.6], seed=7)
                trial = self.compare(args, 8, workers)
                self.assertEqual(trial["parallel_rows"], 0)

    def test_equal_and_unequal_files(self):
        for n_b in (97, 353):
            with self.subTest(n_b=n_b):
                trial = self.compare(problem(97, n_b), 8, 8)
                self.assertEqual(trial["peak_candidate_workers"], 1 if n_b == 97 else 8)

    def test_groups_and_custom_updates(self):
        # Unequal group sizes, noncontiguous labels, a known link and an odd last chunk.
        groups = np.arange(103) % 49
        args = dict(problem(103, 230), groups=groups, known_links=[0] + [-1] * 102,
                    within_group_swaps=True, n_chains=3, update_params=update, score_row=batch)
        for threads, workers in ((2, 1), (6, 2), (8, 2)):
            with self.subTest(threads=threads):
                trial = self.compare(args, threads, workers)
                for chain in trial["chains"]:
                    self.assertEqual(chain["peak_candidate_workers"], workers)

    def test_restricted_cycles(self):
        args = dict(problem(49, 50), candidates=[[i, (i + 1) % 49] for i in range(49)])
        trial = self.compare(args, 4, 4)
        self.assertEqual(trial["parallel_rows"], 0)

    def test_no_slice_updates(self):
        args = dict(problem(49, 49), loglik=fail_last_group, log_prior=flat_prior,
                    known_links=np.arange(49))
        self.compare(dict(args, theta0=[]), 4, 1)
        self.compare(dict(args, update_params=update_all), 4, 1)

    def test_worker_errors(self):
        args = dict(problem(49, 49), known_links=np.arange(49), n_threads=4)
        with self.assertRaisesRegex(RuntimeError, "loglik raised"):
            link(**dict(args, loglik=fail_last_group))
        with self.assertRaisesRegex(ValueError, "log posterior"):
            link(**dict(args, loglik=invalid_last_group))

    @unittest.skipIf(_bindings.OPENMP < 200805, "OMP_THREAD_LIMIT requires OpenMP 3.0")
    def test_runtime_thread_limit(self):
        code = """
from tests.unit.test_parallel_groups import problem, link
link(**problem(49, 49), n_threads=4)
"""
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, OMP_THREAD_LIMIT="1"))
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("RuntimeError: OpenMP could not supply the requested group threads", run.stderr)
