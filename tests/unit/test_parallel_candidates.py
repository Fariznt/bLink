"""Exercise candidate scoring inside and across chains."""

import os
import subprocess
import sys
import unittest

from numba import njit

from linkage import link
from profiling.profile_engine import profile_chain_runs
from tests.unit.test_bindings import batch, incomplete, problem, raising, update
from tests.unit.test_engine import flat_prior


@njit
def partial_batch(rows, partners, pos, candidates, theta, data, out):
    # A list of 129 candidates must split into chunks of 65 and 64.
    if len(candidates) != 64 and len(candidates) != 65:
        raise ValueError("unexpected chunk")
    batch(rows, partners, pos, candidates, theta, data, out)


@njit
def fail_second_chunk(rows, partners, pos, candidates, theta, data, out):
    if len(candidates) == 64:
        raise ValueError("worker failed")
    out[:] = 0.0


class CandidateThreadsTest(unittest.TestCase):
    def test_runtime_thread_limit(self):
        # OpenMP reads the environment at startup, so use a fresh process.
        code = """
from linkage import link
from tests.unit.test_bindings import batch, problem
link(**problem(132), score_row=batch, n_threads=8)
"""
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, OMP_THREAD_LIMIT="1"))
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("RuntimeError: OpenMP could not supply", run.stderr)

    def test_even_teams_and_odd_lists(self):
        args = dict(problem(132), n_chains=3, update_params=update)
        expected = link(**args)
        for scorer in (None, partial_batch):
            for budget in (6, 8):
                with self.subTest(budget=budget, batch=bool(scorer)):
                    opts = dict(args, n_threads=budget, score_row=scorer)
                    result, trial = profile_chain_runs(opts, False)
                    self.assertEqual(result.links.tobytes(), expected.links.tobytes())
                    self.assertEqual(result.theta.tobytes(), expected.theta.tobytes())
                    self.assertEqual(result.tuning, expected.tuning)
                    for chain in trial["chains"]:
                        self.assertEqual(chain["peak_candidate_workers"], 2)
                        self.assertEqual(chain["parallel_rows"], 3 * args["n_iter"])

    def test_restricted_rows_use_eligible_count(self):
        # Row 2 occupies one of row 0's 128 allowed partners. Only 127 are
        # eligible, so three workers can score it even with four available.
        args = dict(problem(150), n_chains=1, score_row=batch,
                    candidates=[range(1, 129), [0], [127, 128], [131, 132]])
        expected = link(**args)
        actual, trial = profile_chain_runs(dict(args, n_threads=4), False)
        self.assertEqual(expected.links.tobytes(), actual.links.tobytes())
        self.assertEqual(expected.theta.tobytes(), actual.theta.tobytes())
        self.assertEqual(trial["parallel_rows"], args["n_iter"])
        self.assertEqual(trial["peak_candidate_workers"], 3)
        for size in (4, 6):
            _, trial = profile_chain_runs(dict(problem(size), n_threads=8, n_chains=1), False)
            self.assertEqual(trial["parallel_rows"], 0)

    def test_minimum_candidates_per_worker(self):
        # Each update has n_b - 4 free partners plus the current partner.
        for count, workers in ((63, 1), (64, 2), (95, 2), (96, 3), (127, 3),
                               (128, 4), (255, 7), (256, 8), (961, 8)):
            args = dict(problem(count + 3), n_chains=1, n_iter=2)
            expected = link(**args)
            for scorer in (None, batch):
                with self.subTest(count=count, batch=bool(scorer)):
                    opts = dict(args, score_row=scorer, n_threads=8)
                    actual, trial = profile_chain_runs(opts, False)
                    self.assertEqual(trial["peak_candidate_workers"], workers)
                    self.assertEqual(trial["parallel_rows"], 6 if workers > 1 else 0)
                    self.assertEqual(actual.links.tobytes(), expected.links.tobytes())
                    self.assertEqual(actual.theta.tobytes(), expected.theta.tobytes())

    def test_worker_errors(self):
        args = dict(problem(132), n_threads=2, n_chains=1)
        with self.assertRaisesRegex(RuntimeError, "score_row raised"):
            link(**args, score_row=fail_second_chunk)
        with self.assertRaisesRegex(ValueError, "scores"):
            link(**args, score_row=incomplete)
        with self.assertRaisesRegex(RuntimeError, "loglik raised"):
            link(raising, flat_prior, (), 1, 132, [], 1, n_threads=2)
