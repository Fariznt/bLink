"""Check benchmark budgets, synthetic inputs and ONS callback choices."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from examples import gov_orgs_ons, gov_orgs_ons_score_row, gov_orgs_ons_update_params
from examples import gov_orgs_ons_all, gov_orgs_ons_restriction, gov_orgs_ons_sr_up
from examples import gov_orgs_ons_cached, gov_orgs_ons_cached_updates, gov_orgs_ons_cached_all
from examples import gov_orgs_ons_model as model
from linkage import LinkResult
from profiling.benchmark import arguments
from profiling.run_link import grade, inputs
from profiling.workloads import CACHED_ALL, LARGE, R_WORKLOAD, SYNTHETIC, prepare


class WorkloadTest(unittest.TestCase):
    def test_chain_budgets(self):
        with patch("sys.argv", ["benchmark", "local"]):
            args = arguments()
            self.assertEqual((args.chains, args.threads), (None, 1))
        with patch("sys.argv", ["benchmark", "local", "--chains", "8", "--threads", "4"]):
            args = arguments()
            self.assertEqual((args.chains, args.threads), (8, 4))
        for name, option, value in (("local", "--threads", "0"), ("local", "--chains", "-1"),
                                    ("r", "--threads", "2"), ("r", "--chains", "2")):
            with patch("sys.argv", ["benchmark", name, option, value]), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    arguments()

    def test_ons_chain_workloads(self):
        """Named runs must reproduce the original case plus a chain-count override."""
        with patch("sys.argv", ["benchmark", "local"]):
            standard = arguments().workload
        with TemporaryDirectory() as temp:
            for prefix, base in (("ons-default", "ons-default"), ("ons-cached-all", CACHED_ALL)):
                original = prepare(base, Path(temp), "package")
                for chains in (4, 8):
                    name = f"{prefix}-{chains}-chains"
                    self.assertNotIn(name, standard)
                    with patch("sys.argv", ["benchmark", "local", "--workload", name]):
                        self.assertEqual(arguments().workload, [name])
                    actual = prepare(name, Path(temp), "package")
                    self.assertEqual(actual, dict(original, chains=chains))
        with patch("sys.argv", ["benchmark", "local", "--workload", "ons-default-4-chains",
                                "--chains", "8"]), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                arguments()

    def test_synthetic_inputs(self):
        """Both sizes share the model and use distinct archives in the same batch."""
        with TemporaryDirectory() as temp:
            for case, expected in ((SYNTHETIC, (12, 32, 500, 100, 2)), (LARGE, (256, 1024, 50, 10, 4))):
                config = prepare(case, Path(temp), "package")
                config["threads"] = 8
                kwargs, truth = inputs(config, Path(temp) / config["arrays"])
                self.assertEqual(tuple(kwargs[k] for k in ("n_a", "n_b", "n_iter", "burn_in", "n_chains")),
                                 expected)
                self.assertEqual(kwargs["n_threads"], 8)
                self.assertEqual(len(np.unique(truth)), kwargs["n_a"])

    def test_ons_variants(self):
        """Compare the example and worker arguments after loading the benchmark archive."""
        cases = [
            (gov_orgs_ons, "ons-default", None, False, None),
            (gov_orgs_ons_score_row, "ons-batch-scoring", model.score_row, False, None),
            (gov_orgs_ons_update_params, "ons-custom-updates", None, True, None),
            (gov_orgs_ons_sr_up, R_WORKLOAD, model.score_row, True, None),
            (gov_orgs_ons_restriction, "ons-candidate-restriction", None, False, 10),
            (gov_orgs_ons_all, "ons-batch-scoring-custom-updates-candidate-restriction",
             model.score_row, True, 10),
            (gov_orgs_ons_cached, "ons-cached-batch-scoring", model.score_row_cached, False, None),
            (gov_orgs_ons_cached_updates, "ons-cached-batch-scoring-custom-updates",
             model.score_row_cached, True, None),
            (gov_orgs_ons_cached_all, "ons-cached-batch-scoring-custom-updates-candidate-restriction",
             model.score_row_cached, True, 10),
        ]
        # Ten eligible names share "river". The exact match at 10 is
        # reserved and the unrelated name at 11 must miss the cutoff.
        a = ["River Bank", "River Bank"]
        b = [f"River Branch {i}" for i in range(10)] + ["River Bank", "Hospital"]
        data = ((), np.array([0, 1]), np.array([-1, 10]), np.array([0, -1]), a, b)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        for example, name, scorer, updates, top_k in cases:
            with self.subTest(workload=name):
                config = prepare(name, directory, "package", iterations=11)
                config["threads"] = 1
                worker, _ = inputs(config, directory / config["arrays"])
                self.assertEqual(config["top_k"], top_k)
                with patch.object(model, "load_data", return_value=data), patch.object(example, "link") as call:
                    example.run(n_iter=11)
                options = call.call_args.kwargs
                for kwargs in (worker, options):
                    self.assertIs(kwargs.get("score_row"), scorer)
                    self.assertIs(kwargs.get("update_params"), model.update_params if updates else None)
                    self.assertEqual(kwargs["burn_in"], 5)
                expected = [list(range(10)), [10]] if top_k else None
                self.assertEqual(options.get("candidates"), expected)
                call.return_value.report.assert_called_once_with(data[3], a, b)

    def test_benchmark_rejects_invalid_draws_before_burn_in(self):
        """Grade only held-out rows, but validate every stored draw."""
        options = dict(n_a=2, n_b=4, n_chains=1, n_iter=3, known_links=np.array([0, -1]),
                       candidates=[[0], [1, 2]])
        truth = np.array([-1, 2])
        result = LinkResult(np.array([[[0, 1], [0, 2], [0, 2]]]), np.zeros((1, 3, 1)), burn_in=1)
        scores = grade(result, options, truth)
        self.assertEqual((scores["correct"], scores["evaluated"], scores["mean_p_true"]), (1, 1, 1.))
        for draw, error in (([0, 0], "one-to-one"), ([1, 2], "Fixed"), ([0, 3], "candidate")):
            result.links[0, 0] = draw
            with self.subTest(draw=draw), self.assertRaisesRegex(ValueError, error):
                grade(result, options, truth)
