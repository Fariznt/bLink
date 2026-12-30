"""Check benchmark budgets, synthetic inputs and ONS callback choices."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from examples import gov_orgs_ons_all, gov_orgs_ons_restriction, gov_orgs_ons_sr_up
from examples import gov_orgs_ons_cached, gov_orgs_ons_cached_updates, gov_orgs_ons_cached_all
from examples import gov_orgs_ons_model as model
from linkage.preprocessing import trigram_candidates
from profiling.benchmark import arguments
from profiling.run_link import inputs
from profiling.workloads import CACHED_ALL, LARGE, R_WORKLOAD, SYNTHETIC, WORKLOADS, prepare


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
        """Match each example's scorer, update callback and restriction to its benchmark."""
        cases = [
            (gov_orgs_ons_sr_up, "ons-batch-scoring-custom-updates", model.score_row, True, None),
            (gov_orgs_ons_restriction, "ons-candidate-restriction", None, False, 10),
            (gov_orgs_ons_all, "ons-batch-scoring-custom-updates-candidate-restriction",
             model.score_row, True, 10),
            (gov_orgs_ons_cached, "ons-cached-batch-scoring", model.score_row_cached, False, None),
            (gov_orgs_ons_cached_updates, "ons-cached-batch-scoring-custom-updates",
             model.score_row_cached, True, None),
            (gov_orgs_ons_cached_all, "ons-cached-batch-scoring-custom-updates-candidate-restriction",
             model.score_row_cached, True, 10),
        ]
        self.assertEqual(R_WORKLOAD, cases[0][1])
        a = ["River Bank"]
        b = [f"River Branch {i}" for i in range(10)] + ["Hospital"]
        data = ((), np.array([0]), np.array([-1]), np.array([0]), a, b)
        for example, name, scorer, updates, top_k in cases:
            with self.subTest(workload=name):
                workload = WORKLOADS[name]
                self.assertEqual(workload.score_row, scorer is not None)
                self.assertEqual(workload.cached_score_row, scorer is model.score_row_cached)
                self.assertEqual((workload.update_params, workload.top_k), (updates, top_k))
                with patch.object(model, "load_data", return_value=data), patch.object(example, "link") as call:
                    example.run(n_iter=11)
                options = call.call_args.kwargs
                self.assertIs(options.get("score_row"), scorer)
                self.assertIs(options.get("update_params"), model.update_params if updates else None)
                expected = trigram_candidates(a, b, top_k) if top_k else None
                self.assertEqual(options.get("candidates"), expected)
                self.assertEqual(options["burn_in"], 5)
                call.return_value.report.assert_called_once_with(data[3], a, b)
