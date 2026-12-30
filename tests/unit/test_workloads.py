"""Check that the ONS examples and their timing workloads select the same options."""

import unittest
from unittest.mock import patch

import numpy as np

from examples import gov_orgs_ons_all, gov_orgs_ons_restriction, gov_orgs_ons_sr_up
from examples import gov_orgs_ons_cached, gov_orgs_ons_cached_updates, gov_orgs_ons_cached_all
from examples import gov_orgs_ons_model as model
from linkage.preprocessing import trigram_candidates
from profiling.workloads import R_WORKLOAD, WORKLOADS


class WorkloadTest(unittest.TestCase):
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
