"""Run each example as a command and grade its printed predictions."""

from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ExampleRecoveryTest(unittest.TestCase):
    def check_example(self, module, count=40, minimum=38, min_prob=0.95, extra=()):
        """Read the same output shown to a caller, including the number of graded rows."""
        command = [sys.executable, "-m", f"examples.{module}"]
        if module.startswith("gov_orgs_ons"):
            command.extend(["--iterations", "400"])
        command.extend(extra)
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        summary = re.search(r"Correct links\s+(\d+)/(\d+).*\nMean P\(true\)\s+([\d.]+)", run.stdout)
        self.assertIsNotNone(summary, run.stdout)
        correct, evaluated, mean_true = summary.groups()
        print(f"{module}   {correct}/{evaluated}   mean P(true) {mean_true}", flush=True)
        self.assertEqual(int(evaluated), count)
        self.assertGreaterEqual(int(correct), minimum)
        self.assertGreaterEqual(float(mean_true), min_prob)

    def test_gov_orgs_ons(self):
        self.check_example("gov_orgs_ons")

    def test_gov_orgs_ons_parallel(self):
        self.check_example("gov_orgs_ons_parallel")

    def test_gov_orgs_ons_cached_all_parallel(self):
        self.check_example("gov_orgs_ons_cached_all_parallel", extra=("--chains", "8"))

    def test_gov_orgs_ons_score_row(self):
        self.check_example("gov_orgs_ons_score_row")

    def test_gov_orgs_ons_update_params(self):
        self.check_example("gov_orgs_ons_update_params")

    def test_gov_orgs_ons_sr_up(self):
        """Check ONS link recovery with both callbacks and unrestricted partners."""
        self.check_example("gov_orgs_ons_sr_up")

    def test_synthetic_simple(self):
        self.check_example("synthetic_simple", count=12, minimum=11, min_prob=0.90)

    def test_synthetic_large(self):
        self.check_example("synthetic_large", count=256, minimum=248, min_prob=0.95)

    def test_gov_orgs_ons_restriction(self):
        """Check ONS link recovery with name-based candidate lists."""
        self.check_example("gov_orgs_ons_restriction")

    def test_gov_orgs_ons_all(self):
        """Check ONS link recovery with candidate lists and both callbacks."""
        self.check_example("gov_orgs_ons_all")

    def test_gov_orgs_ons_cached(self):
        self.check_example("gov_orgs_ons_cached")

    def test_gov_orgs_ons_cached_updates(self):
        self.check_example("gov_orgs_ons_cached_updates")

    def test_gov_orgs_ons_cached_all(self):
        self.check_example("gov_orgs_ons_cached_all")
