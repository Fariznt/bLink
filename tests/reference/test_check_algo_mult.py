"""Measure link recovery on two datasets with 40 hidden partners each."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from examples import gov_orgs_ons_model as model
from linkage import link

RUNS = Path(__file__).resolve().parents[2] / "research-prototype-files" / "checkAlgoMult_runs"


def load_run(path):
    """Read the saved input arrays with base R. Keep evaluation truth separate."""
    reader = Path(__file__).with_name("read_run.R")
    with TemporaryDirectory() as directory:
        subprocess.run(["Rscript", "--vanilla", reader, path, directory], check=True)

        def read(name, dtype=np.float64):
            """Read one native-endian array written by the R helper."""
            return np.fromfile(Path(directory) / name, dtype=dtype)

        tot_a, tot_b = read("tot_a"), read("tot_b")
        shape = (len(tot_a), len(tot_b))
        dist = read("dist").reshape(shape)
        equal = read("equal", bool).reshape(shape)
        nz_a = read("nz_a", bool).reshape(len(tot_a), -1)
        nz_b = read("nz_b", bool).reshape(len(tot_b), -1)
        groups = read("groups", np.int32)
        known = read("known", np.int32)
        truth = read("truth", np.int32)
    return (dist, equal, tot_a, tot_b, nz_a, nz_b), groups, known, truth


class CheckAlgoMultTest(unittest.TestCase):
    def test_link_recovery_run_010(self):
        """Measure recovery when two true partners rank outside the top five by name."""
        self.check_run(RUNS / "run_010")

    def test_link_recovery_run_011(self):
        """Measure recovery when every true partner ranks first by name."""
        self.check_run(RUNS / "run_011")

    def check_run(self, directory):
        """Check assignment constraints and compare recovery with the R reference."""
        data, groups, known, truth = load_run(directory / "raw.rds")
        self.assertEqual(data[0].shape, (240, 1200))
        self.assertEqual(data[4].shape, (240, 50))
        np.testing.assert_array_equal(known[:40], -1)
        np.testing.assert_array_equal(known[40:], np.arange(1000, 1200))

        # Cross-check the one-based truth and matrix orientation against the
        # reference table. Only the known links are supplied to the model.
        r_truth, r_mode, r_prob, r_similarity = np.loadtxt(
            directory / "per_row.csv", delimiter=",", skiprows=1,
            usecols=(1, 2, 4, 7), unpack=True,
        )
        np.testing.assert_array_equal(truth + 1, r_truth)
        np.testing.assert_allclose(data[0][np.arange(40), truth], r_similarity)

        result = link(model.loglik, model.log_prior, data, 240, 1200, model.THETA0, 4000,
                      groups=groups, known_links=known, seed=1,
                      score_row=model.score_row, update_params=model.update_params)
        self.assertEqual(result.links.shape, (1, 4000, 240))
        self.assertEqual(result.theta.shape, (1, 4000, 105))
        self.assertTrue(np.isfinite(result.theta).all())
        self.assertTrue((np.ptp(result.theta[0], axis=0) > 0).all())

        # Check the constraints on every draw, including the discarded half.
        self.assertTrue((result.links[:, :, 40:] == known[40:]).all())
        self.assertTrue(((result.links >= 0) & (result.links < 1200)).all())
        self.assertTrue((np.diff(np.sort(result.links, axis=2), axis=2) > 0).all())

        # Probability of the true link can differ from probability of the mode.
        best, _ = result.best_links(burn_in=2000)
        correct = np.count_nonzero(best[:40] == truth)
        probability = (result.links[:, 2000:, :40] == truth).mean()
        r_correct = np.count_nonzero(r_truth == r_mode)
        r_probability = r_prob.mean()
        print(f"\n{directory.name}   mode correct {correct}/40   mean P(true) {probability:.4f}"
              f"   |   R reference {r_correct}/40 and {r_probability:.4f}", flush=True)
        self.assertGreaterEqual(correct, 38)
        self.assertGreaterEqual(probability, 0.95)
