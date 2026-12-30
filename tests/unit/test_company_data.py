"""Check the source names, prepared data and held-out labels."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from examples.gov_orgs_ons_model import load_data
from examples.prepare_data import DATA, SOURCE, read_names, write_ons, write_synthetic
from linkage.preprocessing import trigram_candidates


class CompanyDataTest(unittest.TestCase):
    def test_source_and_prepared_data(self):
        """Regenerate all experimental CSVs from the checked-in inputs."""
        original = SOURCE.parents[1] / "research-prototype-files" / SOURCE.name
        self.assertEqual(SOURCE.read_bytes(), original.read_bytes())
        with TemporaryDirectory() as directory:
            ons = Path(directory) / "gov_orgs_ons.csv"
            synthetic = Path(directory) / "synthetic_simple.csv"
            large = Path(directory) / "synthetic_large.csv"
            write_ons(SOURCE, ons)
            write_synthetic(synthetic)
            write_synthetic(large, n_a=256, n_b=1024)
            for output in (ons, synthetic, large):
                self.assertEqual(output.read_bytes(), (DATA / output.name).read_bytes())

    def test_simulated_links(self):
        """Separate known and held-out partners while preserving source names."""
        data, groups, known, truth, a, b = load_data()
        self.assertEqual(data[0].shape, (240, 1200))
        self.assertEqual(data[4].shape, (240, 50))
        self.assertEqual(len(groups), len(a))
        self.assertTrue(set(b).issubset(read_names(SOURCE)))
        self.assertEqual(np.count_nonzero(known >= 0), 200)
        np.testing.assert_array_equal(known >= 0, truth == -1)
        self.assertEqual(len(np.unique(np.maximum(known, truth))), 240)

        # Build lists from names alone, then check that the true partners remain.
        rows = trigram_candidates(a, b, top_k=10, groups=groups, known_links=known)
        unknown = np.flatnonzero(known < 0)
        self.assertTrue(all(truth[i] in rows[i] for i in unknown))
        self.assertEqual(sum(len(rows[i]) for i in unknown), 580)

    def test_institutions_column(self):
        """Read quoted names by column name and skip missing institutions."""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "names.csv"
            path.write_text('Sector,Institutions\n1,"North, East"\n2,\n3,West\n')
            self.assertEqual(read_names(path), ["North, East", "West"])
