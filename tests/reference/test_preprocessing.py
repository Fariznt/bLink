"""Cross-check preprocessing against optional third-party implementations."""

from importlib.util import find_spec
import unittest

import numpy as np

from linkage.preprocessing import (
    edit_similarity, encode_categories, encode_sets, haversine_distance,
    jaro_winkler_similarity,
)


class PreprocessingReferenceTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("pandas"), "requires pandas")
    def test_categories(self):
        import pandas as pd

        rng = np.random.default_rng(41)
        labels = np.array(["A", "a", "B", "", "é", 1, "1", np.nan, None, pd.NA, pd.NaT],
                          dtype=object)
        values = rng.choice(labels, size=1000)
        expected, _ = pd.factorize(values)
        for split in (0, 3, 412, len(values)):
            a, b = encode_categories(values[:split], values[split:])
            np.testing.assert_array_equal(a, expected[:split])
            np.testing.assert_array_equal(b, expected[split:])

    @unittest.skipUnless(find_spec("pandas"), "requires pandas")
    def test_nullable_coordinates(self):
        import pandas as pd

        coords = pd.DataFrame({"lat": [0, None], "lon": [0, 2]}, dtype="Float64")
        km = haversine_distance(coords, coords)
        np.testing.assert_array_equal(km, [[0, np.nan], [np.nan, np.nan]])

    @unittest.skipUnless(find_spec("sklearn"), "requires scikit-learn")
    def test_sets(self):
        from sklearn.preprocessing import MultiLabelBinarizer

        rng = np.random.default_rng(83)
        left = [rng.integers(0, 10, size=rng.integers(8)) for _ in range(250)]
        right = [rng.integers(3, 15, size=rng.integers(8)) for _ in range(590)]
        expected = MultiLabelBinarizer().fit_transform(left + right)
        a, b = encode_sets(left, right)
        np.testing.assert_array_equal(a, expected[:len(left)])
        np.testing.assert_array_equal(b, expected[len(left):])

    @unittest.skipUnless(find_spec("sklearn"), "requires scikit-learn")
    def test_distances(self):
        from sklearn.metrics.pairwise import haversine_distances

        rng = np.random.default_rng(125)
        a = rng.uniform([-90, -180], [90, 180], size=(127, 2))
        b = rng.uniform([-90, -180], [90, 180], size=(271, 2))
        expected = 6371 * haversine_distances(np.radians(a), np.radians(b))
        np.testing.assert_allclose(haversine_distance(a, b), expected, rtol=1e-12, atol=1e-9)

    @unittest.skipUnless(find_spec("rapidfuzz"), "requires RapidFuzz")
    def test_string_scores(self):
        from rapidfuzz.distance import JaroWinkler, OSA

        # Empty strings have a separate linkage-specific convention.
        rng = np.random.default_rng(42)
        alphabet = list("aabcéø山")
        names = ["".join(rng.choice(alphabet, size=rng.integers(1, 18))) for _ in range(200)]
        left, right = names[:90], names[90:]
        for compare, reference in ((edit_similarity, OSA), (jaro_winkler_similarity, JaroWinkler)):
            with self.subTest(compare=compare.__name__):
                expected = [[reference.normalized_similarity(a, b) for b in right] for a in left]
                np.testing.assert_allclose(compare(left, right), expected, rtol=1e-14)
