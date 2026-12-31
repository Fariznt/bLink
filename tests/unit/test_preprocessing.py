"""Check record encodings, pairwise comparisons and candidate lists."""

import unittest

import numpy as np
from numba import njit

from linkage import link
from linkage.preprocessing import (
    edit_similarity, encode_categories, encode_sets, haversine_distance,
    jaro_winkler_similarity, token_set_similarity, trigram_candidates,
)


class PreprocessingTest(unittest.TestCase):
    def test_categories(self):
        a, b = encode_categories(["NY", None, "CA", "NY", ""],
                                 ["CA", "NJ", np.nan, "", "NY"])
        np.testing.assert_array_equal(a, [0, -1, 1, 0, 2])
        np.testing.assert_array_equal(b, [1, 3, -1, 2, 0])
        self.assertEqual(a.dtype, np.int64)
        self.assertEqual(b.dtype, np.int64)
        # Preserve numeric labels and distinguish them from their spelling.
        a, b = encode_categories([], [1, "1", np.float32("nan"), 1])
        self.assertEqual(a.shape, (0,))
        np.testing.assert_array_equal(b, [0, 1, -1, 0])
        a, b = encode_categories(np.ma.array([1, 2], mask=[False, True]), [2, 1])
        np.testing.assert_array_equal(a, [0, -1])
        np.testing.assert_array_equal(b, [1, 0])
        with self.assertRaises(TypeError):
            encode_categories("NY", ["NY"])
        with self.assertRaises(TypeError):
            encode_categories(np.array([[1, 2]]), [])

    def test_sets(self):
        a, b = encode_sets([["NY", "NJ", "NY"], set()], [{"CA", "NY"}, ["CA"]])
        np.testing.assert_array_equal(a, [[0, 1, 1], [0, 0, 0]])
        np.testing.assert_array_equal(b, [[1, 0, 1], [1, 0, 0]])
        self.assertEqual(a.dtype, np.bool_)
        self.assertEqual(b.dtype, np.bool_)
        a, b = encode_sets([], [[], []])
        self.assertEqual(a.shape, (0, 0))
        self.assertEqual(b.shape, (2, 0))
        a, b = encode_sets([[2, 1]], [])
        self.assertEqual(b.shape, (0, 2))

    def test_invalid_sets(self):
        for row in ("NY", b"NY", None, np.nan):
            with self.subTest(row=row), self.assertRaises(TypeError):
                encode_sets([row], [])
        for label in (None, np.nan):
            with self.subTest(label=label), self.assertRaises(ValueError):
                encode_sets([], [[label]])

    def test_haversine_distance(self):
        # Quarter and half circumferences, crossing the date line, and poles.
        a = [[0, 0], [0, 179], [90, 0]]
        b = [[0, 0], [0, 180], [0, -179], [90, -119]]
        expected = np.radians([[0, 180, 179, 90], [179, 1, 2, 90], [90, 90, 90, 0]]) * 6371
        km = haversine_distance(a, b)
        np.testing.assert_allclose(km, expected, atol=1e-9)
        np.testing.assert_allclose(km, haversine_distance(b, a).T, atol=1e-9)
        self.assertEqual(km.dtype, np.float64)
        for left, right in (([], b), (a, []), ([], [])):
            self.assertEqual(haversine_distance(left, right).shape, (len(left), len(right)))

    def test_missing_and_invalid_coordinates(self):
        km = haversine_distance([[0, 0], [np.nan, 3]], [[0, 0], [3, np.nan]])
        np.testing.assert_array_equal(km, [[0, np.nan], [np.nan, np.nan]])
        masked = np.ma.array([[0, 0], [0, 3]], mask=[[0, 0], [1, 0]])
        np.testing.assert_array_equal(haversine_distance(masked, masked), km)
        for bad in ([1, 2], [[1]], [[1, 2, 3]], [[91, 0]], [[0, -181]], [[np.inf, 0]]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "coords_a"):
                haversine_distance(bad, [])
            with self.assertRaisesRegex(ValueError, "coords_b"):
                haversine_distance([], bad)

    def test_grouped_model(self):
        """Use all three helpers in a compiled group likelihood."""
        @njit
        def prior(theta):
            return 0.0

        @njit
        def loglik(rows, partners, theta, data):
            kind_a, kind_b, states_a, states_b, km = data
            a, b = rows[1], partners[1]
            if kind_a[a] != kind_b[b] or km[a, b] > 50:
                return -np.inf
            present = states_b[partners[0]] | states_b[b]
            return 0.0 if np.all(states_a[a] == present) else -np.inf

        # B0 is fixed. The next three candidates fail on type, distance
        # and joint state coverage respectively. Only B4 fits all three.
        kinds = encode_categories(["shop"] * 2, ["shop", "lab", "shop", "shop", "shop"])
        states = encode_sets([["NJ", "NY"]] * 2, [["NJ"], ["NY"], ["NY"], ["NJ"], ["NY"]])
        km = haversine_distance([[40, -74]] * 2, [[40, -74], [40, -74], [41, -74],
                                                  [40, -74], [40.1, -74]])
        result = link(loglik, prior, (*kinds, *states, km), 2, 5, [], 12,
                      groups=[1, 1], known_links=[0, -1], seed=8)
        np.testing.assert_array_equal(result.links[0], [[0, 4]] * 12)

    def test_edit_similarity(self):
        # CA -> ABC distinguishes optimal string alignment from unrestricted
        # Damerau-Levenshtein, which can edit the transposed substring again.
        left = ["kitten", "Bank", "CA", "A B", "Bank"]
        right = ["sitting", "Bakn", "ABC", "AB", "Bank."]
        scores = edit_similarity(left, right)
        np.testing.assert_allclose(np.diag(scores), [4 / 7, 0.75, 0, 2 / 3, 0.8])

    def test_jaro_winkler_similarity(self):
        # Classic name pairs, a low Jaro score with a common prefix, and
        # a repeated character that can only be matched once.
        left = ["MARTHA", "DIXON", "JELLYFISH", "abcd", "aa", "abcdef"]
        right = ["MARHTA", "DICKSONX", "SMELLYFISH", "axyz", "ab", "abcdeg"]
        scores = jaro_winkler_similarity(left, right)
        np.testing.assert_allclose(np.diag(scores),
                                   [0.96111111, 0.81333333, 0.89629630, 0.5, 2 / 3, 14 / 15])

    def test_character_matrices(self):
        left = np.array(["é", "café", ""])
        right = ["é", "É", "", "cafe"]
        for compare, cafe in [(edit_similarity, 0.75), (jaro_winkler_similarity, 53 / 60)]:
            with self.subTest(compare=compare.__name__):
                scores = compare(left, right)
                self.assertEqual(scores.shape, (3, 4))
                np.testing.assert_array_equal(scores[0, :3], [1, 0, 0])
                self.assertAlmostEqual(scores[1, 3], cafe)
                np.testing.assert_array_equal(scores[2], 0)
                np.testing.assert_array_equal(scores[:, 2], 0)
                np.testing.assert_allclose(scores, compare(right, left).T)

    def test_token_set_similarity(self):
        """Exact and disjoint inputs retain their natural endpoints."""
        left = ["Bank, River River", "Marmne Safety gency", "abc", "abc", "North"]
        right = ["River Bank", "Marine Safety Agency", "acb", "XYZ", "North Council"]
        scores = token_set_similarity(left, right)
        np.testing.assert_allclose(np.diag(scores), [1, 0.9, 2 / 3, 0, 1])

    def test_unicode_and_empty_tokens(self):
        """Count characters consistently and avoid matching empty text."""
        scores = token_set_similarity(["café", "!", ""], ["cafe", ""])
        np.testing.assert_allclose(scores, [[0.75, 0], [0, 0], [0, 0]])

    def test_trigram_candidates(self):
        """Check known partners, ties, shared candidates and empty names."""
        a = [" ALPHA  ", "Beta", "known"]
        b = ["alpha", "ALPHA", "beta", "ALPHA", "xyz"]
        known = [-1, -1, 0]
        self.assertEqual(trigram_candidates(a, b, 1, known_links=known), [[1, 3], [2], [0]])
        self.assertEqual(trigram_candidates(a, b, 1, known_links=known, groups=[5, 5, 5]),
                         [[1, 2, 3], [1, 2, 3], [0]])
        self.assertEqual(trigram_candidates([""], b, 1), [list(range(5))])
        with self.assertRaises(ValueError):
            trigram_candidates(a, b, 0)

    def test_trigram_ranking_and_cutoff(self):
        # "abc" and "cde" each share just one trigram but beat the long
        # string with two hits after normalization. Both tie for second.
        names = ["abcd0123456789", "abc", "cde", "ABCDE", "xyz"]
        self.assertEqual(trigram_candidates(["abcde"], names, 2), [[1, 2, 3]])
        # A positive hit and a tie at zero must include all eligible rows.
        self.assertEqual(trigram_candidates(["xyz", ""], names, 2, known_links=[-1, 3]),
                         [[0, 1, 2, 4], [3]])

    def test_empty_files_preserve_pairwise_shape(self):
        for compare in (token_set_similarity, edit_similarity, jaro_winkler_similarity):
            for a, b in (([], ["name"]), (["name"], []), ([], [])):
                self.assertEqual(compare(a, b).shape, (len(a), len(b)))
