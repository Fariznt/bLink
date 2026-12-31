"""Check the construction of pairwise comparison matrices."""

import unittest

import numpy as np

from linkage.preprocessing import token_set_similarity, trigram_candidates


class PreprocessingTest(unittest.TestCase):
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
        for a, b in (([], ["name"]), (["name"], []), ([], [])):
            self.assertEqual(token_set_similarity(a, b).shape, (len(a), len(b)))
