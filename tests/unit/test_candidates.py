"""Restricted initialization, link moves and sparse callback inputs."""

import unittest

import numpy as np
from numba import njit

from linkage import link
from linkage._candidates import candidate_rows
from tests.unit.test_engine import flat_prior, group_score


@njit
def checked_score(rows, partners, theta, data):
    """Fail if any partner in the group is forbidden, otherwise return zero."""
    allowed, = data
    for i in range(len(rows)):
        if not allowed[rows[i], partners[i]]:
            raise AssertionError("Scored a forbidden edge")
    return 0.


@njit
def checked_batch(rows, partners, pos, candidates, theta, data, out):
    """Assign equal scores and fail if a forbidden partner reaches the batch."""
    for i, b in enumerate(candidates):
        if not data[0][rows[pos], b]:
            raise AssertionError("Scored a forbidden candidate")
        out[i] = 0.


class CandidateTest(unittest.TestCase):
    def test_normalized_lists(self):
        """Accept integer arrays and lists, remove repeats and reserve known links."""
        candidates = [np.array([3, 1, 2, 1], dtype=np.uint32), [np.int32(2), 3], [2, 0]]
        rows = candidate_rows(candidates, np.array([-1, -1, 2]), 4)
        self.assertEqual([r.tolist() for r in rows], [[1, 3], [3], [2]])
        self.assertTrue(all(r.dtype == np.int64 for r in rows))
        np.testing.assert_array_equal(candidates[0], [3, 1, 2, 1])

    def test_cycle(self):
        """Check the probabilities of assignments reachable only by rotating three links."""
        # The two assignments differ by a three-cycle. Even a spare B is
        # useless here. One group couples rows 0 and 1 with a weight of 5.
        for nb in (3, 4):
            r = link(group_score, flat_prior, (np.ones((3, nb)),), 3, nb, [], 6000,
                     candidates=[[0, 1], [1, 2], [0, 2]], groups=[7, 7, 8], seed=42)
            draws = r.links[0]
            first = (draws == [0, 1, 2]).all(axis=1)
            second = (draws == [1, 2, 0]).all(axis=1)
            self.assertTrue((first | second).all())
            self.assertAlmostEqual(second.mean(), 5/6, delta=.03)

    def test_sparse_scoring_and_swaps(self):
        """Check candidate limits during scalar scoring, batch scoring and swaps."""
        rows = [[0, 1, 2, 2], [2, 3, 0], [0, 1, 3], [0]]
        for nb in (4, 6):
            allowed = np.zeros((4, nb), dtype=bool)
            for i, row in enumerate(rows):
                allowed[i, row] = True
            args = dict(loglik=checked_score, log_prior=flat_prior, data=(allowed,),
                        n_a=4, n_b=nb, theta0=[], n_iter=200, n_chains=2, seed=42,
                        candidates=rows, known_links=[-1, -1, -1, 0],
                        groups=[3, 3, 3, 3], within_group_swaps=True)
            draws = link(**args).links
            np.testing.assert_array_equal(draws, link(**args, score_row=checked_batch).links)
            self.assertTrue(allowed[np.arange(4), draws].all())
            self.assertTrue((np.diff(np.sort(draws), axis=-1) > 0).all())
            self.assertTrue((draws[:, :, 3] == 0).all())

    def test_non_greedy_initialization(self):
        """Recover the only valid starting assignment across random row orders."""
        rows = [[0, 1], [1, 2], [0]]
        r = link(group_score, flat_prior, (np.ones((3, 4)),), 3, 4, [], 5, seed=5,
                 candidates=rows, n_chains=20)
        self.assertTrue((r.links == [1, 2, 0]).all())

    def test_unequal_with_free_alternatives(self):
        """Check that duplicate B indices do not change sampling probabilities."""
        # Three valid matchings of equal mass. Repeated indices must not
        # increase the probability of a candidate.
        r = link(group_score, flat_prior, (np.ones((2, 6)),), 2, 6, [], 8000,
                 candidates=[[0, 1, 1], [1, 2]], seed=2)
        for state in ([0, 1], [0, 2], [1, 2]):
            self.assertAlmostEqual((r.links[0] == state).all(axis=1).mean(), 1/3, delta=.03)

    def test_invalid_candidates(self):
        """Reject invalid indices, missing partners and impossible assignments."""
        for rows, known in [([[1]], None), ([[], [0]], None), ([[0], [-1]], None),
                            ([[1.2], [0]], None), ([[0], [3]], None), ([[1], [1]], None),
                            ([[True, 2], [0]], None), ([1, [0]], None), ([[[0]], [1]], None),
                            ([np.array([1.]), [0]], None), ([np.array([[1]]), [0]], None),
                            ([[1], [2]], [0, -1]), ([[0], [0]], [0, -1])]:
            with self.subTest(rows=rows, known=known), self.assertRaisesRegex(ValueError, "candidates"):
                link(group_score, flat_prior, (np.ones((2, 3)),), 2, 3, [], 5,
                     known_links=known, candidates=rows)
