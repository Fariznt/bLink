"""Check the model callbacks for a company with two establishments."""

from itertools import product
from math import log, pi
import unittest

import numpy as np

from examples.gov_orgs_ons_model import log_prior, loglik, score_row, score_row_cached, update_params
from linkage import link


class ModelTest(unittest.TestCase):
    def setUp(self):
        """Two establishments share one noisy employment report for two states."""
        dist = np.array([[0.5, 0.9, 0.6], [0.7, 0.8, 0.95]])
        self.data = (dist, dist >= 0.9, np.array([20., 20.]), np.array([4., 6., 8.]),
                     np.array([[True, False], [True, False]]),
                     np.array([[True, False], [False, True], [False, False]]))
        self.rows = np.array([0, 1])
        self.partners = np.array([0, 1])
        # Intercept 0 and precision 4 give a Beta(2, 2) similarity density.
        self.theta = np.array([0., 4., 0.25, 0., 1., 0.6, 0.7, 0.8, 0.9])

    def test_loglik(self):
        """Both name flags are false. The first state agrees and the second differs."""
        expected = log(6 * 0.5 * 0.5 * 0.75) + log(6 * 0.8 * 0.2 * 0.75)
        expected += -0.5 * (log(2 * pi) + log(20 / 10)**2)
        expected += log(0.6 * 0.8) + log(0.3 * 0.1)
        self.assertAlmostEqual(loglik(self.rows, self.partners, self.theta, self.data), expected)

    def test_batched_scores(self):
        """Changing either copy should give the same scores on both code paths."""
        for pos in range(2):
            candidates = np.array([2, pos])
            out = np.empty(2)
            score_row(self.rows, self.partners, pos, candidates, self.theta, self.data, out)
            for i, candidate in enumerate(candidates):
                trial = self.partners.copy()
                trial[pos] = candidate
                expected = loglik(self.rows, trial, self.theta, self.data)
                self.assertAlmostEqual(out[i], expected)
        np.testing.assert_array_equal(self.partners, [0, 1])

    def test_cached_scores(self):
        """The table must follow the current parameters, sibling coverage and candidate order."""
        changed = self.theta.copy()
        changed[5:] = [0.1, 0.8, 0.3, 0.55]
        for pos in range(2):
            for partners in (self.partners, np.array([2, 0])):
                sibling = partners[1 - pos]
                candidates = np.array([b for b in (2, 1, 0) if b != sibling])
                for theta in (self.theta, changed):
                    args = self.rows, partners, pos, candidates, theta, self.data
                    expected = np.empty(len(candidates))
                    actual = np.empty_like(expected)
                    score_row(*args, expected)
                    score_row_cached(*args, actual)
                    np.testing.assert_array_equal(actual, expected)
                    for i in range(len(candidates)):
                        single = np.empty(1)
                        score_row_cached(self.rows, partners, pos, candidates[i:i + 1],
                                         theta, self.data, single)
                        self.assertEqual(single[0], expected[i])

    def test_optional_callbacks(self):
        """Compare all three scoring paths with and without custom parameter updates."""
        for update in (None, update_params):
            args = dict(groups=[42, 42], known_links=[-1, 1], seed=9, n_chains=3,
                        update_params=update)
            scalar = link(loglik, log_prior, self.data, 2, 3, self.theta, 10, **args)
            for scorer, threads in product((score_row, score_row_cached), (1, 2)):
                batched = link(loglik, log_prior, self.data, 2, 3, self.theta, 10,
                               score_row=scorer, n_threads=threads, **args)
                np.testing.assert_array_equal(scalar.links, batched.links)
                np.testing.assert_array_equal(scalar.theta, batched.theta)
                self.assertEqual(scalar.tuning, batched.tuning)
            self.assertTrue((scalar.links[:, :, 1] == 1).all())
            self.assertTrue((np.ptp(scalar.theta[0], axis=0) > 0).all())
