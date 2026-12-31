"""Check the model callbacks for a company with two establishments."""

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

    def test_batch_scores_against_scalar(self):
        """Check both scorers after changing siblings, parameters and batch size."""
        changed = self.theta.copy()
        changed[5:] = [0.1, 0.8, 0.3, 0.55]
        for pos in range(2):
            for partners in (self.partners, np.array([2, 0])):
                sibling = partners[1 - pos]
                candidates = np.array([b for b in (2, 1, 0) if b != sibling])
                for theta in (self.theta, changed):
                    expected = []
                    for b in candidates:
                        trial = partners.copy()
                        trial[pos] = b
                        expected.append(loglik(self.rows, trial, theta, self.data))
                    for scorer in (score_row, score_row_cached):
                        for subset in (slice(None), slice(0, 1), slice(1, 2)):
                            batch = candidates[subset]
                            out = np.full(len(batch), np.nan)
                            scorer(self.rows, partners, pos, batch, theta, self.data, out)
                            np.testing.assert_array_equal(out, expected[subset])
        np.testing.assert_array_equal(self.partners, [0, 1])

    def test_conjugate_updates(self):
        """Two non-exact names but only one company contribute to the posterior."""
        result = link(loglik, log_prior, self.data, 2, 3, self.theta, 8000, groups=[42, 42],
                      known_links=self.partners, seed=9, update_params=update_params)
        draws = result.theta[0]
        self.assertTrue((np.ptp(draws[:, :2], axis=0) > 0).all())
        # Beta(1,3) for the exact-name rate. State 1 agrees and state 2
        # disagrees, giving Beta(1.7,0.3) and Beta(0.7,1.3) in each channel.
        np.testing.assert_allclose(draws[:, [2, 5, 6, 7, 8]].mean(axis=0),
                                   [0.25, 0.85, 0.35, 0.85, 0.35], atol=0.015)
        # The two channels have the same posterior but independent draws.
        self.assertLess(abs(np.corrcoef(draws[:, 5], draws[:, 7])[0, 1]), 0.05)
        # One log ratio of log(2) gives Gamma(1, rate=50.16015...) precision.
        # Standardizing the mean by the sampled sd avoids heavy-tailed moments.
        mean, sd = draws[:, 3], draws[:, 4]
        self.assertAlmostEqual((1 / sd**2).mean(), 0.019936, delta=0.001)
        centered = (mean - log(2) / 3) / sd
        self.assertAlmostEqual(centered.mean(), 0., delta=0.025)
        self.assertAlmostEqual(centered.var(), 1 / 3, delta=0.025)

    def test_cached_scoring_preserves_seeded_draws(self):
        """A tiny change in scores can change later parameter and link draws."""
        args = dict(loglik=loglik, log_prior=log_prior, data=self.data, n_a=2, n_b=3,
                    theta0=self.theta, n_iter=30, groups=[42, 42], seed=9, n_chains=2,
                    update_params=update_params)
        scalar = link(**args)
        cached = link(**args, score_row=score_row_cached, n_threads=2)
        np.testing.assert_array_equal(cached.links, scalar.links)
        np.testing.assert_array_equal(cached.theta, scalar.theta)
