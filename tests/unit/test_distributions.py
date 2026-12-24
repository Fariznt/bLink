"""Check scalar log densities and probabilities against known values."""

from math import inf, log, pi
import unittest

from linkage.distributions import bernoulli_logpmf, beta_logpdf, normal_logpdf


class DistributionsTest(unittest.TestCase):
    def test_log_densities(self):
        """Check interior values, endpoints and impossible observations."""
        self.assertAlmostEqual(normal_logpdf(2, 0, 2), -0.5 * log(2 * pi) - log(2) - 0.5)
        self.assertAlmostEqual(bernoulli_logpmf(False, 0.25), log(0.75))
        self.assertEqual(bernoulli_logpmf(True, 0.0), -inf)
        self.assertAlmostEqual(beta_logpdf(0.5, 2., 2.), log(1.5))
        self.assertEqual(beta_logpdf(1., 2., 1.), log(2))
        self.assertEqual(beta_logpdf(0., 0.5, 1.), inf)
        self.assertEqual(beta_logpdf(-1., 2., 2.), -inf)
