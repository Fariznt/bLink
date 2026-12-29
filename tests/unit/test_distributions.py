"""Check scalar log densities and probabilities against known values."""

from math import inf, lgamma, log, pi
import unittest

from linkage.distributions import bernoulli_logpmf, beta_logpdf, normal_logpdf


class DistributionsTest(unittest.TestCase):
    def test_beta_shape_changes(self):
        """Check that the cached beta term changes when either shape changes."""
        for x, a, b in [(0.4, 2., 3.), (0.7, 2., 3.), (0.7, 2., 5.),
                        (0.3, 1., 5.), (0.3, 2., 3.)]:
            expected = (lgamma(a + b) - lgamma(a) - lgamma(b)
                        + (a - 1) * log(x) + (b - 1) * log(1 - x))
            self.assertAlmostEqual(beta_logpdf(x, a, b), expected)

    def test_log_densities(self):
        """Check interior values, endpoints and impossible observations."""
        self.assertAlmostEqual(normal_logpdf(2, 0, 2), -0.5 * log(2 * pi) - log(2) - 0.5)
        self.assertAlmostEqual(bernoulli_logpmf(False, 0.25), log(0.75))
        self.assertEqual(bernoulli_logpmf(True, 0.0), -inf)
        self.assertAlmostEqual(beta_logpdf(0.5, 2., 2.), log(1.5))
        self.assertEqual(beta_logpdf(1., 2., 1.), log(2))
        self.assertEqual(beta_logpdf(0., 0.5, 1.), inf)
        self.assertEqual(beta_logpdf(-1., 2., 2.), -inf)
