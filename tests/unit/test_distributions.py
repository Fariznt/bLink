"""Check linkage distributions against known values and probability identities."""

from math import exp, inf, log
import unittest

import numpy as np
from numba import njit

from linkage import distributions as d, link


class DistributionsTest(unittest.TestCase):
    def test_beta_shape_changes(self):
        """Change x, then each cached shape separately, then revisit the first pair."""
        # Reference values from R dbeta(x, a, b, log=TRUE).
        cases = [(0.4, 2., 3., 0.5469646703818638),
                 (0.7, 2., 3., -0.2797139028026039),
                 (0.7, 2., 5., -1.7713687795803206),
                 (0.3, 1., 5., 0.18273813667917094),
                 (0.3, 2., 3., 0.5675839575845996)]
        for x, a, b, expected in cases:
            self.assertAlmostEqual(d.beta_logpdf(x, a, b), expected, places=12)

    def test_log_densities(self):
        """Check interior values, endpoints and impossible observations."""
        # R dnorm(2, 0, 2, log=TRUE), shifted and reflected about the mean.
        self.assertAlmostEqual(d.normal_logpdf(3., 5., 2.), -2.112085713764618)
        self.assertAlmostEqual(d.bernoulli_logpmf(False, 0.25), log(0.75))
        self.assertEqual(d.bernoulli_logpmf(True, 0.0), -inf)
        self.assertAlmostEqual(d.beta_logpdf(0.5, 2., 2.), log(1.5))
        for shape, limit in [(0.5, inf), (1., log(2)), (2., -inf)]:
            self.assertEqual(d.beta_logpdf(0., shape, 2.), limit)
            self.assertEqual(d.beta_logpdf(1., 2., shape), limit)
        self.assertEqual(d.beta_logpdf(-1., 2., 2.), -inf)

    def test_comparison_levels(self):
        """Check a single level and the histogram of three comparisons."""
        p = np.array([0.2, 0.0, 0.8])
        self.assertAlmostEqual(d.categorical_logpmf(2, p), log(0.8))
        self.assertEqual(d.categorical_logpmf(1, p), -inf)
        self.assertAlmostEqual(d.multinomial_logpmf(np.array([1, 0, 2]), p),
                               log(3 * 0.2 * 0.8**2))
        self.assertEqual(d.multinomial_logpmf(np.array([1, 1, 1]), p), -inf)
        self.assertEqual(d.multinomial_logpmf(np.zeros(3), p), 0.0)
        # Slices of model arrays can be strided and single precision.
        column = np.array([[0.1, 0.2], [0.9, 0.8]], dtype=np.float32)[:, 1]
        self.assertAlmostEqual(d.categorical_logpmf(1, column), log(0.8))

    def test_count_probabilities(self):
        """Include combinatorial terms and degenerate distributions."""
        self.assertAlmostEqual(d.binomial_logpmf(2, 5, 0.3), log(10 * 0.3**2 * 0.7**3))
        self.assertAlmostEqual(d.poisson_logpmf(3, 2.0), log(8 / 6) - 2)
        self.assertEqual(d.binomial_logpmf(0, 0, 0.5), 0.0)
        self.assertEqual(d.binomial_logpmf(0, 4, 0.0), 0.0)
        self.assertEqual(d.binomial_logpmf(4, 4, 1.0), 0.0)
        self.assertEqual(d.binomial_logpmf(0, 4, 1.0), -inf)
        self.assertEqual(d.binomial_logpmf(5, 4, 0.5), -inf)
        self.assertEqual(d.binomial_logpmf(0, 4, 1e-20), -4e-20)
        self.assertEqual(d.poisson_logpmf(0, 0.0), 0.0)
        self.assertEqual(d.poisson_logpmf(1, 0.0), -inf)

    def test_mass_sums_to_one(self):
        p = np.array([0.2, 0.3, 0.5])
        n = 7
        self.assertAlmostEqual(sum(exp(d.categorical_logpmf(i, p)) for i in range(3)), 1)
        self.assertAlmostEqual(sum(exp(d.binomial_logpmf(i, n, 0.23)) for i in range(n + 1)), 1)
        self.assertAlmostEqual(sum(exp(d.poisson_logpmf(i, 5.2)) for i in range(60)), 1)
        mass = sum(exp(d.multinomial_logpmf(np.array([i, j, n - i - j]), p))
                   for i in range(n + 1) for j in range(n - i + 1))
        self.assertAlmostEqual(mass, 1)

    def test_impossible_counts(self):
        p = np.array([0.4, 0.6])
        for k in (-1.0, 0.5, inf, float("nan")):
            with self.subTest(k=k):
                self.assertEqual(d.categorical_logpmf(k, p), -inf)
                self.assertEqual(d.binomial_logpmf(k, 3, 0.5), -inf)
                self.assertEqual(d.poisson_logpmf(k, 1.0), -inf)
                self.assertEqual(d.multinomial_logpmf(np.array([k, 1]), p), -inf)
        self.assertEqual(d.categorical_logpmf(2, p), -inf)

    def test_dirichlet(self):
        """Two levels reduce to a beta density, three uniform levels have density 2."""
        self.assertAlmostEqual(d.dirichlet_logpdf(np.array([0.3, 0.7]), np.array([2., 4.])),
                               d.beta_logpdf(0.3, 2., 4.))
        self.assertAlmostEqual(d.dirichlet_logpdf(np.array([0.1, 0.2, 0.7]), np.ones(3)), log(2))
        for x in ([0.1, 0.7], [0., 1.], [-0.1, 1.1]):
            self.assertEqual(d.dirichlet_logpdf(np.array(x), np.ones(2)), -inf)

    def test_endpoint_mixture(self):
        """At exact scores only the point masses contribute, even for singular beta shapes."""
        score = d.zero_one_inflated_beta_logpdf
        self.assertAlmostEqual(score(0., 0.5, 0.5, 0.1, 0.2), log(0.1))
        self.assertAlmostEqual(score(1., 0.5, 0.5, 0.1, 0.2), log(0.2))
        self.assertAlmostEqual(score(0.5, 2., 2., 0.1, 0.2), log(0.7 * 1.5))
        self.assertEqual(score(0., 0.5, 0.5, 0., 0.2), -inf)
        self.assertEqual(score(1., 0.5, 0.5, 0.2, 0.), -inf)
        self.assertEqual(score(0.5, 2., 2., 0.25, 0.75), -inf)
        self.assertEqual(score(1.1, 2., 2., 0.1, 0.2), -inf)

    def test_precision_and_variance(self):
        """Compare with R dgamma(2.5, 1.2, rate=2.3, log=TRUE) and the reciprocal transform."""
        self.assertAlmostEqual(d.gamma_logpdf(2.5, 1.2, 2.3), -4.481876816099728)
        self.assertAlmostEqual(d.inverse_gamma_logpdf(2.5, 1.2, 2.3), -1.8509745725977005)
        self.assertEqual(d.gamma_logpdf(0., 0.5, 2.), inf)
        self.assertEqual(d.gamma_logpdf(0., 1., 2.), log(2))
        self.assertEqual(d.gamma_logpdf(0., 2., 2.), -inf)
        self.assertEqual(d.inverse_gamma_logpdf(0., 0.5, 2.), -inf)
        for x in (-1., inf):
            self.assertEqual(d.gamma_logpdf(x, 2., 2.), -inf)
            self.assertEqual(d.inverse_gamma_logpdf(x, 2., 2.), -inf)

    def test_bad_parameters(self):
        for p in (np.array([]), np.ones((1, 1)), np.array([0.2, 0.5]),
                  np.array([-0.1, 1.1]), np.array([np.nan, 1.])):
            with self.subTest(p=p), self.assertRaises(ValueError):
                d.categorical_logpmf(0, p)
        cases = [
            (d.normal_logpdf, (1., 0., 0.)),
            (d.beta_logpdf, (0., 0., 1.)),
            (d.beta_logpdf, (1., 1., -1.)),
            (d.bernoulli_logpmf, (False, -0.1)),
            (d.binomial_logpmf, (0, 1.5, 0.5)),
            (d.binomial_logpmf, (0, 2, 1.1)),
            (d.poisson_logpmf, (1, -1.0)),
            (d.multinomial_logpmf, (np.ones(3), np.array([0.2, 0.8]))),
            (d.dirichlet_logpdf, (np.ones(3), np.ones(2))),
            (d.dirichlet_logpdf, (np.ones(1), np.ones(1))),
            (d.dirichlet_logpdf, (np.array([0.2, 0.8]), np.array([1., 0.]))),
            (d.zero_one_inflated_beta_logpdf, (1., 2., 2., 0.6, 0.5)),
            (d.zero_one_inflated_beta_logpdf, (0., -1., 2., 0.1, 0.2)),
            (d.gamma_logpdf, (1., 2., 0.)),
            (d.inverse_gamma_logpdf, (1., inf, 2.)),
        ]
        for fn, args in cases:
            with self.subTest(fn=fn.__name__, args=args), self.assertRaises(ValueError):
                fn(*args)

    def test_compiled_linkage(self):
        """An impossible comparison must exclude its candidate in the C sampler."""
        @njit
        def loglik(rows, partners, theta, data):
            levels, probs = data
            return d.categorical_logpmf(levels[rows[0], partners[0]], probs)

        @njit
        def prior(theta):
            return 0.0

        data = (np.array([[0, 1, 0]]), np.array([0., 1.]))
        result = link(loglik, prior, data, 1, 3, [], 10, n_chains=2, n_threads=2, seed=5)
        np.testing.assert_array_equal(result.links, 1)
