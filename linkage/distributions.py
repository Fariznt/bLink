"""Log densities and masses for Numba-compiled linkage models.

Each function returns one natural log score, including the normalizer.
Use finite parameters and one-dimensional arrays for vector arguments.
Impossible outcomes have score -inf. Check parameter support in log_prior
before scoring a proposed value in loglik.
"""

from math import inf, lgamma, log, log1p, pi

import numpy as np
from numba import carray, njit

from ._bindings import beta_cache


# Allow rounding of individual probabilities stored in float32 data arrays.
_SUM_TOL = 1e-7


@njit
def beta_logpdf(x, alpha, beta):
    """Evaluate the log density of a beta distribution.

    Parameters
    ----------
    x : float
        Observation on the unit interval.
    alpha, beta : float
        Positive shape parameters.

    Returns
    -------
    float
        Log density, including the limiting value at either endpoint.
    """
    if alpha <= 0 or beta <= 0:
        raise ValueError("Beta shape parameters must be positive")
    if x < 0 or x > 1:
        return -inf
    if x == 0:
        return log(beta) if alpha == 1 else (inf if alpha < 1 else -inf)
    if x == 1:
        return log(alpha) if beta == 1 else (inf if beta < 1 else -inf)
    # Match the actual shape arguments, including shapes derived from data.
    # Only the three expensive lgamma calls are independent of x.
    entry = carray(beta_cache(), 3)
    a, b = np.float64(alpha), np.float64(beta)
    if entry[0] != a or entry[1] != b:
        normalizer = lgamma(a + b) - lgamma(a) - lgamma(b)
        entry[0], entry[1], entry[2] = a, b, normalizer
    return entry[2] + (a - 1) * log(x) + (b - 1) * log(1 - x)


@njit
def normal_logpdf(x, mean, sd):
    """Evaluate the log density of a normal distribution.

    Parameters
    ----------
    x : float
        Observed value.
    mean : float
        Distribution mean.
    sd : float
        Positive standard deviation.

    Returns
    -------
    float
        Log density at x.
    """
    if sd <= 0:
        raise ValueError("Standard deviation must be positive")
    z = (x - mean) / sd
    return -0.5 * log(2 * pi) - log(sd) - 0.5 * z * z


@njit
def bernoulli_logpmf(event, p):
    """Evaluate the log probability of a binary outcome.

    Parameters
    ----------
    event : bool
        Observed outcome.
    p : float
        Probability of a true outcome, between zero and one inclusive.

    Returns
    -------
    float
        Log probability, or negative infinity for an impossible outcome.
    """
    if not 0 <= p <= 1:
        raise ValueError("Probability must be between zero and one")
    probability = p if event else 1 - p
    return log(probability) if probability else -inf


@njit
def _positive(value):
    if not 0 < value < inf:
        raise ValueError("Expected a finite positive parameter")


@njit
def _probability(p):
    if not 0 <= p <= 1:
        raise ValueError("Probability must be between zero and one")


@njit
def _is_count(x):
    return 0 <= x < inf and x == np.floor(x)


@njit
def _probabilities(probs):
    """Validate every level, including those unobserved in this group."""
    p = np.asarray(probs)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("Expected a nonempty probability vector")
    total = 0.0
    for value in p.flat:
        _probability(value)
        total += value
    if abs(total - 1.0) > _SUM_TOL:
        raise ValueError("Probabilities must sum to one")
    return p


@njit
def categorical_logpmf(k, probs):
    """Log mass of comparison level k, a zero-based index into probs.

    For example, probs can give the probabilities of disagreement,
    partial agreement and exact agreement, in that order.
    """
    p = _probabilities(probs)
    if not _is_count(k) or k >= p.size:
        return -inf
    value = p.flat[int(k)]
    return log(value) if value else -inf


@njit
def binomial_logpmf(k, n, p):
    """Log mass of k successes in n independent trials with probability p."""
    _probability(p)
    if not _is_count(n):
        raise ValueError("Number of trials must be a nonnegative integer")
    if not _is_count(k) or k > n:
        return -inf
    if p == 0 or p == 1:
        return 0.0 if k == n * p else -inf
    log_choose = lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0)
    return log_choose + k * log(p) + (n - k) * log1p(-p)


@njit
def multinomial_logpmf(counts, probs):
    """Log mass of a histogram of independent comparison levels.

    Each count corresponds to one entry of probs. The number of trials
    is the sum of counts and is treated as fixed.
    """
    p = _probabilities(probs)
    x = np.asarray(counts)
    if x.ndim != 1 or x.size != p.size:
        raise ValueError("Expected one count per probability")
    total = score = 0.0
    for i in range(x.size):
        k, prob = x.flat[i], p.flat[i]
        if not _is_count(k):
            return -inf
        if k > 0:
            if prob == 0:
                return -inf
            total += k
            score += k * log(prob) - lgamma(k + 1.0)
    return lgamma(total + 1.0) + score


@njit
def poisson_logpmf(k, rate):
    """Log mass of a count with nonnegative Poisson mean rate."""
    if not 0 <= rate < inf:
        raise ValueError("Poisson rate must be finite and nonnegative")
    if not _is_count(k):
        return -inf
    if k == 0:
        return -float(rate)
    if rate == 0:
        return -inf
    return k * log(rate) - rate - lgamma(k + 1.0)


@njit
def dirichlet_logpdf(x, alpha):
    """Log density of a probability vector with concentrations alpha.

    Both vectors must have the same length, at least two. The support is
    the open simplex, so x must have positive entries summing to one.
    """
    a = np.asarray(alpha)
    if a.ndim != 1 or a.size < 2:
        raise ValueError("Expected at least two concentrations")
    for shape in a.flat:
        _positive(shape)
    values = np.asarray(x)
    if values.ndim != 1 or values.size != a.size:
        raise ValueError("Expected one probability per concentration")
    total = concentration = score = 0.0
    for i in range(a.size):
        value, shape = values.flat[i], a.flat[i]
        if not 0 < value < 1:
            return -inf
        total += value
        concentration += shape
        score += (shape - 1.0) * log(value) - lgamma(shape)
    if abs(total - 1.0) > _SUM_TOL:
        return -inf
    return lgamma(concentration) + score


@njit
def zero_one_inflated_beta_logpdf(x, alpha, beta, p_zero, p_one):
    """Log mass at 0 or 1 and weighted beta log density on the open interval.

    p_zero and p_one are unconditional probabilities. The remaining weight
    belongs to the continuous component, including when a shape is below one.
    """
    _positive(alpha)
    _positive(beta)
    _probability(p_zero)
    _probability(p_one)
    weight = p_zero + p_one
    if weight > 1:
        raise ValueError("Endpoint probabilities cannot sum to more than one")
    if x == 0:
        return log(p_zero) if p_zero else -inf
    if x == 1:
        return log(p_one) if p_one else -inf
    if weight == 1:
        return -inf
    return log1p(-weight) + beta_logpdf(x, alpha, beta)


@njit
def gamma_logpdf(x, shape, rate):
    """Gamma log density with mean shape / rate, including the limit at zero."""
    _positive(shape)
    _positive(rate)
    if x < 0 or x == inf:
        return -inf
    if x == 0:
        return log(rate) if shape == 1 else (inf if shape < 1 else -inf)
    return shape * log(rate) - lgamma(shape) + (shape - 1.0) * log(x) - float(rate) * x


@njit
def inverse_gamma_logpdf(x, shape, scale):
    """Log density of x when 1 / x follows Gamma(shape, rate=scale)."""
    _positive(shape)
    _positive(scale)
    if x <= 0:
        return -inf
    return shape * log(scale) - lgamma(shape) - (shape + 1.0) * log(x) - scale / x
