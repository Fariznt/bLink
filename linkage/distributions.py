"""Scalar log densities and probability masses for compiled linkage models."""

from math import inf, lgamma, log, pi

import numpy as np
from numba import carray, njit

from ._bindings import beta_cache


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
