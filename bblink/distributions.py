"""Natural log probabilities and densities for linkage models.

Each function returns one float, including the normalizing constant. Use
these functions in a Numba-compiled likelihood or prior. For example,
``bernoulli_logpmf(a[i] == b[j], p)`` scores agreement on one field.

Use finite parameters. To reject a proposal outside their allowed range,
return ``-np.inf`` from your prior before evaluating the likelihood.
"""

from math import inf, lgamma, log, log1p, pi
from typing import TYPE_CHECKING

import numpy as np
from numba import carray
from numpy.typing import ArrayLike

from ._bindings import beta_cache

if TYPE_CHECKING:
    # Keep the function's signature and docstring visible in editor hovers.
    # Numba's Dispatcher type otherwise hides the decorated function's docs.
    from typing import TypeVar

    _F = TypeVar("_F")

    def njit(fn: _F) -> _F: ...
else:
    from numba import njit


# Allow rounding of individual probabilities stored in float32 data arrays.
_SUM_TOL = 1e-7


@njit
def beta_logpdf(x: float, alpha: float, beta: float) -> float:
    """Return the beta log density of a score between zero and one.

    Parameters
    ----------
    x : float
        Observed score, such as a name similarity.
    alpha, beta : float
        Positive shape parameters. The mean is ``alpha / (alpha + beta)``.

    Returns
    -------
    float
        Log density at ``x``, or ``-inf`` outside [0, 1]. At either endpoint
        the limiting density can be infinite. Use
        ``zero_one_inflated_beta_logpdf`` to model exact zeros and ones as
        separate outcomes.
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
def normal_logpdf(x: float, mean: float, sd: float) -> float:
    """Return the normal log density of a measurement or difference.

    Parameters
    ----------
    x : float
        Observed value.
    mean : float
        Expected value of ``x``.
    sd : float
        Positive standard deviation in the same units as ``x``.

    Returns
    -------
    float
        Natural logarithm of the normal density at ``x``.
    """
    if sd <= 0:
        raise ValueError("Standard deviation must be positive")
    z = (x - mean) / sd
    return -0.5 * log(2 * pi) - log(sd) - 0.5 * z * z


@njit
def bernoulli_logpmf(event: bool, p: float) -> float:
    """Return the log probability of a yes-or-no outcome.

    Parameters
    ----------
    event : bool
        Observed outcome, such as whether two records agree on a field.
    p : float
        Probability of ``True``, from zero to one inclusive.

    Returns
    -------
    float
        Log of ``p`` for ``True`` or of ``1 - p`` for ``False``. An impossible
        outcome gives ``-inf``.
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
def categorical_logpmf(k: int, probs: ArrayLike) -> float:
    """Return the log probability of one comparison level.

    Parameters
    ----------
    k : int
        Zero-based index of the observed level.
    probs : array_like of float, shape (n_levels,)
        Nonnegative probabilities summing to one. For example, with levels
        ordered as different, similar and exact, ``k=2`` selects an exact match.

    Returns
    -------
    float
        Log of ``probs[k]``, or ``-inf`` if the level is absent or has zero
        probability.
    """
    p = _probabilities(probs)
    if not _is_count(k) or k >= p.size:
        return -inf
    value = p.flat[int(k)]
    return log(value) if value else -inf


@njit
def binomial_logpmf(k: int, n: int, p: float) -> float:
    """Return the log probability of exactly ``k`` successes in ``n`` trials.

    Parameters
    ----------
    k : int
        Observed number of successes, such as agreements across fields.
    n : int
        Number of independent trials, at least zero.
    p : float
        Success probability shared by all trials, between zero and one inclusive.

    Returns
    -------
    float
        Binomial log probability, or ``-inf`` for an impossible count.
    """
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
def multinomial_logpmf(counts: ArrayLike, probs: ArrayLike) -> float:
    """Return the log probability of counts across comparison levels.

    Parameters
    ----------
    counts : array_like of int, shape (n_levels,)
        Number of observations at each level. Their sum is the fixed
        number of independent trials.
    probs : array_like of float, shape (n_levels,)
        Probability of each level on a single trial, in the same order as
        ``counts``. Entries must be nonnegative and sum to one.

    Returns
    -------
    float
        Multinomial log probability, or ``-inf`` for impossible counts.
        A level with zero probability may have a count of zero.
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
def poisson_logpmf(k: int, rate: float) -> float:
    """Return the Poisson log probability of an observed count.

    Parameters
    ----------
    k : int
        Observed count, such as the number of transcription errors.
    rate : float
        Expected count for the same observation. Must be nonnegative.

    Returns
    -------
    float
        Log probability of exactly ``k`` events, or ``-inf`` for an impossible
        count. When ``rate=0``, only zero events are possible.
    """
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
def dirichlet_logpdf(x: ArrayLike, alpha: ArrayLike) -> float:
    """Return the Dirichlet log density of a probability vector.

    Parameters
    ----------
    x : array_like of float, shape (n_levels,)
        Probabilities for at least two levels, such as degrees of agreement.
    alpha : array_like of float, shape (n_levels,)
        Positive concentrations in the same order as ``x``. The expected
        probabilities are ``alpha / sum(alpha)``.

    Returns
    -------
    float
        Log density on the open simplex. Returns ``-inf`` if any probability
        is zero or negative, or if the probabilities do not sum to one.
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
def zero_one_inflated_beta_logpdf(x: float, alpha: float, beta: float,
                                  p_zero: float, p_one: float) -> float:
    """Score similarities with separate probabilities for exact zeros and ones.

    Parameters
    ----------
    x : float
        Observed similarity in [0, 1].
    alpha, beta : float
        Positive beta shape parameters for scores strictly between 0 and 1.
    p_zero, p_one : float
        Probabilities of observing exactly 0 and exactly 1. Each must be
        nonnegative and their sum cannot exceed one.

    Returns
    -------
    float
        At 0 or 1, the log probability of that endpoint. Between them,
        the log of the beta density multiplied by ``1 - p_zero - p_one``.
        Impossible scores give ``-inf``.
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
def gamma_logpdf(x: float, shape: float, rate: float) -> float:
    """Return the gamma log density using the shape and rate convention.

    Parameters
    ----------
    x : float
        Nonnegative value, such as the precision of a measurement.
    shape : float
        Positive shape parameter.
    rate : float
        Positive reciprocal of the scale. The mean is ``shape / rate``.

    Returns
    -------
    float
        Log density at ``x``, or ``-inf`` for negative values. At zero the
        result is ``inf`` for shape below one, ``log(rate)`` for shape one,
        and ``-inf`` for shape above one.
    """
    _positive(shape)
    _positive(rate)
    if x < 0 or x == inf:
        return -inf
    if x == 0:
        return log(rate) if shape == 1 else (inf if shape < 1 else -inf)
    return shape * log(rate) - lgamma(shape) + (shape - 1.0) * log(x) - float(rate) * x


@njit
def inverse_gamma_logpdf(x: float, shape: float, scale: float) -> float:
    """Return the inverse gamma log density of a positive value.

    Parameters
    ----------
    x : float
        Observed value, such as a variance.
    shape : float
        Positive shape parameter.
    scale : float
        Positive scale parameter. The reciprocal ``1 / x`` follows a gamma
        distribution with this value as its rate and the same shape.

    Returns
    -------
    float
        Log density at ``x``, or ``-inf`` for ``x <= 0``.
    """
    _positive(shape)
    _positive(scale)
    if x <= 0:
        return -inf
    return shape * log(scale) - lgamma(shape) - (shape + 1.0) * log(x) - scale / x
