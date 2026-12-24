"""Univariate slice sampling for parameters without a custom Gibbs update."""

import math


def draw_coordinate(theta, index, log_density, rng):
    """Replace one parameter with a draw from its conditional distribution.

    Parameters
    ----------
    theta : ndarray of float
        Current parameter vector, modified in place during sampling.
    index : int
        Zero-based position of the parameter to redraw.
    log_density : callable
        Function of no arguments that reads the current ``theta`` and returns
        the log posterior up to an additive constant.
    rng : numpy.random.Generator
        Random stream for the slice height, interval and proposals.

    Raises
    ------
    ValueError
        If the log posterior at the starting point is nonfinite.

    Notes
    -----
    Neal's stepping-out procedure randomly divides a finite budget of unit
    steps between the ends of the interval. This keeps the move reversible
    even when the slice is wider than the budget.
    """
    start = theta[index]
    current = log_density()
    if not math.isfinite(current):
        raise ValueError("Slice sampling needs a finite current log posterior")

    # Taking log of a uniform draw is equivalent to negating an exponential.
    height = current - rng.exponential()
    left = start - rng.random()
    right = left + 1.0
    left_steps = rng.integers(100)
    right_steps = 99 - left_steps

    # Step out until each end leaves the slice or uses its share of the steps.
    for _ in range(left_steps):
        theta[index] = left
        if log_density() <= height:
            break
        left -= 1.0
    for _ in range(right_steps):
        theta[index] = right
        if log_density() <= height:
            break
        right += 1.0

    # Each rejection removes only the part beyond the proposal. Keep the
    # starting point inside the interval so there is always a feasible draw.
    while True:
        proposal = rng.uniform(left, right)
        theta[index] = proposal
        if log_density() >= height:
            return
        if proposal < start:
            left = proposal
        else:
            right = proposal
