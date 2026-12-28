"""Measure sampler phases and count work in independent diagnostic passes."""

from contextlib import ExitStack
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from linkage import engine


def phases(kwargs, ons):
    """Time the Python sampler's phases, including the two ONS name updates.

    Parameters
    ----------
    kwargs : dict
        Complete arguments for a fresh link call.
    ons : bool
        Whether coordinates 0 and 1 are the ONS beta regression parameters.

    Returns
    -------
    tuple
        The sampled result and the wall times in seconds. The name model is
        a subset of parameter sampling and is excluded from the phase sum.
    """
    times = dict(link_sampling_s=0, swap_sampling_s=0, parameter_sampling_s=0)

    def timed(function, key):
        """Accumulate elapsed nanoseconds for one engine function."""
        def wrapper(*args, **options):
            before = perf_counter_ns()
            if "initialization_s" not in times:
                # The first phase begins after allocation and chain setup.
                times["initialization_s"] = before - start
            result = function(*args, **options)
            times[key] += perf_counter_ns() - before
            return result
        return wrapper

    # Install timers only for the diagnostic call. No changes to the public API.
    with ExitStack() as stack:
        for function, key in (("_sweep", "link_sampling_s"), ("_swap_sweep", "swap_sampling_s"),
                              ("_update", "parameter_sampling_s")):
            stack.enter_context(patch.object(engine, function, timed(getattr(engine, function), key)))

        if ons:
            times["name_model_s"] = 0
            draw = engine.draw_coordinate
            timed_draw = timed(draw, "name_model_s")

            def coordinate(theta, index, log_density, rng):
                """Time just the intercept and precision slice draws."""
                return (timed_draw if index < 2 else draw)(theta, index, log_density, rng)

            stack.enter_context(patch.object(engine, "draw_coordinate", coordinate))

        start = perf_counter_ns()
        result = engine.link(**kwargs)
        elapsed = perf_counter_ns() - start

    if "initialization_s" not in times or not times["parameter_sampling_s"]:
        raise RuntimeError("Missing sampler phases. Check the engine timing hooks.")
    times["other_s"] = elapsed - sum(times[k] for k in (
        "initialization_s", "link_sampling_s", "swap_sampling_s", "parameter_sampling_s"))
    times["total_s"] = elapsed
    return result, {key: ns / 1e9 for key, ns in times.items()}


def counters(kwargs, expected):
    """Count calls in a replay so Python wrappers cannot inflate phase times.

    Parameters
    ----------
    kwargs : dict
        Same link arguments and seed as the timed diagnostic call.
    expected : LinkResult
        Draws from the timed call, used to verify the replay.
    """
    counts = dict(candidate_scores=0, loglik_calls=0, score_row_calls=0,
                  slice_draws=0, density_evaluations=0)
    original_draw = engine.draw_coordinate

    def coordinate(theta, index, log_density, rng):
        """Count density evaluations, including proposals outside prior support."""
        def density():
            counts["density_evaluations"] += 1
            return log_density()

        counts["slice_draws"] += 1
        return original_draw(theta, index, density, rng)

    def loglik(*args):
        """Count scalar evaluations from all phases."""
        counts["loglik_calls"] += 1
        return kwargs["loglik"](*args)

    def score_row(*args):
        """Count batched callback invocations independently of batch size."""
        counts["score_row_calls"] += 1
        return kwargs["score_row"](*args)

    # All ordinary moves end in a draw from a vector of candidate scores.
    # Exclude the binary keep/swap decisions from this count.
    draw_link = engine._draw_link
    sweep = engine._sweep

    def count_candidates(scores, rng):
        counts["candidate_scores"] += len(scores)
        return draw_link(scores, rng)

    def ordinary(*args):
        with patch.object(engine, "_draw_link", count_candidates):
            return sweep(*args)

    replay = dict(kwargs, loglik=loglik)
    if kwargs.get("score_row") is not None:
        replay["score_row"] = score_row
    with patch.object(engine, "_sweep", ordinary), patch.object(engine, "draw_coordinate", coordinate):
        result = engine.link(**replay)
    np.testing.assert_array_equal(result.links, expected.links)
    np.testing.assert_array_equal(result.theta, expected.theta)
    if counts["slice_draws"]:
        counts["evaluations_per_slice"] = counts["density_evaluations"] / counts["slice_draws"]
    return counts
