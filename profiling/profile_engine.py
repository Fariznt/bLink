"""Measure the phases of one warm call to link()."""

from time import perf_counter

from linkage import _bindings, link


def profile_chain_runs(kwargs, ons):
    """For ONS, time the two name coefficients within the parameter step."""
    times = _bindings.Timers(prefix_length=2 if ons else 0)
    token = _bindings.timers.set(times)
    try:
        start = perf_counter()
        result = link(**kwargs)
        elapsed = perf_counter() - start
    finally:
        _bindings.timers.reset(token)

    trial = dict(initialization_s=times.started - start, link_sampling_s=times.link_sampling_s,
                 parameter_sampling_s=times.parameter_sampling_s)
    trial["other_s"] = elapsed - sum(trial.values())
    trial["total_s"] = elapsed
    if ons:
        trial["name_model_s"] = times.prefix_s
    return result, trial
