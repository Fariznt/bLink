"""Measure the phases of one warm call to link()."""

from time import perf_counter

from linkage import _bindings, link


def profile_chain_runs(kwargs, ons):
    """Measure wall time once and collect independent C timers in chain order."""
    times = [_bindings.Timers(prefix_length=2 if ons else 0)
             for _ in range(kwargs.get("n_chains", 1))]
    token = _bindings.timers.set(times)
    try:
        start = perf_counter()
        result = link(**kwargs)
        elapsed = perf_counter() - start
    finally:
        _bindings.timers.reset(token)

    trial = dict(total_s=elapsed, initialization_s=min(t.started for t in times) - start)
    phases = []
    for t in times:
        chain = dict(start_s=t.started - start, end_s=t.finished - start,
                     link_sampling_s=t.link_sampling_s, parameter_sampling_s=t.parameter_sampling_s)
        chain["parallel_rows"] = t.parallel_rows
        chain["peak_candidate_workers"] = max(1, t.peak_workers)
        chain["parallel_densities"] = t.parallel_densities
        chain["group_workers"] = max(1, t.group_workers)
        if ons:
            chain["name_model_s"] = t.prefix_s
        phases.append(chain)
    if len(times) > 1:
        trial["chains"] = phases
    else:
        for key in ("parallel_rows", "peak_candidate_workers", "parallel_densities", "group_workers"):
            trial[key] = phases[0][key]

    # Preserve the serial breakdown only when phases cannot overlap.
    if len(times) == 1 or kwargs.get("n_threads", 1) == 1:
        trial["link_sampling_s"] = sum(t.link_sampling_s for t in times)
        trial["parameter_sampling_s"] = sum(t.parameter_sampling_s for t in times)
        trial["other_s"] = (elapsed - trial["initialization_s"] - trial["link_sampling_s"]
                            - trial["parameter_sampling_s"])
        if ons:
            trial["name_model_s"] = sum(t.prefix_s for t in times)
    return result, trial
