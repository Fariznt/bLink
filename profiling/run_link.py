"""Isolated worker for the C sampler with Numba callbacks."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from examples import gov_orgs_ons_model as ons, synthetic_simple as synthetic
from linkage import _bindings, link
from linkage.preprocessing import trigram_candidates
from profiling.workloads import LARGE, SYNTHETIC


def inputs(config, path):
    """Return link arguments and evaluation labels from the prepared arrays.

    Parameters
    ----------
    config : dict
        Workload settings from the benchmark driver.
    path : Path
        Temporary NumPy archive containing the selected dataset.
    """
    options = dict(n_iter=config["iterations"], n_chains=config["chains"],
                   seed=config["seed"], burn_in=config["burn_in"])
    if config["threads"] > 1:
        options["n_threads"] = config["threads"]
    with np.load(path) as arrays:
        if config["case"] in (SYNTHETIC, LARGE):
            a, b = arrays["a"], arrays["b"]
            options.update(loglik=synthetic.loglik, log_prior=synthetic.log_prior,
                           data=(a, b), n_a=len(a), n_b=len(b), theta0=[0.0])
        else:
            data = tuple(arrays[f"arr_{i}"] for i in range(6))
            # The model takes the intercept on the logit scale. Keep the
            # example's employment and state parameters unchanged.
            start = config["ons_name_start"]
            theta0 = ons.THETA0.copy()
            theta0[:3] = start["intercept"], start["precision"], start["p_exact"]
            scorer = ons.score_row_cached if config.get("cached_score_row") else ons.score_row
            options.update(loglik=ons.loglik, log_prior=ons.log_prior, data=data,
                           n_a=len(data[2]), n_b=len(data[3]), theta0=theta0,
                           groups=arrays["groups"], known_links=arrays["known"],
                           score_row=scorer if config["score_row"] else None,
                           update_params=ons.update_params if config["update_params"] else None)
        return options, arrays["truth"]


def grade(result, options, truth):
    """Check all sampled assignments and grade only held-out rows after burn-in.

    Parameters
    ----------
    result : LinkResult
        Samples from one complete call.
    options : dict
        Link arguments including dimensions and any fixed links.
    truth : ndarray
        Zero-based true partners or -1 for rows excluded from evaluation.
    """
    links = result.links
    if links.shape != (options["n_chains"], options["n_iter"], options["n_a"]):
        raise ValueError("Unexpected number of sampled assignments")
    if links.min() < 0 or links.max() >= options["n_b"] or np.any(np.diff(np.sort(links)) <= 0):
        raise ValueError("Invalid one-to-one assignment")
    if "known_links" in options:
        known = options["known_links"]
        fixed = known >= 0
        if np.any(links[:, :, fixed] != known[fixed]):
            raise ValueError("Fixed links changed during sampling")
    if options.get("candidates") is not None:
        for a, row in enumerate(options["candidates"]):
            if not np.isin(links[:, :, a], row).all():
                raise ValueError("Sampled a partner outside the candidate list")
    if not np.isfinite(result.theta).all():
        raise ValueError("Nonfinite parameter draws")

    rows = truth >= 0
    best, _ = result.best_links()
    return {"tuning_sweeps": result.tuning,
            "links_sha256": sha256(links).hexdigest(),
            "theta_sha256": sha256(result.theta).hexdigest(),
            "correct": int((best[rows] == truth[rows]).sum()), "evaluated": int(rows.sum()),
            "mean_p_true": float((links[:, result.burn_in:, rows] == truth[rows]).mean())}


def main(request, response, paired=False):
    """Read a JSON request and write wall times, diagnostics and recovery metrics."""
    config = json.loads(request.read_text())
    kwargs, truth = inputs(config, request.parent / config["arrays"])
    profile = config["mode"] == "profile"
    if config["top_k"] is not None:
        with np.load(request.parent / "names.npz") as names:
            a, b = names["a"].tolist(), names["b"].tolist()

        def build_candidates():
            """Rebuild the allowed B lists from names inside each timed call.

            Returns
            -------
            list of list of int
                B indices for each A row after reserving known partners
                and combining the candidates of rows in the same group.
            """
            return trigram_candidates(a, b, config["top_k"], known_links=kwargs["known_links"],
                                      groups=kwargs["groups"])

    # The first call uses the full benchmark budget so its cost is comparable
    # with warm calls. Diagnostics need only one sweep to compile the callbacks.
    warmup = dict(kwargs, n_iter=1, burn_in=0) if profile else kwargs
    start = perf_counter_ns()
    if config["top_k"] is not None:
        warmup["candidates"] = build_candidates()
    first = link(**warmup)
    first_s = (perf_counter_ns() - start) / 1e9
    del first

    runs = []
    for _ in range(config["repeats"]):
        if paired:
            # The other build stays idle. Keep coordination outside the timer.
            print("ready", flush=True)
            input()
        start = perf_counter_ns()
        if config["top_k"] is not None:
            kwargs["candidates"] = build_candidates()
            blocking_s = (perf_counter_ns() - start) / 1e9
        if profile:
            from profiling.profile_engine import profile_chain_runs
            result, trial = profile_chain_runs(kwargs, config["case"] not in (SYNTHETIC, LARGE))
            if config["top_k"] is not None:
                trial["total_s"] += blocking_s
        else:
            result = link(**kwargs)
            trial = {"total_s": (perf_counter_ns() - start) / 1e9}

        if config["top_k"] is not None:
            trial["blocking_s"] = blocking_s
        trial.update(grade(result, kwargs, truth))
        runs.append(trial)
        del result

    if paired:
        print("done", flush=True)
        input()
    peak = None
    if sys.platform in ("linux", "darwin"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "linux":
            peak *= 1024
    workers = min(config["threads"], config["chains"])
    result = dict(runs=runs, engine="c", peak_rss_bytes=peak, chain_workers=workers,
                  first_call_s=first_s, first_call_iterations=warmup["n_iter"])
    # The Level 1 checkout used for comparisons predates candidate threading.
    if hasattr(_bindings, "OPENMP"):
        result.update(threads_per_chain=config["threads"] // workers, openmp=_bindings.OPENMP,
                      min_candidates_per_worker=_bindings.MIN_CANDIDATES_PER_WORKER)
    if hasattr(_bindings, "MIN_GROUPS_PER_WORKER"):
        result["min_groups_per_worker"] = _bindings.MIN_GROUPS_PER_WORKER
    response.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), paired=sys.argv[3:] == ["--paired"])
