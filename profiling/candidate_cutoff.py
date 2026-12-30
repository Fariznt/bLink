"""Find the candidate counts at which threading speeds up a single row update.

This standalone benchmark bypasses the minimum chunk size and compares 1, 2, 4
and 8 threads on the same candidate lists with fixed model parameters. It saves
timings to JSON to guide the choice of cutoff. It never changes package defaults.
"""

from datetime import datetime, timezone
import json
import os
from statistics import median

from .benchmark import ROOT, THREADS, metadata


def main():
    for key in THREADS:
        os.environ[key] = "1"
    import numpy as np
    from numba import njit
    from examples import gov_orgs_ons_model as ons, synthetic_simple as synthetic
    from linkage import _bindings
    from .profile_engine import profile_chain_runs
    from .workloads import ONS_NAME_START

    @njit
    def hold_parameters(theta, links, groups, data):
        return np.ones(len(theta), dtype=np.bool_)

    # Keep one sibling fixed while repeatedly updating the first unknown row.
    # Reserve one extra unused B row so even a singleton list takes the ordinary sweep.
    data, groups, known, truth, *_ = ons.load_data()
    rows = np.flatnonzero(groups == groups[0])
    assert len(rows) == 2
    a, b = synthetic.load_data(synthetic.DATA.with_name("synthetic_large.csv"))[:2]
    theta = ons.THETA0.copy()
    theta[:3] = [ONS_NAME_START[k] for k in ("intercept", "precision", "p_exact")]
    sibling = int(truth[rows[1]])
    if sibling < 0:
        sibling = int(known[rows[1]])
    partners = np.delete(np.arange(1200), sibling)[:961]
    company = dict(loglik=ons.loglik, log_prior=ons.log_prior, theta0=theta,
                   data=tuple(x[rows] if i in (0, 1, 2, 4) else x for i, x in enumerate(data)),
                   n_a=2, n_b=1200, groups=[0, 0], known_links=[-1, sibling])
    cheap = dict(loglik=synthetic.loglik, log_prior=synthetic.log_prior,
                 theta0=[0.0], data=(a, b), n_a=1, n_b=len(b))
    cases = {"scalar": company, "batch": dict(company, score_row=ons.score_row),
             "cached": dict(company, score_row=ons.score_row_cached), "synthetic": cheap}

    result = dict(metadata=metadata(), openmp=_bindings.OPENMP, unit="us per link sweep",
                  min_candidates_per_worker=1, production_minimum=_bindings.MIN_CANDIDATES_PER_WORKER,
                  rows=rows.tolist(), sibling=sibling, seed=1, measurements={})
    # Force the split only in this diagnostic process, including below the production cutoff.
    _bindings.MIN_CANDIDATES_PER_WORKER = 1
    for name, args in cases.items():
        measurements = result["measurements"][name] = {}
        for count in (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 192, 256, 384, 512, 769, 961):
            candidates = [np.arange(count)] if name == "synthetic" else [partners[:count], [sibling]]
            repeats = max(32, min(1000, 12000 // count))
            opts = dict(args, n_iter=repeats, candidates=candidates, seed=1,
                        burn_in=0, update_params=hold_parameters)
            times = {n: [] for n in (1, 2, 4, 8)}
            reference = None
            for i in range(6):
                for n in (reversed(times) if i % 2 else times):
                    draws, trial = profile_chain_runs(dict(opts, n_threads=n), False)
                    if reference is None:
                        reference = draws.links
                    np.testing.assert_array_equal(reference, draws.links)
                    if trial["peak_candidate_workers"] != min(n, count):
                        raise RuntimeError("OpenMP team smaller than requested")
                    if i:
                        times[n].append(1e6 * trial["link_sampling_s"] / repeats)
            measurements[count] = dict(sweeps=repeats, runs=times)
            print(name, count, *(round(median(v), 3) for v in times.values()), flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory = ROOT / "profiling/results/S9-2-candidates" / stamp
    directory.mkdir(parents=True)
    (directory / "candidate-cutoff.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
