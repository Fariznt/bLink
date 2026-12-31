"""Measure the parameter step at different group counts with all links fixed.

Force 1, 2, 4 and 8 workers below the production cutoff in this process only.
The same proposals must produce identical parameter draws at every team size.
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
    from examples import gov_orgs_ons_model as ons, synthetic_simple as synthetic
    from linkage import _bindings
    from .profile_engine import profile_chain_runs
    from .workloads import ONS_NAME_START

    data, groups, known, truth, *_ = ons.load_data()
    partners = np.maximum(known, truth)
    theta = ons.THETA0.copy()
    theta[:3] = [ONS_NAME_START[k] for k in ("intercept", "precision", "p_exact")]
    a, b, matches = synthetic.load_data(synthetic.DATA.with_name("synthetic_large.csv"))
    result = dict(metadata=metadata(), openmp=_bindings.OPENMP, unit="ms per parameter sweep",
                  min_groups_per_worker=1, production_minimum=_bindings.MIN_GROUPS_PER_WORKER,
                  seed=1, measurements={})
    _bindings.MIN_GROUPS_PER_WORKER = 1
    for case in ("ons", "synthetic"):
        measurements = result["measurements"][case] = {}
        counts = [12, 16, 24, 32, 48, 64, 96, 107]
        if case == "synthetic":
            counts.extend([128, 192, 256])
        for count in counts:
            if case == "ons":
                # Keep whole companies, including all copies of each chosen row.
                rows = np.isin(groups, np.unique(groups)[:count])
                subset = tuple(x[rows] if i in (0, 1, 2, 4) else x for i, x in enumerate(data))
                opts = dict(loglik=ons.loglik, log_prior=ons.log_prior, data=subset,
                            n_a=int(rows.sum()), n_b=len(data[3]), groups=groups[rows],
                            known_links=partners[rows], theta0=theta, n_iter=2)
            else:
                opts = dict(loglik=synthetic.loglik, log_prior=synthetic.log_prior,
                            data=(a, b), n_a=count, n_b=len(b), known_links=matches[:count],
                            theta0=[0.0], n_iter=200)
            times = {n: [] for n in (1, 2, 4, 8)}
            reference = None
            for i in range(6):
                for n in (reversed(times) if i % 2 else times):
                    draws, trial = profile_chain_runs(dict(opts, n_threads=n, seed=1, burn_in=0),
                                                      case == "ons")
                    if reference is None:
                        reference = draws.theta.tobytes()
                    if draws.theta.tobytes() != reference or trial["group_workers"] != n:
                        raise RuntimeError("Unexpected parameter draws or group team size")
                    if i:
                        times[n].append(1000 * trial["parameter_sampling_s"] / opts["n_iter"])
            measurements[count] = dict(sweeps=opts["n_iter"], runs=times)
            print(case, count, *(round(median(v), 5) for v in times.values()), flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory = ROOT / "profiling/results/S9-3-groups" / stamp
    directory.mkdir(parents=True)
    (directory / "group-cutoff.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
