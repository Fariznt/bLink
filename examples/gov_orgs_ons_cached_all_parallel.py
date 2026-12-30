"""Run parallel ONS chains with restricted candidates, cached scoring and custom updates."""

import argparse

from linkage import link
from linkage.preprocessing import trigram_candidates

if __package__:
    from . import gov_orgs_ons_model as model
else:
    import gov_orgs_ons_model as model


def run(n_iter=400, chains=4):
    """Pool the second half of each chain to evaluate the hidden links."""
    data, groups, known, truth, a, b = model.load_data()
    candidates = trigram_candidates(a, b, top_k=10, known_links=known, groups=groups)
    result = link(
        model.loglik, model.log_prior, data, len(a), len(b), model.THETA0, n_iter,
        n_chains=chains, n_threads=8, burn_in=n_iter // 2,
        groups=groups, known_links=known, seed=1, within_group_swaps=True,
        candidates=candidates, score_row=model.score_row_cached, update_params=model.update_params,
    )
    return result.report(truth, a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=400, help="sweeps per chain")
    parser.add_argument("--chains", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    run(args.iterations, args.chains)
