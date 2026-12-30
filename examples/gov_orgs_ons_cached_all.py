"""Restrict ONS candidates and use cached batch scoring with custom updates."""

from linkage import link
from linkage.preprocessing import trigram_candidates

if __package__:
    from . import gov_orgs_ons_model as model
else:
    import gov_orgs_ons_model as model


def run(n_iter=4000):
    """Fit the model and evaluate the hidden links after half the draws."""
    data, groups, known, truth, a, b = model.load_data()
    candidates = trigram_candidates(a, b, top_k=10, known_links=known, groups=groups)
    result = link(
        model.loglik, model.log_prior, data, len(a), len(b), model.THETA0, n_iter,
        burn_in=n_iter // 2,
        candidates=candidates, groups=groups, known_links=known, seed=1, within_group_swaps=True,
        score_row=model.score_row_cached, update_params=model.update_params,
    )
    return result.report(truth, a, b)


if __name__ == "__main__":
    run(model.iterations())
