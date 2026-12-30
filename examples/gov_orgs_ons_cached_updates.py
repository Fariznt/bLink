"""Combine cached ONS batch scoring with custom parameter updates."""

from linkage import link

if __package__:
    from . import gov_orgs_ons_model as model
else:
    import gov_orgs_ons_model as model


def run(n_iter=4000):
    """Fit the model and evaluate the hidden links after half the draws."""
    data, groups, known, truth, a, b = model.load_data()
    result = link(
        model.loglik, model.log_prior, data, len(a), len(b), model.THETA0, n_iter,
        burn_in=n_iter // 2,
        groups=groups, known_links=known, seed=1, within_group_swaps=True,
        score_row=model.score_row_cached, update_params=model.update_params,
    )
    return result.report(truth, a, b)


if __name__ == "__main__":
    run(model.iterations())
