"""Link ONS names with batched scoring and conjugate updates."""

from linkage import link

if __package__:
    from . import gov_orgs_ons_model as model
else:
    import gov_orgs_ons_model as model


def run(n_iter=4000):
    """Score each row in a batch and draw 103 parameters with custom updates.

    Parameters
    ----------
    n_iter : int, default 4000
        Number of sweeps to run. Discard the first half before reporting.

    Returns
    -------
    correct : int
        Number of held-out A rows whose most frequent partner is correct.
    mean_true : float
        Average fraction of retained draws assigned to the true partner
        across the held-out rows.
    """
    data, groups, known, truth, a, b = model.load_data()
    result = link(
        model.loglik, model.log_prior, data, len(a), len(b), model.THETA0, n_iter,
        burn_in=n_iter // 2,
        groups=groups, known_links=known, seed=1, within_group_swaps=True,
        score_row=model.score_row, update_params=model.update_params,
    )
    return result.report(truth, a, b)


if __name__ == "__main__":
    run(model.iterations())
