"""Combine trigram restriction, batched scoring and custom parameter updates."""

from linkage import link
from linkage.preprocessing import trigram_candidates

if __package__:
    from . import gov_orgs_ons_model as model
else:
    import gov_orgs_ons_model as model


def run(n_iter=4000):
    """Use name-based candidate lists, batch scoring and custom parameter draws.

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
    candidates = trigram_candidates(a, b, top_k=10, known_links=known, groups=groups)
    result = link(
        model.loglik, model.log_prior, data, len(a), len(b), model.THETA0, n_iter,
        burn_in=n_iter // 2,
        candidates=candidates, groups=groups, known_links=known, seed=1, within_group_swaps=True,
        score_row=model.score_row, update_params=model.update_params,
    )
    return result.report(truth, a, b)


if __name__ == "__main__":
    run(model.iterations())
