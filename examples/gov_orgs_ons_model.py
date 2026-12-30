"""Shared inputs and Numba callbacks for linking ONS names to establishments.

The first five parameters describe name similarity, the near-exact name
flag and log employment ratios. Two blocks of 50 describe state agreement.
"""

import argparse
import csv
from math import exp, inf, log, sqrt
from pathlib import Path

import numpy as np
from numba import njit

from linkage.distributions import bernoulli_logpmf, beta_logpdf, normal_logpdf
from linkage.preprocessing import token_set_similarity

DATA = Path(__file__).parent / "data" / "gov_orgs_ons.csv"
THETA0 = np.concatenate(([1.3, 4.7, 0.2, 1.0, 1.0], np.full(100, 0.7)))


def iterations():
    """Read the number of sweeps to run from the command line.

    Returns
    -------
    int
        The value of ``--iterations``, or 4,000 when omitted.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=4000)
    return parser.parse_args().iterations


def load_data(path=DATA):
    """Build the six likelihood arrays and keep evaluation labels separate."""
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    a = [row for row in rows if row["file"] == "A"]
    b = [row for row in rows if row["file"] == "B"]
    for records in (a, b):
        if any(int(row["row"]) != i for i, row in enumerate(records)):
            raise ValueError("Rows within each file must be in zero-based index order")

    names_a = [row["name"] for row in a]
    names_b = [row["name"] for row in b]
    # Only the beta likelihood requires similarities strictly inside (0, 1).
    dist = np.clip(token_set_similarity(names_a, names_b), 0.0001, 0.9999)
    states = [f"state_{s:02d}" for s in range(1, 51)]
    emp_a = np.array([[row[s] for s in states] for row in a], dtype=float)
    emp_b = np.array([[row[s] for s in states] for row in b], dtype=float)
    data = (dist, dist >= 0.9, emp_a.sum(axis=1), emp_b.sum(axis=1), emp_a != 0, emp_b != 0)
    groups = np.array([int(row["group"]) for row in a])
    known = np.array([int(row["known_b"]) for row in a])
    truth = np.array([int(row["true_b"]) for row in a])
    return data, groups, known, truth, names_a, names_b


@njit
def log_prior(theta):
    """Log density on the parameter scale used by the sampler, up to a constant."""
    intercept, phi, p_exact, mean, sd = theta[:5]
    if phi <= 0 or sd <= 0 or not 0 < p_exact < 1:
        return -inf

    # Precision has a normal prior truncated to positive values.
    # The uniform prior on p_exact contributes a constant on (0, 1).
    lp = -0.5 * ((intercept - 1.3) / 0.5) ** 2
    lp -= 0.5 * ((phi - 4.7) / 0.5) ** 2

    # Normal/inverse-gamma prior expressed in terms of sd rather than variance.
    lp -= 3 * log(sd) + (50 + mean**2) / sd**2
    for p in theta[5:]:
        if not 0 < p < 1:
            return -inf
        lp -= 0.3 * log(p) + 0.7 * log(1 - p)
    return lp


@njit
def _name_score(x, exact, mu, phi, p_exact):
    """Score an establishment's similarity and its thresholded name flag."""
    alpha = mu * phi
    beta = (1 - mu) * phi
    return beta_logpdf(x, alpha, beta) + bernoulli_logpmf(exact, p_exact)


@njit
def _company_score(total_a, total_b, flags_a, siblings, candidate, theta):
    """Compare employment totals and state coverage once per company."""
    residual = log(max(total_a, 1e-8)) - log(max(total_b, 1e-8))
    score = normal_logpdf(residual, theta[3], theta[4])

    # Zero and nonzero flags are complements. Both channels therefore see
    # the same agreement event but have separate agreement probabilities.
    n_states = len(flags_a)
    for s in range(n_states):
        present = siblings[s] or candidate[s]
        p_zero = theta[5 + s]
        p_nonzero = theta[5 + n_states + s]
        agree = present == flags_a[s]
        score += bernoulli_logpmf(agree, p_zero) + bernoulli_logpmf(agree, p_nonzero)
    return score


@njit
def _siblings(a_rows, b_rows, pos, mu, theta, data):
    """Accumulate the names, total and state union of all other copies."""
    dist, equal, _, tot_b, nz_a, nz_b = data
    score = 0.0
    total = 0.0
    present = np.zeros(nz_a.shape[1], np.bool_)
    for k in range(len(a_rows)):
        if k == pos:
            continue
        a, b = a_rows[k], b_rows[k]
        score += _name_score(dist[a, b], equal[a, b], mu, theta[1], theta[2])
        total += tot_b[b]
        for s in range(len(present)):
            if nz_b[b, s]:
                present[s] = True
    return score, total, present


@njit
def loglik(a_rows, b_rows, theta, data):
    """Score a whole company by combining its first link with the others."""
    dist, equal, tot_a, tot_b, nz_a, nz_b = data
    mu = 1.0 / (1.0 + exp(-theta[0]))
    score, total, present = _siblings(a_rows, b_rows, 0, mu, theta, data)
    a, b = a_rows[0], b_rows[0]
    score += _name_score(dist[a, b], equal[a, b], mu, theta[1], theta[2])
    return score + _company_score(tot_a[a], total + tot_b[b], nz_a[a], present, nz_b[b], theta)


@njit
def score_row(a_rows, b_rows, pos, candidates, theta, data, out):
    """Score every free B row, reusing the work for siblings of this A row."""
    dist, equal, tot_a, tot_b, nz_a, nz_b = data
    mu = 1.0 / (1.0 + exp(-theta[0]))
    base, total, present = _siblings(a_rows, b_rows, pos, mu, theta, data)
    a = a_rows[pos]
    for k, b in enumerate(candidates):
        name = _name_score(dist[a, b], equal[a, b], mu, theta[1], theta[2])
        company = _company_score(tot_a[a], total + tot_b[b], nz_a[a], present, nz_b[b], theta)
        out[k] = base + name + company


@njit
def score_row_cached(a_rows, b_rows, pos, candidates, theta, data, out):
    """Reuse the two possible state contributions across all candidates in this call."""
    dist, equal, tot_a, tot_b, nz_a, nz_b = data
    mu = 1.0 / (1.0 + exp(-theta[0]))
    base, total, present = _siblings(a_rows, b_rows, pos, mu, theta, data)
    a = a_rows[pos]

    # Siblings already cover some states. The candidate can only add coverage.
    # Rebuild the table when the row, its siblings or theta may have changed.
    n_states = len(present)
    state_score = np.empty((n_states, 2))
    for s in range(n_states):
        for flag in range(2):
            agree = (present[s] or flag == 1) == nz_a[a, s]
            state_score[s, flag] = (bernoulli_logpmf(agree, theta[5 + s])
                                    + bernoulli_logpmf(agree, theta[5 + n_states + s]))

    log_total_a = log(max(tot_a[a], 1e-8))
    for k, b in enumerate(candidates):
        name = _name_score(dist[a, b], equal[a, b], mu, theta[1], theta[2])
        residual = log_total_a - log(max(total + tot_b[b], 1e-8))
        company = normal_logpdf(residual, theta[3], theta[4])
        # Preserve the addition order in _company_score.
        for s in range(n_states):
            company += state_score[s, int(nz_b[b, s])]
        out[k] = base + name + company


@njit
def _beta_draw(alpha, beta):
    """Keep a draw in the open interval even when it rounds to an endpoint."""
    draw = np.random.beta(alpha, beta)
    return min(max(draw, np.nextafter(0.0, 1.0)), np.nextafter(1.0, 0.0))


@njit
def update_params(theta, links, groups, data):
    """Draw the 103 conjugate parameters and leave the two name coefficients for slicing."""
    _, equal, tot_a, tot_b, nz_a, nz_b = data
    n_groups = groups.max() + 1
    n_states = nz_a.shape[1]

    # Each name is an observation. Employment is reported once per group.
    n_exact = 0
    representative = np.empty(n_groups, np.int64)
    totals = np.zeros(n_groups)
    present = np.zeros((n_groups, n_states), np.bool_)
    for a, b in enumerate(links):
        g = groups[a]
        n_exact += equal[a, b]
        representative[g] = a
        totals[g] += tot_b[b]
        for s in range(n_states):
            if nz_b[b, s]:
                present[g, s] = True
    theta[2] = _beta_draw(1 + n_exact, 1 + len(links) - n_exact)

    # Reduce each company to a log total residual and a vector of agreements.
    residuals = np.empty(n_groups)
    agree = np.zeros(n_states)
    for g, a in enumerate(representative):
        residuals[g] = log(max(tot_a[a], 1e-8)) - log(max(totals[g], 1e-8))
        for s in range(n_states):
            agree[s] += present[g, s] == nz_a[a, s]

    # R uses a gamma rate. NumPy takes its reciprocal as the scale. Using
    # the sum of squares directly also works for just one company.
    mean = residuals.mean()
    ss = ((residuals - mean) ** 2).sum()
    n_n = 2 + n_groups
    v_n = 1 + n_groups
    rate = (ss + 100 + 2 * n_groups * mean**2 / n_n) / 2
    theta[4] = 1 / sqrt(np.random.gamma(v_n / 2, 1 / rate))
    theta[3] = np.random.normal(n_groups * mean / n_n, theta[4] / sqrt(n_n))

    # Independent beta draws for the two channels in each state.
    for s in range(n_states):
        alpha = 0.7 + agree[s]
        beta = 0.3 + (n_groups - agree[s])
        theta[5 + s] = _beta_draw(alpha, beta)
        theta[5 + n_states + s] = _beta_draw(alpha, beta)
    updated = np.ones(len(theta), np.bool_)
    updated[:2] = False
    return updated
