"""Match noisy scalar measurements with a shared unknown offset."""

import csv
from pathlib import Path

import numpy as np
from numba import njit

from linkage import link
from linkage.distributions import normal_logpdf

DATA = Path(__file__).parent / "data" / "synthetic_simple.csv"


@njit
def loglik(a_rows, b_rows, theta, data):
    """Score the measurement difference under unit Gaussian noise."""
    a, b = data
    return normal_logpdf(a[a_rows[0]] - b[b_rows[0]], theta[0], 1.0)


@njit
def log_prior(theta):
    """Use a standard normal prior for the offset."""
    return normal_logpdf(theta[0], 0.0, 1.0)


def load_data(path=DATA):
    """Read the two measurement arrays and the held-out B indices from a CSV path."""
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    a = np.array([float(r["value"]) for r in rows if r["file"] == "A"])
    b = np.array([float(r["value"]) for r in rows if r["file"] == "B"])
    truth = np.array([int(r["true_b"]) for r in rows if r["file"] == "A"])
    return a, b, truth


def run():
    """Fit two chains and grade the links against the held-out B indices."""
    a, b, truth = load_data()
    result = link(loglik, log_prior, (a, b), len(a), len(b), theta0=[0.0],
                  n_iter=500, seed=7, n_chains=2, burn_in=100)
    print(f"Estimated offset {result.theta[:, result.burn_in:, 0].mean():.3f} (true offset 0.4)")
    return result.report(truth, a.round(3), b)


if __name__ == "__main__":
    run()
