"""Run four independent chains on 256 noisy measurements and 1,024 partners."""

from linkage import link

if __package__:
    from .synthetic_simple import DATA, load_data, loglik, log_prior
else:
    from synthetic_simple import DATA, load_data, loglik, log_prior


def run():
    """Use one thread per chain and pool the retained draws for reporting."""
    a, b, truth = load_data(DATA.with_name("synthetic_large.csv"))
    result = link(loglik, log_prior, (a, b), len(a), len(b), theta0=[0.0],
                  n_iter=50, seed=7, n_chains=4, n_threads=4, burn_in=10)
    print(f"Estimated offset {result.theta[:, result.burn_in:, 0].mean():.3f} (true offset 0.4)")
    return result.report(truth, a.round(3), b)


if __name__ == "__main__":
    run()
