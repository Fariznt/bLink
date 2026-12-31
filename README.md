# Bayesian record linkage

[`link()`](linkage/engine.py) uses Gibbs sampling to estimate record links and model parameters. Each draw matches every A row to a distinct B row. For one-to-many linkage, supply one A row per link and give rows representing the same record a common group label. For example, `groups=[7, 7, 9]` lets you score company 7's two establishments together and company 9's single establishment separately.

## Getting started

From the repository root, install the package with Python 3.10 or newer. Building from source requires an OpenMP-capable C compiler and the matching OpenMP runtime. Reinstall after changing the C source.

```sh
python -m venv .venv
.venv/bin/python -m pip install -e .
```

For a macOS source build with Apple Clang, install LLVM OpenMP and point the build at its headers and libraries. Run these commands in the project environment.

```sh
brew install libomp
CPPFLAGS="-I$(brew --prefix libomp)/include" LDFLAGS="-L$(brew --prefix libomp)/lib -Wl,-rpath,$(brew --prefix libomp)/lib" .venv/bin/python -m pip install -e .
```

## C sampler and callbacks

Decorate every model callback with Numba's `@njit`. The [Python bindings](linkage/_bindings.py) call the C sampler once per chain and release the GIL for that call. Each chain has its own working arrays and NumPy random generator.

The keyword-only `n_threads=1` sets the total thread budget. The sampler prioritizes independent chains and divides the budget equally among them. For example, `n_chains=3, n_threads=8` gives each chain two threads and leaves two unused. If chains outnumber threads, the remaining chains wait for a worker.

Within each chain, OpenMP threads share two kinds of work. If OpenMP supplies fewer threads than requested, sampling stops with a `RuntimeError`.

- **Links.** Threads score candidates for one A row, with at least 32 eligible candidates per worker. One thread draws the partner before the next row starts.
- **Parameters.** For each slice proposal, threads evaluate `loglik` across groups, with at least 12 groups per worker. The chain adds the scores in group order. This works even with short candidate lists. Each chain still calls `update_params` once per sweep when supplied.

Scorers must be deterministic and safe to call concurrently. A threaded `score_row` may receive a contiguous subset of the candidates. Write each candidate's full score to the corresponding output slot regardless of the other candidates in the batch. Serial scoring still supplies the whole list. With a fixed seed, changing thread counts preserves draw order, including NumPy random draws in compiled parameter updates.

The [Numba adapters](linkage/_callbacks.py) compile on first use and reuse code for arrays with the same dtypes and ranks. The bindings copy strided or unaligned data to aligned C-order arrays as needed. If a callback raises an exception during sampling, the sampler stops and identifies the function. To debug it, call the function directly with a small input, for example `loglik.py_func(a_rows, b_rows, theta, data)`.

## Run the examples

Each command reads a prepared CSV and prints its predictions alongside the held-out answers.

```sh
.venv/bin/python -m examples.synthetic_simple
.venv/bin/python -m examples.synthetic_large
.venv/bin/python -m examples.gov_orgs_ons
.venv/bin/python -m examples.gov_orgs_ons_parallel
.venv/bin/python -m examples.gov_orgs_ons_cached_all_parallel --chains 8
.venv/bin/python -m examples.gov_orgs_ons_score_row
.venv/bin/python -m examples.gov_orgs_ons_update_params
.venv/bin/python -m examples.gov_orgs_ons_sr_up
.venv/bin/python -m examples.gov_orgs_ons_restriction
.venv/bin/python -m examples.gov_orgs_ons_all
.venv/bin/python -m examples.gov_orgs_ons_cached
.venv/bin/python -m examples.gov_orgs_ons_cached_updates
.venv/bin/python -m examples.gov_orgs_ons_cached_all
```

The [synthetic example](examples/synthetic_simple.py) estimates a shared offset from noisy measurements. The [larger example](examples/synthetic_large.py) uses the same model with 256 rows, 1,024 possible partners and four chains running concurrently.

The ONS examples use the same [model](examples/gov_orgs_ons_model.py), data, seed and within-group swaps. They vary the optional callbacks and candidate restriction. The single-chain examples default to 4,000 iterations.

The [default parallel example](examples/gov_orgs_ons_parallel.py) uses scalar scoring and splits long lists across threads. The [cached parallel example](examples/gov_orgs_ons_cached_all_parallel.py) uses cached batch scoring, custom updates and restricted candidates. Both default to four chains of 400 iterations with an eight-thread budget. Use `--chains 8` for eight chains and `--iterations` to change the sweeps per chain.

The cached examples pass `model.score_row_cached` as the existing `score_row` argument. For each state, a candidate either has employees there or it doesn't. The scorer calculates the two possible contributions once per batch, accounting for any employees at sibling establishments. Each candidate then needs one lookup per state. The table is local to that call. See the [benchmark results](profiling/summary.md).

[Gov Orgs ONS.csv](examples/Gov%20Orgs%20ONS.csv) supplies the institution names. Employment, group membership, errors and links are simulated. The three [experimental CSVs](examples/data/) are included. To regenerate them, run `.venv/bin/python -m examples.prepare_data`. The [preparation script](examples/prepare_data.py) keeps known links in `known_b` and evaluation labels in `true_b`. A value of `-1` excludes a row from that role.

[Testing instructions](tests/README.md) cover unit tests, end-to-end example tests and comparisons against saved R runs. Only the R comparisons require `Rscript`.

The [profiling guide](profiling/README.md) describes how to time the examples and compare the package with the sampler in `checkAlgoMult.r`.

## Prepare model data

Import these helpers from [`linkage.preprocessing`](linkage/preprocessing.py). Pass the resulting NumPy arrays in the `data` tuple. Keep both files in the same row order you use for `link()`.

| Field | Helper | What to read in `loglik` |
|---|---|---|
| One category per record | `codes_a, codes_b = encode_categories(a, b)` | Compare `codes_a[i]` and `codes_b[j]` when both are nonnegative. `None` and NaN get −1. |
| Multiple labels per record | `flags_a, flags_b = encode_sets(a, b)` | Dense Boolean rows share columns in sorted label order. Combine partners with `flags_b[j] \| flags_b[k]` for a group. |
| Latitude and longitude in degrees | `km = haversine_distance(a, b)` | `km[i, j]` is the distance in kilometers. Missing coordinates produce NaN. |
| Text | `edit_similarity(a, b)`, `jaro_winkler_similarity(a, b)`, `token_set_similarity(a, b)` | Read the score at `[i, j]` for whole-string edits, names with shared prefixes or reordered words, respectively. |

An empty collection means known absence. If a field is unobserved, carry a separate mask or check its missing code in the likelihood. Two missing codes compare equal, and a NaN distance would give an invalid log score.

## Restrict eligible pairs

Pass `candidates=[[0, 2], [1, 2]]` to allow A0 to match B0 or B2 and A1 to match B1 or B2. Supply one list per A row, including known links. The engine checks that every A row can have a distinct partner and only scores eligible pairs. The [ONS example](examples/gov_orgs_ons_restriction.py) uses the [trigram helper](linkage/preprocessing.py) to build these lists from names. A missing candidate gets zero probability, even if it is the true match.

## A single numeric signal

Here the measurement on A differs from its partner on B by an unknown offset plus standard normal noise. The prior on the offset is standard normal. The sampler learns the offset along with the links.

```python
import numpy as np
from numba import njit
from linkage import link

@njit
def loglik(a_rows, b_rows, theta, data):
    """Log likelihood of one pair, up to a constant."""
    first, second = data
    residual = first[a_rows[0]] - second[b_rows[0]] - theta[0]
    return -0.5 * residual**2

@njit
def log_prior(theta):
    """Log prior on the measurement offset."""
    return -0.5 * theta[0]**2

data = (np.array([21., 9.]), np.array([8., 30., 20.]))
result = link(loglik, log_prior, data, n_a=2, n_b=3, theta0=[0.],
              n_iter=500, burn_in=100, n_chains=2, seed=7)
rows, probability = result.best_links()
print(rows, probability)
```

Indices start at zero. Set `known_links[a]` to a fixed B index or to `-1` for an unknown link. Each chain starts from a random assignment of the unknown rows. Each iteration stores the links and parameters after both updates. `result.links` and `result.theta` have dimensions (chains, iterations, rows or parameters).

`best_links` pools the retained samples from each chain. Its probabilities are the observed frequencies of the per-row modes. Two A rows can have the same most frequent match even though no draw uses a B row twice. To see which partners were assigned together, inspect a single draw such as `result.links[0, -1]`.

## Burn-in and automatic slice tuning

`link(burn_in=...)` sets how many initial draws per chain to skip in summaries. The default is `n_iter // 5`. Each slice width starts at one and adjusts based on how often the interval expands or shrinks. Tuning ends after at most `min(burn_in, 400, n_iter // 5)` sweeps. Set `burn_in=0` in `link()` to disable tuning.

`result.links` and `result.theta` keep all draws. To try another cutoff without rerunning the sampler, pass `burn_in` to `best_links()` or `report()`. Both honor your cutoff and warn if it falls before `result.tuning`, the last sweep used for tuning across all chains. This leaves the default `result.burn_in` unchanged.

## How the sampler works

- [Link step](linkage/_sampler.c#L195) — With spare B rows, release one unknown link at a time. Draw from all eligible free B rows, including the old partner. An optional `score_row` callback scores a batch in one call.
- **Equal file sizes** — Every B row is occupied. For each unknown A row, the engine picks a different unknown row uniformly and draws between keeping and swapping their partners. It evaluates `loglik` once per affected group for each choice. With fewer than two unknowns the assignment is fixed. As with any local sampler, hard exclusions can disconnect feasible assignments and strongly peaked scores can slow mixing.
- **Within-group swaps** — Set `within_group_swaps=True` to let two unknown rows in the same group exchange partners after the regular link sweep. An exchange preserves the set of partners assigned to the group. The default is `False`.
- [Parameter step](linkage/_sampler.c#L428) — An optional `update_params` callback redraws parameters in place and returns a boolean mask. Each remaining parameter gets a slice draw using the prior and all groups, including known links. Each slice starts with the current width and has up to 99 expansion steps split randomly between the ends. The accepted log posterior is reused for the next parameter in the same sweep.
- [Preprocessing](#prepare-model-data) — Prepare record attributes and pairwise comparisons for the `data` tuple.
- [Distributions](#distributions-for-linkage-models) — Score field comparisons and parameter priors inside compiled callbacks.

The beta density helper automatically reuses its last log normalizer per thread when the shape parameters match. The sampler maintains a free array for unrestricted unequal files. Candidate order can change, including between repeated updates of a row.

The engine expects callbacks to leave their inputs unchanged except for `score_row`'s output and `update_params`'s parameter vector. Return `-np.inf` from `log_prior` to exclude invalid parameter values before scoring. Leave at least one feasible candidate for every link update. Keep model arrays consistent with the declared row counts because compiled code can omit bounds checks.

## Distributions for linkage models

Import these functions from [`linkage.distributions`](linkage/distributions.py). Each returns one natural log score, including the normalizing constant. Pass one-dimensional NumPy arrays for probability vectors, counts and Dirichlet concentrations.

| Model input | Function | Interpretation |
|---|---|---|
| Exact agreement | `bernoulli_logpmf(event, p)` | Boolean event with agreement probability `p` |
| Agreement level | `categorical_logpmf(k, probs)` | Zero-based index into the probabilities for levels such as different, similar and exact |
| Number of agreements | `binomial_logpmf(k, n, p)` | `k` successes in `n` independent trials sharing `p` |
| Counts by level | `multinomial_logpmf(counts, probs)` | Histogram of independent comparisons with a common probability vector and fixed total `sum(counts)` |
| Number of discrepancies | `poisson_logpmf(k, rate)` | Count with expected value `rate` |
| Continuous similarity | `beta_logpdf(x, alpha, beta)` | Beta density, including its limiting value at 0 and 1 |
| Similarity with exact endpoints | `zero_one_inflated_beta_logpdf(x, alpha, beta, p_zero, p_one)` | Probability masses at 0 and 1, with the remaining weight on a beta density |
| Measurement difference or log ratio | `normal_logpdf(x, mean, sd)` | Normal error with standard deviation `sd` |
| Prior on level probabilities | `dirichlet_logpdf(x, alpha)` | Positive probabilities summing to one, with one concentration per level |
| Prior on precision | `gamma_logpdf(x, shape, rate)` | Mean `shape / rate` |
| Prior on variance | `inverse_gamma_logpdf(x, shape, scale)` | The reciprocal has a gamma distribution with rate `scale` |

For example, `categorical_logpmf(2, probs)` scores an exact match when the levels are ordered as different, similar and exact. A zero probability gives `-inf`, which excludes that candidate. When learning a vector of `K` probabilities with the default slice sampler, store `K - 1` in `theta` and compute the last as one minus their sum. Reject proposals outside the simplex in `log_prior`.

For raw similarity scores with many exact zeros or ones, the endpoint mixture lets you model their frequencies directly. An ordinary beta density can be infinite at these endpoints, and the sampler rejects infinite positive scores. The [ONS example](examples/gov_orgs_ons_model.py) keeps its original clipped beta model.
