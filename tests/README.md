# Record linkage tests

Run these commands from the repository root after [installing the package](../README.md).

```sh
# Unit tests for individual components
.venv/bin/python -m unittest discover -s tests/unit -v

# Integration tests that run all thirteen Python examples
.venv/bin/python -m unittest discover -s tests/integration -v

# Reference comparisons using saved R inputs and optional Python libraries
.venv/bin/python -m unittest discover -s tests/reference -v

# All three suites
.venv/bin/python -m unittest discover -v
```

## Unit tests

- [Engine](unit/test_engine.py) checks exact matching probabilities, both swap methods, slice tuning and summaries. A Gaussian example checks the odds of each link and the conditional distribution of its parameter in the same sweep. This catches a one-sweep delay even if both marginal distributions are correct.
- [C sampler bindings](unit/test_bindings.py) compare four seeded sweeps with saved Python draws and check concurrent calls, queued chains, phase timers, scalar and unaligned inputs, changing update masks and errors inside compiled callbacks.
- [Candidate threading](unit/test_parallel_candidates.py) checks uneven batches, equal thread allocation, scalar and batched draws, restrictions, callbacks that fail in a worker, and rejection of undersized OpenMP teams.
- [Group threading](unit/test_parallel_groups.py) checks exact seeded draws, prior screening, the group cutoff, known links, swaps, cycles, custom updates, callback failures and OpenMP limits.
- [Company data](unit/test_company_data.py) checks source provenance, CSV regeneration and the split between known and hidden links.
- [Profiling workloads](unit/test_workloads.py) check thread and chain counts, synthetic datasets, callback choices in all nine single-chain ONS examples and the rejection of invalid draws even during burn-in.
- [Restricted matching](unit/test_candidates.py) compares all 343 combinations of nonempty candidate lists for two three-row files with the six possible permutations. It also checks assignments that require a three-way rotation and errors during swaps and cycles.
- [Preprocessing](unit/test_preprocessing.py) checks shared label encodings, geographic distances, a compiled grouped model, text scores and trigram candidate selection.
- [Distributions](unit/test_distributions.py) checks reference values, normalization, invalid parameters, endpoint masses and impossible outcomes in a compiled model.
- [Model](unit/test_model.py) checks the likelihood against a hand calculation, compares both batch scorers with scalar scores and checks seeded draws. A fixed assignment isolates the conjugate updates so the tests can distinguish counts per name from counts per company.

## Example integration tests

[Thirteen tests](integration/test_examples.py) launch the [examples](../README.md#run-the-examples) as Python subprocesses and read their printed accuracy summaries. Every ONS run uses the same 240 A rows, 1,200 B rows, 200 fixed links and seed 1. The ONS tests run 400 iterations per chain and discard 200. The small synthetic example uses two serial chains of 500 iterations. The large example uses four concurrent chains of 50 iterations. Both discard the first fifth of each chain.

| Module | `score_row` | `update_params` | Restriction | Minimum correct | Minimum mean P(true) |
| --- | --- | --- | --- | ---: | ---: |
| `gov_orgs_ons` | No | No | No | 38/40 | 0.95 |
| `gov_orgs_ons_parallel` (4 chains) | No | No | No | 38/40 | 0.95 |
| `gov_orgs_ons_cached_all_parallel` (8 chains) | Cached | Yes | Yes | 38/40 | 0.95 |
| `gov_orgs_ons_score_row` | Yes | No | No | 38/40 | 0.95 |
| `gov_orgs_ons_update_params` | No | Yes | No | 38/40 | 0.95 |
| `gov_orgs_ons_sr_up` | Yes | Yes | No | 38/40 | 0.95 |
| `gov_orgs_ons_restriction` | No | No | Yes | 38/40 | 0.95 |
| `gov_orgs_ons_all` | Yes | Yes | Yes | 38/40 | 0.95 |
| `gov_orgs_ons_cached` | Cached | No | No | 38/40 | 0.95 |
| `gov_orgs_ons_cached_updates` | Cached | Yes | No | 38/40 | 0.95 |
| `gov_orgs_ons_cached_all` | Cached | Yes | Yes | 38/40 | 0.95 |
| `synthetic_simple` | No | No | No | 11/12 | 0.90 |
| `synthetic_large` | No | No | No | 248/256 | 0.95 |

## Preprocessing reference comparisons

[These tests](reference/test_preprocessing.py) compare category codes with pandas `factorize`, set membership with scikit-learn `MultiLabelBinarizer`, and distances with scikit-learn `haversine_distances` after converting degrees to radians and angles to kilometers. They also compare nonempty strings with RapidFuzz's normalized OSA and Jaro–Winkler scores. The unit tests cover the package's convention that any empty string scores zero.

Run `.venv/bin/python -m unittest tests.reference.test_preprocessing -v`. Each check skips if its reference library is unavailable. The package itself requires none of these libraries.

## R reference comparisons

These tests isolate the sampler by supplying the same input matrices to Python that the R model used. They use the default single-row sweep with `within_group_swaps=False`. The ONS examples load a separately generated CSV and enable within-group swaps.

[The link recovery tests](reference/test_check_algo_mult.py) use a [base R reader](reference/read_run.R) to extract observations from `raw.rds`. The reader requires `Rscript` on the path. The reader exports the similarity and exact-name matrices, employment totals, presence flags and group labels. It identifies the fixed links from the dataset dimensions. It returns the hidden B indices separately for evaluation. Base R is sufficient.

Both runs have 240 A rows, 1,200 B rows and 50 states. The fixed 200 links inform the model and are excluded from both metrics. Each new chain starts from random unknown links with seed 1. The test checks that all 200 known links stay fixed, that every assignment is one-to-one and in range, and that all 105 parameters move.

- **Mode accuracy** counts how often the most frequently sampled partner is the planted partner across the 40 unknown rows. The minimum is **38/40**, one fewer correct link than either R reference.
- **Mean P(true)** averages the fraction of retained draws that visit the planted partner for each unknown row. The minimum is **0.95**, allowing roughly one row's worth of posterior mass below the lower R reference. A confidently wrong mode contributes very little to this metric.

The C sampler runs 4,000 sweeps and discards the first 2,000. R saved the initial state in column 1 and kept columns 2,000 through 4,000 inclusive. The package starts from fixed parameters and uses slice sampling for the two name coefficients. The R model estimates the name coefficients with Stan at each iteration. The tests compare recovery on the same inputs across these differences. They do not establish posterior convergence.

### Reference results

These results used Python 3.14.10, NumPy 2.5.5 and Numba 0.68.1.

| Dataset | Package correct | R correct | Package mean P(true) | R mean P(true) |
| --- | ---: | ---: | ---: | ---: |
| [010, two true partners outside the top five by name](../research-prototype-files/checkAlgoMult_runs/run_010/summary.txt) | 39/40 | 39/40 | 0.9746 | 0.9833 |
| [011, all true partners ranked first by name](../research-prototype-files/checkAlgoMult_runs/run_011/summary.txt) | 39/40 | 39/40 | 0.9750 | 0.9750 |

On run 010, the true partners of A rows 5 and 32 ranked 20th and 10th by name similarity (R row numbering). Both reference runs passed the accuracy thresholds. The separate synthetic test recovered 12/12 links.

### Why name precision differs

The Python model uses a normal prior with mean 4.7 and standard deviation 0.5, truncated to positive precision values. The rstanarm 2.32.2 model (`stan/continuous.stan`, lines 118–139 and 281–286) uses a nonnegative standard normal draw for the auxiliary parameter before applying the scale and location. This gives `phi = 4.7 + 0.5 * abs(Z)` for standard normal Z. The saved run 010 precision draws after burn-in all lie above 4.7.

The mean precision was 3.550 in Python and 4.791 in R. As a diagnostic, holding the saved run 010 modal links fixed and numerically integrating the beta likelihood times the two priors gave means of 3.552 and 4.784 respectively. The calculation used a midpoint grid with spacing 0.005 over logit values from 1 to 3.3 and precision from the corresponding lower bound to 8. The linkage thresholds concern recovery of hidden partners, so parameter equality is outside their scope.
