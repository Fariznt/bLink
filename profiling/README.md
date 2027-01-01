Dev note: This README is AI-generated and unreviewed

# Timing and profiling the sampler

Use [benchmark.py](benchmark.py) for two separate measurements.

- **Benchmark** the complete sampler call to compare elapsed time across implementations.
- **Profile** a warm call with phase timers to find where the time goes. Keep these measurements out of speedup calculations.

Run commands from the repository root using the [project environment](../README.md#getting-started). R also requires `Rscript`, `rstanarm` and `jsonlite`.

## Select an implementation

The package always uses the C sampler with Numba callbacks. Run the [R prototype](#measure-checkalgomultr) separately with the label `r`. For custom result labels, `--backend` accepts `package` (the default) or `r`.

```sh
# Time the eleven standard workloads.
.venv/bin/python -m profiling.benchmark local

# Collect C phase times.
.venv/bin/python -m profiling.benchmark local --profile --workload ons-default --workload synthetic
```

Each workload runs in a fresh child process. The parent prepares inputs outside the timer. The [Stage 4 results](summary.md) preserve the earlier Python sampler timings with and without Numba. To reproduce those baselines, use revision `a377517`.

## Workload definitions

[workloads.py](workloads.py) fixes the settings. The nine single-chain ONS cases vary the optional callbacks and use of candidate lists. ONS default measures the cost for a caller who supplies only the likelihood and prior.

| Workload | Command-line name | `score_row` | `update_params` | Restriction | Chains × completed sweeps | Seed |
|---|---|---|---|---|---|---|
| ONS default | `ons-default` | No | No | No | 1 × 10 | 1 |
| ONS batch scoring | `ons-batch-scoring` | Yes | No | No | 1 × 10 | 1 |
| ONS custom updates | `ons-custom-updates` | No | Yes | No | 1 × 10 | 1 |
| ONS batch scoring + custom updates | `ons-batch-scoring-custom-updates` | Yes | Yes | No | 1 × 10 | 1 |
| ONS candidate restriction | `ons-candidate-restriction` | No | No | Yes | 1 × 10 | 1 |
| ONS batch scoring + custom updates + candidate restriction | `ons-batch-scoring-custom-updates-candidate-restriction` | Yes | Yes | Yes | 1 × 10 | 1 |
| ONS cached batch scoring | `ons-cached-batch-scoring` | Cached | No | No | 1 × 10 | 1 |
| ONS cached batch scoring + custom updates | `ons-cached-batch-scoring-custom-updates` | Cached | Yes | No | 1 × 10 | 1 |
| ONS cached batch scoring + custom updates + candidate restriction | `ons-cached-batch-scoring-custom-updates-candidate-restriction` | Cached | Yes | Yes | 1 × 10 | 1 |
| Synthetic | `synthetic` | No | No | No | 2 × 500 | 7 |
| Large synthetic | `synthetic-large` | No | No | No | 4 × 50 | 7 |

The original two-callback case maps to `gov_orgs_ons_sr_up` and remains the R comparison. The three cached workloads substitute `score_row_cached` for `score_row` in the [ONS model](../examples/gov_orgs_ons_model.py). Compare each one to the ordinary batch workload with the same updates and restriction. The JSON configuration records `cached_score_row` for these runs. Older files without this field use the original scorer when batch scoring is enabled.

To repeat just the cached benchmarks, run the command below. Add `--profile` for the phase timings.

```sh
.venv/bin/python -m profiling.benchmark local \
    --workload ons-cached-batch-scoring \
    --workload ons-cached-batch-scoring-custom-updates \
    --workload ons-cached-batch-scoring-custom-updates-candidate-restriction
```

All three restricted workloads use the same timing boundary. Their timers start before calling `trigram_candidates` on the names and include index construction, ranking, grouping and the full call to `link`. They keep the ten best matches including ties for each unknown row, pool candidates among copies, and reserve the known links. All cases still use the same precomputed model arrays.

Every ONS workload uses [the same three name parameters](workloads.py) from the [R initialization](../research-prototype-files/checkAlgoMult.r#L289) on 200 known links with seed 1. The package takes the logit intercept, precision and exact-match probability. The other 102 parameters already match. `--seed` changes the chain's random stream while keeping these values fixed. Initial link assignments can differ across implementations.

The benchmark calls `link()` with its default moves. It omits `within_group_swaps` on every workload so the ONS runs use the same ordinary link sweep as the R prototype. Restricted runs also attempt a cycle to explore assignments with occupied partners. All three datasets have more B rows than A rows, so the equal-size swap rule never triggers. The standalone ONS examples enable optional swaps and can produce different matches.

Use the same `--iterations`, `--seed` and `--repeats` across implementations for a given workload. A command-line override applies to every selected workload.

## Compare chain parallelism

The [default](../examples/gov_orgs_ons_parallel.py) and [cached](../examples/gov_orgs_ons_cached_all_parallel.py) parallel ONS examples each have a four-chain and an eight-chain workload. Select them explicitly to keep the standard suite unchanged. Each uses ten sweeps per chain and seed 1.

| Model | 4 chains | 8 chains |
|---|---|---|
| ONS default | `ons-default-4-chains` | `ons-default-8-chains` |
| ONS cached scoring + custom updates + restriction | `ons-cached-all-4-chains` | `ons-cached-all-8-chains` |

```sh
.venv/bin/python -m profiling.benchmark local --threads 8 \
    --workload ons-default-4-chains --workload ons-default-8-chains \
    --workload ons-cached-all-4-chains --workload ons-cached-all-8-chains
```

The JSON keeps the original model name in `config.case` and the chain count in `config.chains` so these runs match earlier measurements made with `--chains`.

For standard workloads, use `--chains` to set the number of independent chains and `--threads` to limit concurrent sampling. The driver defaults to one thread even for the [large synthetic example](../examples/synthetic_large.py), which uses four when run directly. Compare wall times at the same chain count. The R reference supports one chain and one thread.

Repeat this command with `--threads 1` for serial execution and add `--profile` for diagnostic runs. The Level 1 measurements use 1, 4 and 8 chains with the same sampling budget per chain.

```sh
.venv/bin/python -m profiling.benchmark local --chains 8 --threads 8 \
    --workload ons-default \
    --workload ons-cached-batch-scoring-custom-updates-candidate-restriction \
    --workload synthetic --workload synthetic-large
```

## Candidate scoring

Use [compare_cpu.py](compare_cpu.py) for successive CPU levels on Linux. Build the previous revision in a separate checkout and the current revision here with the same Python environment. Use `lscpu -e=CPU,CORE,SOCKET` to select one logical CPU on each of eight physical cores. On the benchmark machine those CPUs are 0–7.

```sh
taskset -c 0-7 .venv/bin/python -m profiling.compare_cpu /path/to/level1 S9-1-chains S9-2-candidates
taskset -c 0-7 .venv/bin/python -m profiling.compare_cpu /path/to/level2 S9-2-candidates S9-3-groups
```

The driver checks CPU affinity and runs the four workloads above at 1, 4 and 8 chains with eight threads. One chain also tests batch scoring, cached scoring, custom updates and candidate restriction individually. The short combined ONS and small synthetic cases use 60 pairs each. All other cases use 12.

For each workload, the driver warms a separate process per build, then times one call at a time. The first pair runs the previous build followed by the current build. The next pair reverses that order. A 10 ms pause before each call is outside the timer. Matching timestamps and run indices identify the pairs across JSON files. The driver checks all link and parameter hashes and tuning counts.

The [summary](summary.md) shows the latest median per level and divides each preceding column by the next. The serial baseline predates CPU affinity, and the first two ratios span sessions. For same-session comparisons, match timestamps across the two result directories. Each pair uses the later checkout’s timing driver with each build’s own sampler and phase timers.

A separate warm profile per build reports how many rows each chain split (`parallel_rows`) and its largest scoring team (`peak_candidate_workers`) starting at Level 2. The JSON also records the compiler's OpenMP version (`openmp`), `threads_per_chain` and `min_candidates_per_worker`. With eight chains, each chain gets one thread. Restricted ONS and small synthetic lists also stay serial at every chain count.

### Choosing the cutoff

The [sampler](../bblink/_sampler.c#L157) uses `max(1, min(threads_per_chain, eligible_count // 32))` workers for both scalar and batch scoring. The first split needs 64 candidates. An unrestricted ONS row has 961, enough for eight workers.

The [row timings](results/S9-2-candidates/20261230T202650.284912Z/candidate-cutoff.json) illustrate the tradeoff. With two workers, cached ONS took 2.96 μs versus 2.87 μs serial at 32 candidates, then 3.97 μs versus 4.79 μs at 64. Scalar and ordinary batch ONS already benefited at 32. The cheap synthetic likelihood took longer in the isolated 769-candidate row with eight workers (11.44 μs versus 8.83 μs serial).

Run `taskset -c 0-7 .venv/bin/python -m profiling.candidate_cutoff` with the same CPU selection to isolate one row with fixed parameters. This [diagnostic](candidate_cutoff.py) lowers the minimum to one in its own process so it can measure splits below the cutoff. It checks identical draws at 1, 2, 4 and 8 threads and saves five timings per setting after warmup.

## Group scoring

For each slice proposal that passes the prior check, the [sampler](../bblink/_sampler.c#L327) scores all groups at the same parameter values. The [binding](../bblink/_bindings.py#L161) reserves `max(1, min(threads_per_chain, group_count // 12))` workers per chain. Profiles report how many posterior evaluations split across threads (`parallel_densities`) and the team size (`group_workers`, one when no split ran). The JSON records the minimum as `min_groups_per_worker`.

Run `taskset -c 0-7 .venv/bin/python -m profiling.group_cutoff` to measure parameter sweeps with all links fixed. The [diagnostic](group_cutoff.py) forces 1, 2, 4 and 8 workers, checks identical parameter draws and saves five warm timings per setting.

In the [measurements](results/S9-3-groups/20261231T051053.879051Z/group-cutoff.json), 12 groups per worker let ONS use all eight threads at 96 groups (18.20 → 3.11 ms per sweep) while keeping the 12-row synthetic example serial. Group count is a proxy for cost. At 256 groups the cheap synthetic model still took longer with eight threads (6.85 → 10.24 μs). The full benchmark also includes link sampling.

## Measure checkAlgoMult.r

R runs independently on **ONS batch scoring + custom updates**. It scores candidate vectors directly and implements its own parameter updates.

```sh
.venv/bin/python -m profiling.benchmark r
.venv/bin/python -m profiling.benchmark r --profile
```

The [R adapter](check_algo_mult.R) reads the [ONS CSV](../examples/data/gov_orgs_ons.csv) and the exact similarity matrix prepared by the [ONS model](../examples/gov_orgs_ons_model.py). It takes the preprocessing and sampler expressions directly from [checkAlgoMult.r](../research-prototype-files/checkAlgoMult.r). Neither random dataset generation nor the prototype's output routines run.

| Boundary | Package | R prototype |
|---|---|---|
| Outside the timer | Read CSV, prepare numeric arrays, import callbacks | Read CSV and similarity matrix, [prepare flags and group data](../research-prototype-files/checkAlgoMult.r#L183), load libraries and parse source |
| Start | Enter [`link()`](../bblink/engine.py#L284) | Seed the RNG and start [initialization](../research-prototype-files/checkAlgoMult.r#L245), including sample allocation |
| Stop | Return all sampled assignments and parameters | Finish the [last outer sweep](../research-prototype-files/checkAlgoMult.r#L508) with the samples in memory |
| After timing | Check links and calculate recovery | Same checks on completed sweeps, skipping the initial column |

R stores the starting assignment in column one. For N completed sweeps the adapter sets `numMCMC = N + 1`. The package stores one column of draws per completed sweep. Both process 40 unknown rows with 961 candidate partners each per sweep.

R still fits the known links once per call to preserve its random draw sequence. The adapter verifies the seed-1 fit against the shared inputs. For other chain seeds it restores the saved values before sampling. The adapter subtracts this fit from both initialization and total time. Each subsequent Stan refit stays in parameter sampling. The corresponding package workload uses two slice draws alongside 103 direct updates.

## Read the results

Each invocation creates `profiling/results/<name>/<UTC timestamp>/`. Each completed workload writes one JSON file, such as `benchmark-ons-default.json` or `profile-ons-batch-scoring-custom-updates.json`. The [summary](summary.md) holds findings and links to selected records. Compare records as needed with a shell command or a short analysis using the JSON files.

- `metadata` records the source revision and worktree status, source file hashes, invocation, CPU and affinity, platform, library versions, thread limits and compiler environment variables. The R worker adds R and Stan versions. The driver requests one thread from common math libraries and Numba.
- `config` records the dataset and prepared array hashes, workload, seed, chain count, sampler thread budget, chain length, burn-in, callback settings and mode.
- For the CPU comparisons, `chain_workers` is the concurrency limit after capping threads at the chain count. `peak_rss_bytes` includes compilation and grading in the worker process on Linux and macOS. Each warm run hashes the complete link and parameter arrays after timing for exact comparisons across thread counts.
- `first_call_s` measures the first sampler call in a fresh worker, including any JIT compilation. Benchmark mode uses the full sampling budget. Profile mode warms up with one sweep per chain. Imports and process startup are excluded.
- R reports the excluded fit in `first_call_known_link_fit_s`, each run's `known_link_fit_s`, and `median_known_link_fit_s` across warm calls. Add a run's fit time to its `total_s` to recover the full elapsed time.
- `runs` contains each warm measurement in seconds and the recovery statistics. The benchmark defaults to five fresh calls with the same seed. This measures timing noise for a fixed workload. Repeat with other seeds separately to assess sampling variability.
- `ms_per_chain_iteration` divides wall time by all sweeps across all chains, including burn-in. With concurrent chains this measures inverse throughput. With multiple runs it uses the median total time. Only repeated runs report `median_s` and `mad_s`, the median and median absolute deviation of the warm totals.

For a speedup, divide the baseline median by the new median for the same case, budget, data and machine. Compare each revision with its immediate predecessor on the same workload. Record one change at a time and keep other jobs off the machine. For parallel scaling, keep the total draws fixed and distinguish multiple simultaneous chains from a faster single chain.

## Diagnose a warm call

The [profiling worker](profile_engine.py) records [C phase timings](../bblink/_sampler.c#L458) during one warm call. For serial runs the first five rows below sum to `total_s` within timer precision, treating absent blocking time as zero. The adaptive sampler also reports `tuning_sweeps`, already included in the sampling budget.

| Field | Package | R |
|---|---|---|
| `blocking_s` | Build candidate lists from the names once per restricted call using pure Python | — |
| `initialization_s` | Entry through first chain setup | Setup excluding the known-link fit |
| `link_sampling_s` | [Link sweep](../bblink/_sampler.c#L195), including any [swaps](../bblink/_sampler.c#L257) | [Previous assignment through final row draw](../research-prototype-files/checkAlgoMult.r#L349) |
| `parameter_sampling_s` | [Parameter updates](../bblink/_sampler.c#L429) | [Matched observations through final state draw](../research-prototype-files/checkAlgoMult.r#L444) |
| `other_s` | Remaining bookkeeping, sample storage and later chain setup | Remaining loop and timing overhead |
| `name_model_s` | Update the name similarity intercept and precision, including the likelihood evaluations for these two parameters | [Stan refit and extraction](../research-prototype-files/checkAlgoMult.r#L452) |

In parallel profiles, `chains` lists each chain’s C sampler start and end times relative to entry into `link()`, plus its own phase times. These intervals can overlap. Use `total_s` for wall time, including any blocking before `link()`. The profile omits aggregate phase totals and `other_s` when chains can overlap.

`name_model_s` is already included in `parameter_sampling_s`. It excludes initialization and is absent on both synthetic cases. The Python worker and C sampler use monotonic clocks. R uses elapsed process wall time with coarser resolution.

The R adapter also reports candidate scores and Stan fits from its fixed loop sizes. The C sampler records phase timings and candidate worker counts only during profiling.

Use `cProfile` or Linux `perf` for deeper investigations. Instrument the worker when isolating sampler costs. A whole-command profile also includes data preparation, compilation and subprocess startup.

## Check correctness separately

Every timed warm call checks assignment range, uniqueness and known links. Both workers score the held-out rows after discarding the first half of ONS sweeps or the first fifth of synthetic sweeps. Short timings are insufficient to evaluate recovery or convergence.

Use the [integration and reference tests](../tests/README.md) for the established accuracy thresholds. When a change affects the sampling algorithm, also compare recovery across seeds and effective samples per second for representative parameters and uncertain links before claiming a statistical efficiency improvement.
