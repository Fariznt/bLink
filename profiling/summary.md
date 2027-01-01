# Sampler performance

## Full ONS runs

The [full-run measurements](results/full-ons/20261231T223753Z.json) cover 4,000 iterations per chain, including 2,000 for burn-in. Each row measures elapsed time for **all** chains together. The sampler holds 200 links fixed and predicts 40 hidden links. Recovery counts the most frequent partner for each hidden row after burn-in, pooling chains when there are four.

| Sampler | Chains | Threads | Warm time | Hidden links recovered | Mean P(true) |
| --- | ---: | ---: | ---: | ---: | ---: |
| R prototype | 1 | 1 | 2,861.86 s | 38/40 | 0.9404 |
| First C sampler | 1 | 1 | 108.09 s | 39/40 | 0.9806 |
| Cached scoring + updates | 1 | 1 | 14.64 s | 39/40 | 0.9805 |
| Cached scoring + updates | 1 | 8 | 3.17 s | 39/40 | 0.9805 |
| Cached scoring + updates | 4 | 1 | 58.25 s | 39/40 | 0.9804 |
| Cached scoring + updates | 4 | 8 | 8.26 s | 39/40 | 0.9804 |
| Cached scoring + updates + candidate lists | 1 | 1 | 3.77 s | 40/40 | 1.0000 |
| Cached scoring + updates + candidate lists | 1 | 8 | 1.07 s | 40/40 | 1.0000 |
| Cached scoring + updates + candidate lists | 4 | 1 | 14.79 s | 40/40 | 1.0000 |
| Cached scoring + updates + candidate lists | 4 | 8 | 2.24 s | 40/40 | 1.0000 |

**Comparisons.** With all candidates eligible, one chain went from 2,861.86 s in R to 108.09 s in the first C sampler, 14.64 s after algorithmic optimizations and 3.17 s with eight threads (903× overall). The first eight-thread call took 7.83 s including JIT compilation. For four chains, parallel execution gave a 7.05× speedup without candidate lists and 6.61× with them. For each fixed chain count and candidate setting, the link and parameter draws were byte-identical across thread counts.

**Candidate lists.** The unrestricted model scores 961 choices for each of 40 unknown links per iteration, or 153,760,000 candidate evaluations per chain. Building the trigram lists is included in the restricted times. With `top_k=10`, ties and sharing within groups left 10 to 30 candidates per unknown row and retained all 40 true partners. That is too little work to split candidate scoring across threads, so the restricted runs parallelize across chains and likelihood groups only. The lists change the set of possible assignments, so the comparison with R uses the unrestricted runs.

**Timing.** AMD Ryzen 9 8945HS, Linux, one logical CPU per physical core. The R time is a single run after 10 warm-up iterations. Package times are medians of three calls after a full-length warm-up. All use seed 1 and the same prepared input arrays. Data preparation, the initial Stan fit on known links and evaluation are outside the timer. The R prototype refits the name regression at every iteration. Both package builds update the two name coefficients by slice sampling and use model-specific draws for the other 103 parameters. The quickstart uses the generic slice sampler for all 105 parameters and enables within-group swaps, which are off here.

**Interpretation.** These are fixed-iteration timings. The update procedures differ, and recovery on this example does not establish equal mixing or effective sample size. Stan reported low bulk and tail effective sample sizes during warm-up. R also reported at least 50 warnings after the timed run without listing them individually.

### Reproduce the full runs

Run the [benchmark driver](benchmark.py) from the repository root after building each revision. On this machine `taskset -c 0-7` selects eight distinct physical cores. Adjust the affinity for other CPUs. The [R worker](check_algo_mult.R) requires R, rstanarm and jsonlite. For this measurement a temporary copy used `first_n <- 10L` for the warm-up. The standard driver warms up for all 4,000 iterations, then starts the same timed run.

```bash
# R reference at 8ead306
taskset -c 0-7 python -m profiling.benchmark r --iterations 4000 --repeats 1

# First C sampler at fe644cf
taskset -c 0-7 python -m profiling.benchmark first-c --iterations 4000 --repeats 3 \
    --workload ons-batch-scoring-custom-updates

# Optimized sampler at 8ead306
for chains in 1 4; do
    for threads in 1 8; do
        taskset -c 0-7 python -m profiling.benchmark "chains-$chains-threads-$threads" \
            --iterations 4000 --repeats 3 --chains "$chains" --threads "$threads" \
            --workload ons-cached-batch-scoring-custom-updates \
            --workload ons-cached-batch-scoring-custom-updates-candidate-restriction
    done
done
```

## Workload key

ONS matches 240 A rows to 1,200 B rows using names and simulated employment. Of the 240 links, 200 are fixed and 40 are unknown. The benchmarks disable within-group swaps. The linked ONS examples enable them.

| Workload | Example | What the sampler does |
|---|---|---|
| ONS default | [`gov_orgs_ons.py`](../examples/gov_orgs_ons.py) | Call `loglik` for each candidate and slice-sample all 105 parameters. |
| ONS batch scoring | [`gov_orgs_ons_score_row.py`](../examples/gov_orgs_ons_score_row.py) | Call `score_row` to score a batch of available partners. |
| ONS custom updates | [`gov_orgs_ons_update_params.py`](../examples/gov_orgs_ons_update_params.py) | Use `update_params` to draw 103 parameters directly and slice-sample the two name coefficients. |
| ONS batch scoring + custom updates | [`gov_orgs_ons_sr_up.py`](../examples/gov_orgs_ons_sr_up.py) | Use both callbacks and consider every available partner. |
| ONS candidate restriction | [`gov_orgs_ons_restriction.py`](../examples/gov_orgs_ons_restriction.py) | Run ONS default with the ten closest names per row by trigram similarity, including ties and candidates shared by copies. |
| ONS batch scoring + custom updates + candidate restriction | [`gov_orgs_ons_all.py`](../examples/gov_orgs_ons_all.py) | Use both callbacks with the same name-based candidate lists. |
| ONS cached batch scoring | [`gov_orgs_ons_cached.py`](../examples/gov_orgs_ons_cached.py) | Reuse state scores across candidates and slice all parameters. |
| ONS cached batch scoring + custom updates | [`gov_orgs_ons_cached_updates.py`](../examples/gov_orgs_ons_cached_updates.py) | Reuse state scores and draw 103 parameters directly. |
| ONS cached batch scoring + custom updates + candidate restriction | [`gov_orgs_ons_cached_all.py`](../examples/gov_orgs_ons_cached_all.py) | Use cached scoring and custom updates with the same trigram lists. |
| ONS default, 4 or 8 chains | [`gov_orgs_ons_parallel.py`](../examples/gov_orgs_ons_parallel.py) | Run independent chains of ONS default and pool the draws. |
| ONS cached + updates + restriction, 4 or 8 chains | [`gov_orgs_ons_cached_all_parallel.py`](../examples/gov_orgs_ons_cached_all_parallel.py) | Run the same chain counts with all three options enabled. |
| Synthetic | [`synthetic_simple.py`](../examples/synthetic_simple.py) | Match 12 noisy measurements to 32 possible partners and estimate one shared offset. |
| Large synthetic | [`synthetic_large.py`](../examples/synthetic_large.py) | Fit the same offset model to 256 measurements and 1,024 possible partners. |

## Profile key

The engine profiles are cumulative, so each includes all changes from the previous profile.

| Profile | Change | Commit |
|---|---|---|
| [R](results/r/20261228T175646.398989Z/) | Separate reference using `checkAlgoMult.r` and Stan for the name model. | `4008f49` |
| [Python](results/python/20261228T175858.244123Z/) | Run the sampler and model functions in Python. | `a377517` |
| [Numba](results/numba/20261228T175836.339978Z/) | Compile the model functions with Numba. Keep the sampler in Python. | `a377517` |
| [C](results/C/20261229T045233.762958Z/) | Move the sampling loops to C and call the compiled model functions directly. | `fe644cf` |
| [Beta cache](results/S7-1-cache/20261229T133032.865141Z/) | Reuse the constant part of `beta_logpdf` when both shape parameters match. | `fe644cf + changes` |
| [Free B array](results/S7-2-pool/20261229T133122.643198Z/) | Maintain an array of free B rows between updates instead of scanning all B rows each time. | `fe644cf + changes` |
| [Candidate lists](results/S7-3-candidates/20261229T133222.078009Z/) | Check each A row’s allowed B partners with Python sets and sample only from its list when supplied. | `fe644cf + changes` |
| [Posterior reuse](results/S7-4-reuse/20261229T133327.933217Z/) | Reuse the accepted log posterior when updating the next parameter in the same sweep. | `fe644cf + changes` |
| [Adaptive widths](results/S7-5-adaptive/20261229T185918.600000Z/) | Adjust each parameter’s initial slice width using its expansion and shrinkage counts during burn-in. | `1b1eafb` |
| [Parallel chains](results/S9-1-chains/) | Run independent chains concurrently, one thread per chain. | `aeae246` |
| [Parallel candidates](results/S9-2-candidates/) | Split eligible partners across threads with at least 32 candidates per worker. | `fb773a2` |
| [Parallel groups](results/S9-3-groups/) | Score groups together for each slice proposal, with at least 12 groups per worker. | `fb773a2 + changes` |

## Warm benchmarks · median ms per sweep · 5 runs · speedup over the previous profile

| Workload | [Python](results/python/20261228T180546.463546Z/) | [Numba](results/numba/20261228T175759.269765Z/) | [C](results/C/20261229T045200.927450Z/) | [Beta cache](results/S7-1-cache/20261229T133003.294880Z/) | [Free B array](results/S7-2-pool/20261229T133053.210534Z/) | [Candidate lists](results/S7-3-candidates/20261229T133142.823947Z/) | [Posterior reuse](results/S7-4-reuse/20261229T133250.081728Z/) | [Adaptive widths](results/S7-5-adaptive/20261229T185841.038810Z/) | [R](results/r/20261228T175703.597404Z/) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ONS default | 7,132.66 | 163.37 (43.66×) | 94.68 (1.73×) | 71.60 (1.32×) | 71.89 (1.00×) | 70.98 (1.01×) | 63.63 (1.12×) | 58.86 (1.08×) | — |
| ONS batch scoring | 6,652.10 | 118.43 (56.17×) | 79.66 (1.49×) | 63.77 (1.25×) | 63.80 (1.00×) | 63.34 (1.01×) | 55.84 (1.13×) | 50.16 (1.11×) | — |
| ONS custom updates | 3,013.46 | 72.34 (41.66×) | 40.44 (1.79×) | 30.70 (1.32×) | 30.94 (0.99×) | 30.98 (1.00×) | 30.92 (1.00×) | 30.68 (1.01×) | — |
| ONS batch scoring + custom updates | 2,497.52 | 28.07 (88.98×) | 26.61 (1.05×) | 22.98 (1.16×) | 23.30 (0.99×) | 22.91 (1.02×) | 22.85 (1.00×) | 22.98 (0.99×) | 752.80 |
| ONS candidate restriction | — | — | — | — | — | 42.81 | 35.25 (1.21×) | 31.25 (1.13×) | — |
| ONS batch scoring + custom updates + candidate restriction | — | — | — | — | — | 2.74 | 2.71 (1.01×) | 2.64 (1.03×) | — |
| ONS cached batch scoring | — | — | — | — | — | — | — | [33.99](results/S7-5-adaptive/20261230T011758.993116Z/benchmark-ons-cached-batch-scoring.json) | — |
| ONS cached batch scoring + custom updates | — | — | — | — | — | — | — | [3.77](results/S7-5-adaptive/20261230T011758.993116Z/benchmark-ons-cached-batch-scoring-custom-updates.json) | — |
| ONS cached batch scoring + custom updates + candidate restriction | — | — | — | — | — | — | — | [2.38](results/S7-5-adaptive/20261230T011758.993116Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) | — |
| Synthetic | 0.34763 | 0.25176 (1.38×) | 0.00457 (55.10×) | 0.00474 (0.96×) | 0.00435 (1.09×) | 0.00426 (1.02×) | 0.00457 (0.93×) | 0.00430 (1.06×) | — |

## CPU parallelism · median ms per call · ratio to previous column

Starting with Parallel chains, we use eight threads on one logical CPU per physical core. [Timings span sessions](README.md#candidate-scoring). **Bold** marks runs that used the named parallelism.

| Workload | Chains × sweeps | Adaptive widths (serial) | Parallel chains | Parallel candidates | Parallel groups |
|---|---:|---:|---:|---:|---:|
| ONS default | 1 × 10 | [582.46](results/S7-5-adaptive/20261230T023512.993865Z/benchmark-ons-default.json) | [471.67](results/S9-1-chains/20261230T202240.237888Z/benchmark-ons-default.json) (1.23×) | [276.53](results/S9-2-candidates/20261231T051054.109186Z/benchmark-ons-default.json) (**1.71×**) | [78.20](results/S9-3-groups/20261231T051054.109186Z/benchmark-ons-default.json) (**3.54×**) |
| ONS default | 4 × 10 | [2,368.24](results/S7-5-adaptive/20261230T023541.991251Z/benchmark-ons-default.json) | [503.07](results/S9-1-chains/20261230T202446.842844Z/benchmark-ons-default.json) (**4.71×**) | [394.53](results/S9-2-candidates/20261231T051241.115810Z/benchmark-ons-default.json) (**1.28×**) | [277.42](results/S9-3-groups/20261231T051241.115810Z/benchmark-ons-default.json) (**1.42×**) |
| ONS default | 8 × 10 | [4,757.43](results/S7-5-adaptive/20261230T023626.595340Z/benchmark-ons-default.json) | [566.25](results/S9-1-chains/20261230T202541.382887Z/benchmark-ons-default.json) (**8.40×**) | [565.63](results/S9-2-candidates/20261231T051332.878961Z/benchmark-ons-default.json) (1.00×) | [562.73](results/S9-3-groups/20261231T051332.878961Z/benchmark-ons-default.json) (1.01×) |
| ONS batch scoring | 1 × 10 | [501.62](results/S7-5-adaptive/20261229T185841.038810Z/benchmark-ons-batch-scoring.json) | [413.07](results/S9-1-chains/20261230T202240.237888Z/benchmark-ons-batch-scoring.json) (1.21×) | [272.68](results/S9-2-candidates/20261231T051054.109186Z/benchmark-ons-batch-scoring.json) (**1.51×**) | [69.04](results/S9-3-groups/20261231T051054.109186Z/benchmark-ons-batch-scoring.json) (**3.95×**) |
| ONS cached batch scoring | 1 × 10 | [339.87](results/S7-5-adaptive/20261230T011758.993116Z/benchmark-ons-cached-batch-scoring.json) | [260.90](results/S9-1-chains/20261230T202240.237888Z/benchmark-ons-cached-batch-scoring.json) (1.30×) | [244.37](results/S9-2-candidates/20261231T051054.109186Z/benchmark-ons-cached-batch-scoring.json) (**1.07×**) | [46.50](results/S9-3-groups/20261231T051054.109186Z/benchmark-ons-cached-batch-scoring.json) (**5.26×**) |
| ONS custom updates | 1 × 10 | [306.78](results/S7-5-adaptive/20261229T185841.038810Z/benchmark-ons-custom-updates.json) | [252.12](results/S9-1-chains/20261230T202240.237888Z/benchmark-ons-custom-updates.json) (1.22×) | [44.93](results/S9-2-candidates/20261231T051054.109186Z/benchmark-ons-custom-updates.json) (**5.61×**) | [40.16](results/S9-3-groups/20261231T051054.109186Z/benchmark-ons-custom-updates.json) (**1.12×**) |
| ONS candidate restriction | 1 × 10 | [312.47](results/S7-5-adaptive/20261229T185841.038810Z/benchmark-ons-candidate-restriction.json) | [258.21](results/S9-1-chains/20261230T202240.237888Z/benchmark-ons-candidate-restriction.json) (1.21×) | [257.43](results/S9-2-candidates/20261231T051054.109186Z/benchmark-ons-candidate-restriction.json) (1.00×) | [56.98](results/S9-3-groups/20261231T051054.109186Z/benchmark-ons-candidate-restriction.json) (**4.52×**) |
| ONS cached + updates + restriction | 1 × 10 | [23.60](results/S7-5-adaptive/20261230T023512.993865Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) | [19.52](results/S9-1-chains/20261230T202240.237888Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) (1.21×) | [19.60](results/S9-2-candidates/20261231T051054.109186Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) (1.00×) | [13.83](results/S9-3-groups/20261231T051054.109186Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) (**1.42×**) |
| ONS cached + updates + restriction | 4 × 10 | [53.43](results/S7-5-adaptive/20261230T023541.991251Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) | [21.28](results/S9-1-chains/20261230T202446.842844Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) (**2.51×**) | [21.33](results/S9-2-candidates/20261231T051241.115810Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) (1.00×) | [18.35](results/S9-3-groups/20261231T051241.115810Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) (**1.16×**) |
| ONS cached + updates + restriction | 8 × 10 | [92.51](results/S7-5-adaptive/20261230T023626.595340Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) | [23.85](results/S9-1-chains/20261230T202541.382887Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) (**3.88×**) | [24.54](results/S9-2-candidates/20261231T051332.878961Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) (0.97×) | [24.12](results/S9-3-groups/20261231T051332.878961Z/benchmark-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) (1.02×) |
| Synthetic | 1 × 500 | [2.25](results/S7-5-adaptive/20261230T023512.993865Z/benchmark-synthetic.json) | [2.34](results/S9-1-chains/20261230T202240.237888Z/benchmark-synthetic.json) (0.96×) | [2.28](results/S9-2-candidates/20261231T051054.109186Z/benchmark-synthetic.json) (1.03×) | [2.31](results/S9-3-groups/20261231T051054.109186Z/benchmark-synthetic.json) (0.99×) |
| Synthetic | 4 × 500 | [8.52](results/S7-5-adaptive/20261230T023541.991251Z/benchmark-synthetic.json) | [3.28](results/S9-1-chains/20261230T202446.842844Z/benchmark-synthetic.json) (**2.60×**) | [3.20](results/S9-2-candidates/20261231T051241.115810Z/benchmark-synthetic.json) (1.02×) | [3.24](results/S9-3-groups/20261231T051241.115810Z/benchmark-synthetic.json) (0.99×) |
| Synthetic | 8 × 500 | [16.66](results/S7-5-adaptive/20261230T023626.595340Z/benchmark-synthetic.json) | [4.04](results/S9-1-chains/20261230T202541.382887Z/benchmark-synthetic.json) (**4.13×**) | [3.91](results/S9-2-candidates/20261231T051332.878961Z/benchmark-synthetic.json) (1.03×) | [3.86](results/S9-3-groups/20261231T051332.878961Z/benchmark-synthetic.json) (1.01×) |
| Large synthetic | 1 × 50 | [135.74](results/S7-5-adaptive/20261230T023512.993865Z/benchmark-synthetic-large.json) | [109.57](results/S9-1-chains/20261230T202240.237888Z/benchmark-synthetic-large.json) (1.24×) | [108.12](results/S9-2-candidates/20261231T051054.109186Z/benchmark-synthetic-large.json) (**1.01×**) | [101.84](results/S9-3-groups/20261231T051054.109186Z/benchmark-synthetic-large.json) (**1.06×**) |
| Large synthetic | 4 × 50 | [538.76](results/S7-5-adaptive/20261230T023541.991251Z/benchmark-synthetic-large.json) | [115.85](results/S9-1-chains/20261230T202446.842844Z/benchmark-synthetic-large.json) (**4.65×**) | [130.84](results/S9-2-candidates/20261231T051241.115810Z/benchmark-synthetic-large.json) (**0.89×**\*) | [124.11](results/S9-3-groups/20261231T051241.115810Z/benchmark-synthetic-large.json) (**1.05×**) |
| Large synthetic | 8 × 50 | [1,076.72](results/S7-5-adaptive/20261230T023626.595340Z/benchmark-synthetic-large.json) | [125.60](results/S9-1-chains/20261230T202541.382887Z/benchmark-synthetic-large.json) (**8.57×**) | [115.11](results/S9-2-candidates/20261231T054451.741600Z/benchmark-synthetic-large.json) (1.09×) | [117.64](results/S9-3-groups/20261231T054451.741600Z/benchmark-synthetic-large.json) (0.98×) |

\* The synthetic likelihood is so cheap that coordinating threads likely slightly outweighed the time saved scoring candidates. The [same-session comparison](results/S9-2-candidates/20261230T202446.842844Z/benchmark-synthetic-large.json) measured 0.95×.

## ONS profiles · seconds per call · 1 chain × 10 sweeps

The original R sampler corresponds to the engine’s **ONS batch scoring + custom updates** workload. R refits the name model with Stan, while the engine slice-samples the two name coefficients.

| Workload | Profile | Total | Build candidate lists | Initialization | Links | Parameters | Name coefficients (included in parameters) | Other |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ONS batch scoring + custom updates | [Original R](results/r/20261228T175646.398989Z/profile-ons-batch-scoring-custom-updates.json) | 7.6190 | — | 0.0000 | 2.3180 | 5.3010 | 4.9020 | 0.0000 |
| ONS default | Python | 71.1561 | — | 0.0005 | 28.6946 | 42.4609 | 1.0201 | 0.0002 |
| ONS default | Numba | 1.6613 | — | 0.0005 | 0.7128 | 0.9478 | 0.0228 | 0.0002 |
| ONS default | C | 0.9161 | — | 0.0006 | 0.3851 | 0.5303 | 0.0129 | 0.0001 |
| ONS default | Beta cache | 0.7136 | — | 0.0007 | 0.2928 | 0.4201 | 0.0102 | 0.0001 |
| ONS default | Free B array | 0.7175 | — | 0.0007 | 0.2946 | 0.4222 | 0.0108 | 0.0001 |
| ONS default | Candidate lists | 0.7116 | — | 0.0007 | 0.2926 | 0.4182 | 0.0102 | 0.0001 |
| ONS default | Posterior reuse | 0.6357 | — | 0.0006 | 0.2924 | 0.3426 | 0.0095 | 0.0001 |
| ONS default | Adaptive widths | 0.5814 | — | 0.0007 | 0.2920 | 0.2886 | 0.0088 | 0.0001 |
| ONS default | [Parallel chains](results/S9-1-chains/20261230T202240.237888Z/profile-ons-default.json) | 0.4731 | — | 0.0010 | 0.2380 | 0.2340 | 0.0069 | 0.0001 |
| ONS default | [Parallel candidates](results/S9-2-candidates/20261231T051054.109186Z/profile-ons-default.json) | 0.2734 | — | 0.0006 | 0.0384 | 0.2343 | 0.0069 | 0.0001 |
| ONS default | [Parallel groups](results/S9-3-groups/20261231T051054.109186Z/profile-ons-default.json) | 0.0769 | — | 0.0007 | 0.0361 | 0.0400 | 0.0012 | 0.0001 |
| ONS batch scoring | Python | 66.5197 | — | 0.0005 | 23.9840 | 42.5351 | 1.0179 | 0.0002 |
| ONS batch scoring | Numba | 1.1854 | — | 0.0004 | 0.2543 | 0.9306 | 0.0229 | 0.0001 |
| ONS batch scoring | C | 0.7892 | — | 0.0006 | 0.2510 | 0.5375 | 0.0131 | 0.0001 |
| ONS batch scoring | Beta cache | 0.6917 | — | 0.0006 | 0.2262 | 0.4648 | 0.0113 | 0.0001 |
| ONS batch scoring | Free B array | 0.6361 | — | 0.0006 | 0.2154 | 0.4200 | 0.0102 | 0.0001 |
| ONS batch scoring | Candidate lists | 0.6749 | — | 0.0007 | 0.2164 | 0.4577 | 0.0111 | 0.0001 |
| ONS batch scoring | Posterior reuse | 0.5689 | — | 0.0006 | 0.2178 | 0.3504 | 0.0097 | 0.0001 |
| ONS batch scoring | Adaptive widths | 0.5099 | — | 0.0007 | 0.2182 | 0.2909 | 0.0088 | 0.0001 |
| ONS batch scoring | [Parallel chains](results/S9-1-chains/20261230T202240.237888Z/profile-ons-batch-scoring.json) | 0.4090 | — | 0.0008 | 0.1746 | 0.2335 | 0.0069 | 0.0001 |
| ONS batch scoring | [Parallel candidates](results/S9-2-candidates/20261231T051054.109186Z/profile-ons-batch-scoring.json) | 0.3038 | — | 0.0007 | 0.0304 | 0.2727 | 0.0078 | 0.0001 |
| ONS batch scoring | [Parallel groups](results/S9-3-groups/20261231T051054.109186Z/profile-ons-batch-scoring.json) | 0.0679 | — | 0.0007 | 0.0270 | 0.0401 | 0.0011 | 0.0001 |
| ONS custom updates | Python | 29.7582 | — | 0.0005 | 28.8219 | 0.9357 | 0.8719 | 0.0001 |
| ONS custom updates | Numba | 0.7313 | — | 0.0005 | 0.7082 | 0.0225 | 0.0207 | 0.0002 |
| ONS custom updates | C | 0.4102 | — | 0.0006 | 0.3973 | 0.0121 | 0.0117 | 0.0001 |
| ONS custom updates | Beta cache | 0.3108 | — | 0.0006 | 0.3009 | 0.0093 | 0.0090 | 0.0001 |
| ONS custom updates | Free B array | 0.3102 | — | 0.0007 | 0.2999 | 0.0095 | 0.0092 | 0.0001 |
| ONS custom updates | Candidate lists | 0.3099 | — | 0.0007 | 0.2997 | 0.0095 | 0.0092 | 0.0001 |
| ONS custom updates | Posterior reuse | 0.3055 | — | 0.0006 | 0.2963 | 0.0084 | 0.0082 | 0.0001 |
| ONS custom updates | Adaptive widths | 0.3042 | — | 0.0006 | 0.2950 | 0.0085 | 0.0082 | 0.0001 |
| ONS custom updates | [Parallel chains](results/S9-1-chains/20261230T202240.237888Z/profile-ons-custom-updates.json) | 0.2477 | — | 0.0006 | 0.2399 | 0.0071 | 0.0069 | 0.0001 |
| ONS custom updates | [Parallel candidates](results/S9-2-candidates/20261231T051054.109186Z/profile-ons-custom-updates.json) | 0.0442 | — | 0.0007 | 0.0364 | 0.0070 | 0.0068 | 0.0001 |
| ONS custom updates | [Parallel groups](results/S9-3-groups/20261231T051054.109186Z/profile-ons-custom-updates.json) | 0.0395 | — | 0.0007 | 0.0374 | 0.0014 | 0.0012 | 0.0001 |
| ONS batch scoring + custom updates | Python | 25.0436 | — | 0.0005 | 24.0994 | 0.9436 | 0.8795 | 0.0001 |
| ONS batch scoring + custom updates | Numba | 0.2788 | — | 0.0004 | 0.2579 | 0.0204 | 0.0197 | 0.0001 |
| ONS batch scoring + custom updates | C | 0.2667 | — | 0.0006 | 0.2542 | 0.0117 | 0.0115 | 0.0001 |
| ONS batch scoring + custom updates | Beta cache | 0.2332 | — | 0.0006 | 0.2233 | 0.0092 | 0.0090 | 0.0001 |
| ONS batch scoring + custom updates | Free B array | 0.2311 | — | 0.0007 | 0.2208 | 0.0095 | 0.0092 | 0.0001 |
| ONS batch scoring + custom updates | Candidate lists | 0.2313 | — | 0.0006 | 0.2213 | 0.0093 | 0.0090 | 0.0001 |
| ONS batch scoring + custom updates | Posterior reuse | 0.2291 | — | 0.0006 | 0.2198 | 0.0086 | 0.0083 | 0.0001 |
| ONS batch scoring + custom updates | Adaptive widths | 0.2282 | — | 0.0006 | 0.2191 | 0.0085 | 0.0082 | 0.0001 |
| ONS candidate restriction | Candidate lists | 0.4488 | 0.0134 | 0.0011 | 0.0060 | 0.4282 | 0.0095 | 0.0001 |
| ONS candidate restriction | Posterior reuse | 0.3823 | 0.0131 | 0.0012 | 0.0058 | 0.3620 | 0.0087 | 0.0001 |
| ONS candidate restriction | Adaptive widths | 0.3140 | 0.0132 | 0.0011 | 0.0051 | 0.2945 | 0.0077 | 0.0001 |
| ONS candidate restriction | [Parallel chains](results/S9-1-chains/20261230T202240.237888Z/profile-ons-candidate-restriction.json) | 0.2555 | 0.0105 | 0.0009 | 0.0042 | 0.2397 | 0.0062 | 0.0002 |
| ONS candidate restriction | [Parallel candidates](results/S9-2-candidates/20261231T051054.109186Z/profile-ons-candidate-restriction.json) | 0.2588 | 0.0108 | 0.0009 | 0.0042 | 0.2428 | 0.0063 | 0.0001 |
| ONS candidate restriction | [Parallel groups](results/S9-3-groups/20261231T051054.109186Z/profile-ons-candidate-restriction.json) | 0.0567 | 0.0112 | 0.0010 | 0.0041 | 0.0402 | 0.0012 | 0.0001 |
| ONS batch scoring + custom updates + candidate restriction | Candidate lists | 0.0276 | 0.0125 | 0.0010 | 0.0039 | 0.0102 | 0.0100 | 0.0001 |
| ONS batch scoring + custom updates + candidate restriction | Posterior reuse | 0.0272 | 0.0130 | 0.0009 | 0.0039 | 0.0094 | 0.0092 | 0.0000 |
| ONS batch scoring + custom updates + candidate restriction | Adaptive widths | 0.0269 | 0.0124 | 0.0010 | 0.0040 | 0.0095 | 0.0093 | 0.0000 |
| ONS cached batch scoring | [Adaptive widths](results/S7-5-adaptive/20261230T011822.176897Z/profile-ons-cached-batch-scoring.json) | 0.3196 | — | 0.0006 | 0.0288 | 0.2899 | 0.0084 | 0.0002 |
| ONS cached batch scoring | [Parallel chains](results/S9-1-chains/20261230T202240.237888Z/profile-ons-cached-batch-scoring.json) | 0.2597 | — | 0.0007 | 0.0228 | 0.2360 | 0.0073 | 0.0002 |
| ONS cached batch scoring | [Parallel candidates](results/S9-2-candidates/20261231T051054.109186Z/profile-ons-cached-batch-scoring.json) | 0.2410 | — | 0.0007 | 0.0064 | 0.2338 | 0.0067 | 0.0001 |
| ONS cached batch scoring | [Parallel groups](results/S9-3-groups/20261231T051054.109186Z/profile-ons-cached-batch-scoring.json) | 0.0459 | — | 0.0007 | 0.0052 | 0.0399 | 0.0011 | 0.0001 |
| ONS cached batch scoring + custom updates | [Adaptive widths](results/S7-5-adaptive/20261230T011822.176897Z/profile-ons-cached-batch-scoring-custom-updates.json) | 0.0376 | — | 0.0006 | 0.0284 | 0.0085 | 0.0083 | 0.0001 |
| ONS cached batch scoring + custom updates + candidate restriction | [Adaptive widths](results/S7-5-adaptive/20261230T011822.176897Z/profile-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) | 0.0260 | 0.0145 | 0.0011 | 0.0012 | 0.0092 | 0.0090 | 0.0001 |
| ONS cached batch scoring + custom updates + candidate restriction | [Parallel chains](results/S9-1-chains/20261230T202240.237888Z/profile-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) | 0.0234 | 0.0142 | 0.0009 | 0.0009 | 0.0074 | 0.0072 | 0.0000 |
| ONS cached batch scoring + custom updates + candidate restriction | [Parallel candidates](results/S9-2-candidates/20261231T051054.109186Z/profile-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) | 0.0240 | 0.0150 | 0.0009 | 0.0009 | 0.0072 | 0.0071 | 0.0000 |
| ONS cached batch scoring + custom updates + candidate restriction | [Parallel groups](results/S9-3-groups/20261231T051054.109186Z/profile-ons-cached-batch-scoring-custom-updates-candidate-restriction.json) | 0.0181 | 0.0141 | 0.0010 | 0.0010 | 0.0019 | 0.0017 | 0.0000 |

## Synthetic profiles · seconds per call · 2 chains × 500 sweeps

| Profile | Total | Initialization | Links | Parameters | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python | 0.3503 | 0.0002 | 0.2810 | 0.0677 | 0.0014 |
| Numba | 0.2546 | 0.0003 | 0.2116 | 0.0413 | 0.0013 |
| C | 0.0048 | 0.0003 | 0.0039 | 0.0005 | 0.0001 |
| Beta cache | 0.0048 | 0.0003 | 0.0039 | 0.0005 | 0.0001 |
| Free B array | 0.0052 | 0.0006 | 0.0039 | 0.0005 | 0.0002 |
| Candidate lists | 0.0045 | 0.0003 | 0.0036 | 0.0005 | 0.0001 |
| Posterior reuse | 0.0045 | 0.0003 | 0.0036 | 0.0005 | 0.0001 |
| Adaptive widths | 0.0044 | 0.0003 | 0.0035 | 0.0005 | 0.0001 |
