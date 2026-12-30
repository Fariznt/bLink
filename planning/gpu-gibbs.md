# GPU Gibbs sampling · future stage after CPU profiling

**Deferred until after Stage 10.** This is a separate research proposal for large, dense, low-conflict problems. It requires no changes to the CPU stage. On the current ONS example a GPU prototype tied an eight-thread CPU running the same algorithm. The experiment below batches almost the whole link sweep while preserving one-to-one assignments.

## What to borrow from the literature

| Source | Finding and relevance |
|---|---|
| [Gonzalez et al., AISTATS 2011](https://proceedings.mlr.press/v15/gonzalez11a.html) | Chromatic Gibbs updates conditionally independent variables together. Connect rows that share a group or an eligible B. Unrestricted ONS makes a complete graph, so coloring exposes only one row at a time. Restricted problems can benefit. |
| [McVeigh, Spahn & Murray, 2019](https://arxiv.org/abs/1905.05337) | The closest record-linkage precedent I found uses post-hoc blocking and restricted MCMC. Given parameters, separate components of an existing candidate graph can be processed independently if we also join rows sharing a likelihood group. Imposing new blocks changes the target. |
| [Fioretto, Yeoh & Pontelli, AAAI 2016, § GPU-Gibbs](https://cdn.aaai.org/ojs/10127/10127-13-13655-1-2-20201228.pdf#page=4) | Their GPU implementation splits work across sampling processes and across possible values of a single variable. The latter maps directly to B candidates. Their application is optimization, so their best-sample selection has no role in our posterior sampler. |
| [Terenin, Dong & Draper, 2018](https://link.springer.com/article/10.1007/s11222-018-9809-3) | GPU Gibbs works well with large conditionally independent latent updates and reductions. Our group likelihoods at fixed parameters have this structure. The example has only 107 groups and the generic sampler needs many successive proposals. |
| [Ghavami, Rinard & Mansinghka, LAFI 2026](https://popl26.sigplan.org/details/lafi-2026-papers/17/A-Design-for-Massively-Parallel-Gibbs-Sampling-on-the-GPU-via-Static-and-Dynamic-Anal) | This workshop design combines graph coloring with scheduling across and within updates. Choose the granularity according to the workload. Their results are preliminary and use structured factor graphs. See also the [2025 MIT thesis](https://dspace.mit.edu/entities/publication/7d62a913-2083-48b5-8c93-a9c0202f14ed). |
| [Zoltowski et al., NeurIPS 2025, §3.1](https://arxiv.org/pdf/2508.18413#page=3) | Parallelizing across a chain's iterations is possible for differentiably reparameterizable Gibbs steps. A discrete partner choice, ownership changes and variable-length slice loops prevent a direct application here. |
| [Balakrishnan et al., GPU-GLMB, 2025 preprint](https://arxiv.org/pdf/2512.06230#page=3) | A close analogue in tracking breaks association dependencies by allowing multiple detections and using importance weighting. We require distinct B assignments, so that shortcut would change our model. |

I found no paper demonstrating a drop-in GPU implementation of this particular grouped one-to-one sampler with user-defined likelihoods and adaptive slice updates. The experiment below is an adaptation, with no claim of novelty.

## Experiment inspired by categorical sampling

[Kool, van Hoof & Welling, ICML 2019](https://proceedings.mlr.press/v97/kool19a.html) show how independent Gumbel perturbations turn log weights into a random ranking. [Ruiz et al., FlashSampling, 2026 preprint](https://arxiv.org/abs/2603.15854) combine score computation and randomized winner selection on the GPU for language models. We can use the same reduction for candidate scores and add a check for matching constraints.

1. At the start of the link sweep, freeze parameters and take a snapshot of the links. Generate independent uniforms for each row and candidate. For each of 40 unknown A rows, score all 1,000 B rows outside the fixed links, including occupied ones. Compute the maximum of `log_score - log(-log(U))` per row. The GPU returns 40 indices, just 160 bytes.
2. Visit rows in the original order, releasing each row's old partner. If no earlier sibling changed and the proposed winner is available, accept it. Otherwise recompute that row against the live group and take the maximum over eligible free partners using the **same** random values. Commit the assignment before visiting the next row.
3. Continue with the normal swaps and parameter step in a full sampler. The probe ends after the ordinary link sweep.

**Why this works.** Conditional on previous rows, this row's random values are still independent. An unchanged group's best candidate over a superset is also best over the live subset if it remains eligible. Every other case is recomputed. This is the same decision as serial Gumbel-max in exact arithmetic. It preserves the Gibbs conditional but changes the random stream relative to the package's inverse-CDF draw. The ONS formula can evaluate extra occupied pairs. A generic callback might reject an impossible sibling combination, so a general implementation would need to exclude these or require an explicit scoring contract.

## Measurements on this machine

The local Git-ignored `scratch/stage9/` directory contains the scripts, logs and commands. The GPU was an NVIDIA RTX 4070 Laptop with 8,188 MiB and driver 620.73.04. I used [OpenCL](https://developer.nvidia.com/opencl) with double precision, one work group of 256 threads per row. The CPU comparison used eight Numba threads on a Ryzen 9 8945HS. Both precomputed static name logs and cached state contributions. Each test replayed one ordinary link sweep from each of the last 200 states of a 400-sweep ONS run with both callbacks and no restrictions or swaps.

| Warm ordinary link sweep | Median over 5 passes | Range of pass means |
|---|---:|---:|
| GPU plus CPU validation and repair | 0.445 ms | 0.404–0.456 ms |
| Eight CPU threads with the same proposal and repair | 0.442 ms | 0.438–0.450 ms |

Times include generating 40,000 uniforms on the CPU, building per-row inputs, GPU transfers where applicable, live ownership checks and fallback scoring. They exclude initial static uploads, compilation, the serial reference check, parameter sampling and sample storage. This tests one implementation on one device. It provides no evidence of an end-to-end GPU speedup.

- Both paths matched a serial Gumbel-max reference on all 200 replayed sweeps. The largest absolute discrepancy in centered scores on the first snapshot was 8.53e-14. Two of 8,000 rows needed repair because a sibling changed. No other winner was blocked.
- A CPU stress test made all rows strongly prefer the same B. All 20 replays still matched, but 633 of 800 rows required repair. The fallback uses the original uncached callback, so its cost is particularly high. This stress test checks the algorithm and leaves GPU timing under contention open.
- Separate five-run CPU tests of 50 full sweeps with both callbacks reduced median warm time from 3.64 to 0.877 ms per sweep by caching state log probabilities per candidate chunk. All seeded outputs matched the existing CPU path. These full sweeps use the package's usual draw method. They are a different measurement from the replay table.
- Default ONS averaged 404.54 full group evaluations per sweep after the prior check, versus 11 with custom updates. A naive GPU port would repeatedly wait for 107 contributions before the next slice decision. This is a poor first target.

## Next decision

Use the Stage 10 CPU results as the baseline. For a GPU follow-up, batch multiple chains or larger rows, retain static inputs on-device and generate random values on-device with reproducible per-candidate indexing. This removes the prototype's 320 KB uniform upload per sweep. Test keeping the top few randomized options when conflicts are common, with full repair whenever siblings change or all returned options are blocked. Compare with optimized CPU scoring under the same workloads, including burn-in, ambiguous links, memory, cold starts and effective samples per second.

The existing C function pointers only execute host code. [Some Numba numeric functions can be recompiled for GPU execution](https://nvidia.github.io/numba-cuda/user/examples.html#jit-function-cpu-gpu-compatibility), subject to [device restrictions](https://nvidia.github.io/numba-cuda/user/cudapysupported.html). Our ONS callback uses a host thread-local beta cache and temporary arrays. A GPU implementation needs a dedicated batched scorer or a restricted device-compatible likelihood. Keep this optional until a full-chain benchmark justifies the API and maintenance cost.
