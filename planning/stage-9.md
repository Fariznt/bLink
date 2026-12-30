# Stage 9 proposal · CPU parallelism

**Give each call a thread budget. Run independent chains first, then use spare cores to score the current row's candidates and the current proposal's groups.** Keep every random draw and every change to the matching in the original order. This speeds up both a fixed set of chains and a single long chain.

Stage 9 covers three changes to the generic CPU engine and one separately measured optimization in the ONS example. Stage 10 profiles the completed CPU implementation. Keep the current Gibbs sweep, candidate order, inverse-CDF draw, swaps, cycles and slice sampler throughout. No new sampling algorithm or backend abstraction is needed.

**Decision for review.** May a threaded `score_row` receive a subset of the current candidates? I recommend yes when the caller opts into threading. The serial default keeps one call per row. The cache and both other forms of threading work with either decision.

## What the measurements say

The [last serial profiles](../profiling/summary.md) explain why both loops matter. In ten default ONS sweeps, links take 292 ms and parameters take 289 ms. Even free link scoring would leave about half the runtime. With custom updates, links take 96–97% of unrestricted runtime. With restricted candidates and generic updates, parameters take 294.5 ms and links only 5.1 ms.

I tried a Python thread pool and two small OpenMP loops against `1b1eafb` on the eight-core Ryzen 9 8945HS. These are feasibility measurements. Stage 10 should repeat them on the packaged implementation. All tested configurations reproduced the serial link and parameter arrays byte for byte and returned the same tuning cutoff.

### One chain with the original callbacks

Median warm milliseconds per sweep over three calls of ten sweeps with [profiling inputs](../profiling/workloads.py), seed 1, swaps off. Times include `link()` setup and storage. Candidate construction and JIT compilation are **excluded**, so restricted timings have a different boundary from the archived benchmarks.

| ONS workload | Serial | 4 threads | 8 threads | Speedup at 8 |
|---|---:|---:|---:|---:|
| Default | 58.57 | 17.06 | 11.36 | 5.16× |
| Batch scoring | 51.05 | 15.00 | 9.57 | 5.34× |
| Custom updates | 30.91 | 8.76 | 4.92 | 6.28× |
| Both callbacks | 23.33 | 6.85 | 3.97 | 5.87× |
| Restricted, default | 31.73 | 9.51 | 6.08 | 5.22× |
| Restricted, both callbacks | 1.46 | 0.86 | 1.21 | 1.21× |

Default ONS at eight threads took **35.13 ms** with only candidate scoring parallel and **36.46 ms** with only group evaluation parallel. Combining them cut it to **11.36 ms**. The shortest restricted case was noisy at eight threads (0.68–4.95 ms per sweep).

A separate check used the example starting values, swaps on, 400 sweeps and 200 discarded, once per configuration. Default ONS went from 24.71 s to 4.25 s with eight threads and recovered 39/40 links with mean P(true) 0.9801. Both callbacks went from 9.35 s to 1.54 s, or 0.502 s to 0.234 s with restriction. A single synthetic chain of 500 sweeps **slowed from 2.59 to 6.57 ms** when we threaded its 12-group density loop. Keep small loops serial.

### Separating caching from threading

A second CPU probe compared the existing and cached versions of the ONS `score_row` callback at both thread counts. Each cell is the median warm milliseconds per full sweep over three 50-sweep calls, one chain, seed 1, swaps off. Candidate lists were prepared before timing. Each configuration matched its workload's original serial link and parameter draws byte for byte and had the same tuning cutoff.

| ONS workload | Original, 1 thread | Cached, 1 thread | Original, 8 threads | Cached, 8 threads |
|---|---:|---:|---:|---:|
| Batch scoring, generic slice updates | 53.00 | 33.16 | 8.96 | 6.51 |
| Both callbacks | 23.46 | 3.92 | 3.76 | 0.89 |
| Both callbacks, restricted | 1.35 | 1.01 | 0.62 | 0.32 |

With both callbacks and unrestricted candidates, caching alone gave **5.99×** on one thread. Threading the cached workload gave another **4.4×**. Caching makes each candidate cheaper, so tune the minimum work per thread with the cache enabled. The default ONS workload has no `score_row` and gets no benefit from this cache.

### Multiple chains with the original callbacks

Fixed work, median of three warm calls. Each row compares the same seeds, chains and sweeps. The eight-chain trial used one thread per chain. The four-chain trial compared ways to split eight cores.

| ONS workload | Chains × sweeps | Serial | Concurrent chains × threads each | Wall time | Speedup |
|---|---:|---:|---:|---:|---:|
| Default | 8 × 10 | 4.767 s | 8 × 1 | 0.659 s | 7.23× |
| Both callbacks | 8 × 10 | 1.855 s | 8 × 1 | 0.264 s | 7.03× |
| Default | 4 × 10 | 2.373 s | 4 × 1 | 0.605 s | 3.92× |
| Default | 4 × 10 | 2.373 s | 4 × 2 | 0.333 s | 7.13× |
| Default | 4 × 10 | 2.373 s | 2 × 4 | 0.356 s | 6.66× |
| Default | 4 × 10 | 2.373 s | 1 × 8 | 0.393 s | 6.04× |

The local, Git-ignored `scratch/stage9/` directory holds the original probe scripts and logs. The second CPU comparison reused the cached callback and OpenMP probe with the settings above. The probes use temporary code substitutions and fixed-size workloads. No package changes are needed to reproduce them locally.

## Implementation order

### 9.0 · Cache ONS state contributions independently

Make this a separate example-only change before tuning the engine. In [ONS score_row](../examples/gov_orgs_ons_model.py#L137), compute siblings as today. For each state, calculate the combined log contribution of both Bernoulli channels for each of two possible candidate flags, absent or present. The candidate loop then reads one entry per state and sums in the existing order. For the 50-state example this is a 50 × 2 table of doubles, 800 bytes per callback invocation.

The table depends on the current parameters, A flags and sibling links. Keep it local to one callback invocation, including when a worker handles only a chunk. Leave the generic engine, scalar `loglik`, and parameter updates alone. No shared cache, invalidation scheme or extra callback is required.

Before moving on, compare the original and cached callbacks on one thread. Extend the [model tests](../tests/unit/test_model.py) to cover both candidate flags, sibling presence, different state counts, changes to parameters between calls, and one-candidate lists. Verify that scoring chunks and concatenating the results reproduces full-row scores. Keep the original revision available for the Stage 10 comparison.

### 9.1 · Run chains concurrently and measure wall time

Add a keyword-only `n_threads=1` to [link](../linkage/engine.py#L254). Keep `n_chains` purely statistical. Never create extra chains, shorten burn-in or split iterations across workers. With budget T and C chains, use at most min(T, C) chain workers. Once the native loops land, give each active chain floor(T / min(T, C)) threads **including** its caller. Leave remainders idle initially. For example, four chains with eight threads use four teams of two.

- Move the [chain loop body](../linkage/engine.py#L407) into a task. Build the shared sampler and compile adapters once before dispatch. Use a bounded `ThreadPoolExecutor` with a direct path for one worker. [The binding](../linkage/_bindings.py#L48) already releases the GIL. Processes would add startup, model compilation and data sharing costs.
- Spawn seed streams in chain order. Initialize each generator and seed Numba's callback RNG **on the executing worker for every chain**, including reused workers. Keep links, tuning, work buffers and RNGs private. Share read-only inputs and write directly to the allocated output slice by chain index. Join before returning or propagating errors. Take the maximum tuning cutoff after joining.
- Give each profiled chain a private timer. The current [profiler](../profiling/profile_engine.py) reads a context variable and subtracts phase times from elapsed time. Overlapping phases break that calculation. Report wall time separately from per-chain phase times. Preserve the single-chain fields.

### 9.2 · Score one row across cores

Two unknown rows can compete for the same B partner. Within one row, every candidate can be scored independently while its siblings and parameters stay fixed.

In [sweep](../linkage/_sampler.c#L124), form exactly the current candidate list, including the old partner. ONS has 961 choices per unrestricted update. Divide contiguous ranges among workers. For scalar scoring, copy the gathered group partners into private scratch before changing `pos`. For batch scoring, pass each chunk and its matching output slice to `score_row`. Join, validate and call the existing `draw` once. Only the chain's caller changes the free pool or owner map. Keep swaps and cycles serial.

**API decision.** The [interface](interface.md#what-happens-in-one-round) currently says one batch call per row. For opt-in threaded runs, allow multiple calls on disjoint candidate slices. Each score must depend only on the candidate, group, parameters and data. Document that scoring must be deterministic and safe to call concurrently. Preserve the single call when serial. Keep random custom updates on the chain's caller. If the one-call guarantee must hold in every mode, parallelize only the scalar candidate loop in this step. Batch users would still benefit from the ONS cache where applicable, concurrent chains and parallel group evaluations.

### 9.3 · Evaluate groups across cores

In [density](../linkage/_sampler.c#L264), check the prior first and retain the early rejection. At a fixed proposal, all 107 ONS group likelihoods can be evaluated independently, including the known links. Store one result per group. Add them to the prior in the original group order to preserve rounding and subsequent slice decisions. Keep coordinate updates, bracket expansion, shrinkage and width adaptation sequential. This also helps equal-size and restricted problems where candidate parallelism buys little.

### Shared implementation choices for 9.2 and 9.3

Use optional OpenMP with explicit team sizes on each region and static contiguous partitions first. Keep state per chain, allocate scratch once, and collect callback failures by index for deterministic reporting after the join. Avoid global runtime settings. Test builds with and without OpenMP, keeping chain threads available on both. Report when requested inner parallelism is unavailable. Keep BLAS and Numba worker pools at one in benchmarks and document oversubscription risks for threaded user callbacks.

The probe skipped candidate loops under 128 entries and always threaded density. Start by testing a similar cutoff for candidates and a 32–64 group minimum for density. Counts alone can mislead for cheap callbacks. Benchmark a cheap wide model as well as ONS before choosing defaults. Only try persistent native teams if measured barrier costs justify the added complexity.

## Deferred CPU experiments

- The [earlier row-round idea](later.md) scores ahead across rows. ONS has 33, 6 and 1 unknown rows in successive group rounds. Revisit only if splitting the live candidate list stalls on a representative workload. Keep the existing draw order for Stage 9.
- For much larger sparse problems, test parallel updates across different groups with disjoint eligible sets. The current restricted ONS data gives 13 ordered waves for 40 short rows.
- Consider explicit SIMD only after profiling the cached callback. Preserve floating-point order and avoid relaxed math in the sampler.
- Track restricted name preprocessing separately. Computing the 780 eligible similarities instead of all 288,000 reduced the warm helper time from 1.75 s to 6.9 ms in a separate probe. The existing sampler benchmarks prepare this matrix outside the timer.

## Stage 10 acceptance plan

- Measure each implementation step separately. For the three ONS workloads with batch scoring, repeat the four-way comparison above using the packaged engine. Compare thread counts with the same callback and compare callbacks at the same thread count. Keep default ONS as the main measure of generic engine speedup.
- Extend the [benchmark driver](../profiling/benchmark.py) with chain and thread budgets, actual team sizes, build flags and separate controls for the two native loops during experiments. Keep the seven original cases, their timing boundaries and five warm repeats. Report cold calls, warm median and dispersion, elapsed time per single-chain sweep, and aggregate sweeps per second for fixed multi-chain work.
- Sweep 1, 2, 4 and 8 threads, with 16 as a check on simultaneous multithreading. Repeat longer runs with swaps, include cheap wide and large sparse cases, and check peak memory. Proposed goals on this machine are at least 3× on one default ONS chain and 5× on eight fixed chains, with serial and tiny workloads within 5% of baseline after accounting for noise.
- Extend [binding tests](../tests/unit/test_bindings.py) across worker counts, including more chains than workers, custom RNG updates, scalar and batch paths, ties, partial chunks, all-fixed links, equal-size swaps, restricted cycles, invalid scores and callback errors. Compare full seeded arrays and tuning on the same build. Keep the [existing accuracy gates](../tests/README.md).
- Investigate the earlier seed disagreement separately. Compare per-chain link frequencies before pooling, parameter diagnostics and effective samples per second on longer runs. Identical seeded output isolates scheduling errors. It cannot establish convergence.
