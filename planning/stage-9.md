# Stage 9 · CPU parallelism

All three levels are implemented. [link](../linkage/engine.py#L255) accepts a keyword-only `n_threads=1`. It sets the total sampler thread budget for a call. The user still chooses how many chains to sample with `n_chains`. The engine chooses chunk sizes internally. `n_threads` is the only new public argument.

**Running example.** Request three chains and eight threads on default ONS. The user supplies a compiled likelihood and prior. There is no `score_row` or `update_params`.

## Level 1 · Run independent chains together

Start one worker per chain up to the thread budget. Divide the budget equally among active chains, round down and leave any remainder unused. Each team includes its chain's own worker. Keep the budget per chain fixed for the call. Each row can use fewer workers.

With three chains and eight threads, each chain gets **two threads**. The sampler uses six threads and leaves two unused. Follow the first chain through the next two levels. The two threads score candidate links together. Level 3 also uses them during parameter updates.

If chains outnumber threads, queue the extra chains and give each active chain one thread. Each chain keeps its own seed, iteration count, burn-in and weight in the results.

## Level 2 · Score candidates for one link together

For one unknown A row, the [link step](../linkage/_sampler.c#L195) finds 961 eligible B partners including the current partner. Divide the list into chunks of **481 and 480**.

**Without `score_row`**, each thread calls `loglik` once per candidate in its chunk. It uses a private copy of the group's partners so it can substitute a candidate without affecting other threads. Each thread writes scores into its own part of the output array.

Once all scores are ready, the chain's worker draws one partner in the original candidate order and updates availability. Only then does it move to the next A row. This keeps two rows from claiming the same B.

### If the user supplies a batch scorer

The [interface](interface.md#what-happens-in-one-round) lets two threads call the same function concurrently, one with 481 candidates and one with 480. Only `candidates` and the matching `out` slice differ. The function signature stays the same. A candidate must receive the same score in either a partial or a full batch. We still draw once from all 961 scores. Serial scoring keeps one call per row.

Dev note: I'll allow it.

The [cached ONS scorer](../examples/gov_orgs_ons_model.py#L150) is already implemented and [profiled](../profiling/summary.md). Its lookup table is local to each call, so each chunk builds its own table. Repeated setup can outweigh the savings on short lists. The cutoff below accounts for both scorers.

### When to split a row

Both scalar and batch scoring use **32 eligible candidates per worker** as the minimum for a split. The [worker count](../linkage/_sampler.c#L157) is `max(1, min(threads_per_chain, eligible_count // 32))`. A chain with eight threads scores 63 candidates serially, 64 with two workers, 96 with three and 961 with eight. See the [cutoff rationale](../profiling/README.md#choosing-the-cutoff).

## Level 3 · Compute one point on the posterior curve in parallel

In the [slice sampling example](slice-sampling.md), suppose we draw an offset of 1.5. To decide whether to keep it, we need to know **how high the posterior curve is at 1.5**. Level 3 splits the work of calculating that one height across threads.

In ONS, imagine we’re updating a name coefficient instead of an offset. We hold the current links and all other parameters fixed. Each of the 107 companies gives us evidence about the same proposed value. We score each company’s linked pairs together, including known links.

For the proposed parameter vector $\theta$, [`density()`](../linkage/_sampler.c#L351) scores each company’s data $D_g$ given its current links $L_g$. On the log scale, the curve’s height is

$$
\mathrm{score}(\theta) = \log P(\theta) +
\underbrace{\sum_{g=1}^{107} \log P(D_g \mid L_g, \theta)}_{\text{work split across threads}}.
$$

In our two-thread example, [`score_groups()`](../linkage/_sampler.c#L327) assigns **54 companies** to one thread and **53** to the other. Each stores one log likelihood per company. The chain’s worker adds those scores to the log prior in the original order to preserve floating-point rounding.

The sampler compares that single score with the horizontal line. If the score reaches the line or higher, we keep the proposed value. Otherwise we shrink the interval and draw again. During stepping out, we use the same parallel calculation at each endpoint to decide whether to extend that side.

### Custom parameter updates

Each chain can run its own [custom update](../linkage/_sampler.c#L428) concurrently with other chains. Within a chain the engine calls it once. It can write several parameters, use random draws and depend on earlier changes. For example, [ONS](../examples/gov_orgs_ons_model.py#L184) draws the employment standard deviation before using it to draw the mean. The two name parameters left for slice sampling still use Level 3.

If a model spends substantial time here, its author could parallelize independent work inside the callback, such as tallying agreements by state. Measure callback time separately first. Keep seeded draws in order and avoid additional thread pools exceeding the budget. In the [cached ONS profile with custom updates](../profiling/results/S7-5-adaptive/20261230T011822.176897Z/profile-ons-cached-batch-scoring-custom-updates.json), all parameter work outside the two name parameters took about 0.2 ms across ten sweeps.

### One-to-one matching

With [no group labels](../linkage/engine.py#L215), each A row forms its own group. Level 3 splits the rows across threads even though each group contains just one pair. Level 2 applies whenever there are spare B rows. Equal file sizes use serial swaps instead, so skip candidate threading entirely. Level 1 still applies.

The [binding](../linkage/_bindings.py#L159) sets the group worker count once per chain, independently of candidate lists. Each worker needs at least 12 groups for a split. Fewer than 24 groups use the serial density loop without allocating a group score buffer. See the [cutoff measurements](../profiling/README.md#group-scoring).

## Implementation notes

1. **Chains.** Build the shared sampler and compile adapters once. Use a bounded Python thread pool around the [chain loop](../linkage/engine.py#L429), with a direct path for one active chain. [The C binding](../linkage/_bindings.py#L51) releases the GIL. Spawn seeds in chain order and seed the callback RNG on the executing worker for every chain, including reused workers. Keep mutable state private, write results by chain index and take the maximum tuning cutoff after joining.
2. **Candidates and groups.** Require OpenMP with explicit per-chain team sizes and contiguous ranges. Reuse scratch buffers. Require deterministic, thread-safe scoring. Combine failures from the same scoring callback and report them after joining. Keep the existing random draws, swaps, cycles and slice decisions serial within each chain. Fail the build without OpenMP. Reject undersized teams before scoring.
3. **Small workloads.** Tune Level 3 independently of candidate chunk size. A single synthetic chain slowed from 2.59 to 6.57 ms when the prototype threaded just 12 groups. Avoid nested BLAS or Numba worker pools in benchmarks.

## Evidence from CPU prototypes

Default ONS uses no optional callbacks. The first check isolates Level 1. The second holds the chain count at one and adds Levels 2 and 3 in order.

| Work held fixed | Change | Before | After |
|---|---|---:|---:|
| Eight chains, ten sweeps each | Level 1, eight concurrent chains | 4.77 s | 0.66 s |
| One chain, time per sweep | Level 2, eight threads scoring candidates | 58.57 ms | 35.13 ms |
| Same chain, time per sweep | Add Level 3 using the same eight threads | 35.13 ms | 11.36 ms |

These are medians of three warm calls on the eight-core Ryzen 9 8945HS using ten sweeps, seed 1 and swaps off. The prototypes reproduced all seeded draws and tuning cutoffs. Local scripts and logs are in `scratch/stage9/`.

## Stage 10 · Verification and profiling

- Compare full seeded arrays and tuning across thread counts, including budgets that leave a remainder, queued chains, both batch scorers, custom random updates, equal-size swaps, restricted cycles and callback errors. Keep the [accuracy checks](../tests/README.md).
- Compare successive levels using [alternating warm calls](../profiling/README.md#candidate-scoring) on one logical CPU per physical core. Use 60 pairs for short cases and 12 for the rest. Hold workload, scorer, total draws and timing boundaries fixed. Record actual team sizes, build settings, peak memory and cold starts. Give each chain a private timer and report wall time separately because phases overlap.
- Test 1, 2, 4 and 8 threads, then check 16 hardware threads. Verify that three chains get two threads each with either a six-thread or an eight-thread budget. Target at least 3× for one default ONS chain and 5× for eight fixed chains on this machine. Check that serial and tiny workloads stay within 5% of baseline after timing noise.
- Check longer runs with swaps and compare per-chain link frequencies and effective samples per second. Seeded equality alone cannot establish convergence.

Defer [scoring ahead across rows](later.md), sparse row scheduling, explicit SIMD and name preprocessing until the CPU results show where more work would help.
