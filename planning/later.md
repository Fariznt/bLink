# Interface additions deferred past the MVP

Speed (human: this is stuff i didnt read and understand fully but would want to look at later most MVP; has been pruned for obviously stupid stuff)
- A way to compute values once per `theta` instead of inside each candidate score. The example's `score_row` still recomputes `log(theta[...])` for every candidate. The 5.1x figure was measured against the older per-candidate `loglik` path, not against this baseline. (just caching during scoring)
- Chains run on threads.
- Slice width per parameter. The throwaway test used 1.0 for all and needed about 8 likelihood evaluations per parameter.  (optional array passed as arg)
- Candidate restriction, so data and scoring need not cover every A-B pair.
- Option to store fewer iterations, for large `n_a`.
- Ship a small-matrix helper (solve / Cholesky written as plain loops) for likelihoods that need matrix algebra, e.g. several numeric fields with correlated errors. Reason: calling `np.linalg` inside `loglik` tested about 50x slower than the hand-written version for a 3x3 and did not scale on threads.

Parallelism (ideas and findings from throwaway tests on synthetic data; code in `scratch/agents/speed_proof/`)
- Parallel link sweep. A row's scores depend only on its own group's links; other rows only change which B rows are free. So score all rows at once on all cores, then run a cheap serial pass in which each row draws from its precomputed scores, skipping B rows that are taken. Rows of the same group go in separate rounds.
- It is exact, not an approximation. With parameters held fixed, link probabilities matched the serial sweep within run-to-run noise (largest gap 0.029, against 0.011 and 0.024 between repeat runs of one method).
- Measured on 8 threads: 3.9x at the script's size, 6.8x at 1,000 unknown rows x 10,200 B rows. 16 threads gave nothing over 8; the machine has 8 physical cores.
- Limit: rounds per sweep equal the largest number of unknown rows in one group, so very large groups parallelise poorly.
- Requirements: the link step must not promise a row order (done in `interface.md`), and the scoring function must be safe to call from several threads (it already may not modify its arguments).
- Chains on threads: compiled likelihood calls from 8 threads did not slow each other down (8x the work in 1.1x to 1.25x the time). This gives more draws per second, not a shorter burn-in.
- Not checked: whether this sweep is already published.
- Open problem: with parameters being updated, runs that differed only in seed disagreed by up to 0.60 on a link's probability after 40,000 iterations. Undiagnosed. A reason to run several chains and compare them.
