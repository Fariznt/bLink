# Key decisions

1. **Parameter updates are generic by default, with an optional user override.** The engine redraws each model parameter by slice sampling, using only the user's likelihood and prior, so any likelihood works. A user who has hand formulas (as checkAlgoMult.r does) may supply `update_params` for those parameters; the engine slice-samples the rest. The example uses this override, so the MVP baseline keeps the script's formulas.

2. **The engine is strictly 1-1; one-to-many comes through inputs.** An optional array marks which A rows are copies of the same record. The likelihood function receives the B rows linked to all copies. With no array it is a plain pair likelihood.

3. **The user's likelihood is a Python function compiled by Numba.** Users write arbitrary numeric code and need no C compiler. Rejected: Cython (needs a compiler), JAX (the whole engine would have to be written in it), our own Python-to-C translator (a compiler project). Hand-written C in a DLL is deferred, not ruled out.

4. **The link step scores a row's candidates together.** The user may supply `score_row`, which scores every candidate for one A row in one call, so work that does not depend on the candidate is done once per row. If it is omitted, the engine calls `loglik` once per candidate. The example supplies `score_row`, matching how checkAlgoMult.r scores a row. Computing values that depend only on `theta` once per round, instead of once per row, is a later stage.
