This file is written for an agent by the human dev. Don't edit it.

# social and task context
An applied math professor gave me the original code for checkAlgoMult.r. It is intended to be code for multi-signal bayesian record linkage hard coded towards a specific application at BLS (matching companies and subsidiaries). It was my job to understand it, to make corrections so that it actually started working, and to generalize the techniques to a more general and performant (i.e. we will eventually write systems level code after finalizing algorithm) mutli-signal bayesian record linkage package.
So essentially an engine that would be able to do the same function as the script. Provided the correct inputs, but also work with other inputs as well. Such as different likelihoods and different signals.
My primary underlying goal is learning a handful of high-performance tricks and mainly get a cheap resume boost for writing high performance code for BLS!

# context on current stage
The important file to consume for context right now is checkAlgoMult.r. This has the original script and technique for record linkage. We tested it example workload from the Bureau of Labor Statistics and it was successfully able to actually do some good linking. I'm currently at the stage where I took the broken prototype. And I fixed it, and now it produces good results.

Next, what we need to do is design the api / interface. Being aware of what's technically possible, and what would be fast and implementable for  this record linkage package.

# intended capabilities and concept
A python package with an API for record linkage. Uses C bindings for underlying speed. A user would define their custom likelihood function in some way in the python script, with a nice api interface. This is consumed by the package to generate a compiled C binary for that likelihood function somewhere (perhaps, they can provide a path, and that same path is taken as an argument for the likelihood by the core matching function---lmk if you have better ideas surrounding this). Then when the user calls the matching function with various arguments pertaining to generalizing the computation in checkalgomult.r, that likelihood is used (the concept was mentioned by PI as dynamically linked library; not sure how this is usually done, feel free to correct any of my design decisions)

I want to maximize intelligent use of parallelism where possible and in a way that is appropriate (multiprocessing? threads? where?). We might also find some algorithmic improvements to it.

The techniques of checkAlgoMult.r are used for the applied math of matching (obviously though, generalized)

stuff to include for Convenience
- Ready-made log-density helpers (beta, normal, Bernoulli).
- Named parameters instead of positions in `theta`.
- User-supplied starting links.
- Uncompiled debug mode for readable errors in user functions.

some key decisions
- **Parameter updates are generic.** The engine redraws each model parameter by slice sampling, using only the user's likelihood and prior. No hand-derived update formulas are required (as are used in checkAlgoMult.r script), so any likelihood works.
- **The engine is strictly 1-1; one-to-many comes through inputs.** An optional array marks which A rows are copies of the same record. The likelihood function receives the B rows linked to all copies. With no array it is a plain pair likelihood.
- **The user's likelihood is a Python function compiled by Numba.** Users write arbitrary numeric code and need no C compiler.


# stuff we'll hold off for now until we get to a "finished" product that can be handed in (v1). potential updates
- Allow by-path route for a hand-written C likelihood (stage 5?). so the engine uses it as a DLL for the likelihood, instead of our default, numba. this is just a convenience thing for other users + being able to mention DLL w.r.t. likelihood loading for a nice clean story
- even farther, we might want to be able to switch out the underlying engine via arguments to other MCMC algos or to an engine that does truly free adding and removing links instead of this fixed one-to-one matching where one-to-many is just achieved through this grouping trick.

# stages plan
1. correct code
2. design interface / needs
3. Make MVP that can match matching accuracy or other metric with the prototype script (so we know it "works") for an input that creates equivalency, as defined by @planning/interface. This is the compiled user-defined liklihood with numba, and a core engine in python (numpy)
{ we are here }
4. performance profiling (this, plus one version where njit decorator is removed, so we can see result of compiled user-defined likelihood with respect to a python baseline)
5. migrate core to C core with bindings to the python (sampler loops move to C, call the compiled likelihood through function pointer)
6. performance profiling
7. Algorithmic optimizations, starting with parameter-only values computed once per round instead (profiling in between, but ill count this as one for the "story")
8. performance profiling
9. parallism optimizations
10. performance profiling
11. helpers to generate various data objects that are in the data tuple passed to the linkage function (e.g. generating string similarity matrix), at some point

*for performance profiling, it would be good to test workload with and without the optional score_row and update params stuff. without is more realistic for future uses of this package, whereas having update params is more direct comparison with the original prototype script in R.

idea: will have a nice story to tell by the end, with measured performance upgrades from each technique/optimization

# verification
for now, just consider:
- workload 1: meeting a reasonable correctness metric threshold for the example workload we are dealing with (i.e. matching what we've seen in the more recent / better checkAlgoMult runs we have saved in @research-prototype-files/checkAlgoMult_runs/ )
- workload 2: meeting a reasonable correctness threshold for a simple 1-1 matching on synthetic workload with less parameters etc.

performance profiling on both workloads. #2 will be useful to see more engine overhead, #1 will split into 1a, 1b, 1c, 1d for with/without score_row and update_params inputs

we'll add more later.