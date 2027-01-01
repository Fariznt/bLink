# bblink · Bayesian bipartite linkage

A high-performance record linkage engine for two files, with matching models you write in Python.

[Quickstart](#quickstart) · [Architecture](#architecture-and-key-design-decisions) · [Benchmarks](#performance-and-benchmarks) · [Limitations](#limitations-and-future-work) · [Usage documentation](#usage-documentation)

## Problem and motivation

When two files lack a shared ID, record linkage identifies which entries refer to the same person or organization. In this example, combining names with simulated employment data resolves two matches that name similarity alone gets wrong.

| Name in file A | Closest name in file B | Match recovered by bblink |
| --- | --- | --- |
| Food StandardseAgency | Food Standards Scotland | **Food Standards Agency** |
| Nogthumberland Ntonal Park Authority | Exmoor National Park Authority | **Northumberland National Park Authority** |

To estimate how likely each match is, bblink samples possible assignments using Markov chain Monte Carlo (MCMC). On the [ONS benchmark](#performance-and-benchmarks), 4,000 iterations require nearly 154 million candidate evaluations. The R prototype took **47 minutes 42 seconds**. After compilation, bblink took **3.17 seconds** with the same pool of candidates.

## Quickstart

### Install

```bash
python -m pip install bblink
```

### Match two small files

This example runs with just the installed package. File A has two measurements. File B has three, in a different order. Assume the measurements of a matching pair differ by normally distributed noise with a standard deviation of one.

```python
import numpy as np
from numba import njit
from bblink import link, distributions, preprocessing

@njit
def loglik(a_rows, b_rows, theta, data):
    a, b = data
    return distributions.normal_logpdf(a[a_rows[0]], b[b_rows[0]], 1.0)

@njit
def log_prior(theta):
    return 0.0  # No unknown model parameters.

a = np.array([10., 30.])
b = np.array([31., 9., 60.])
result = link(loglik, log_prior, data=(a, b), n_a=len(a), n_b=len(b),
              theta0=[], n_iter=200, seed=7)
matches, probabilities = result.best_links()
print(matches.tolist())  # [1, 0]
```

The first row in A matched the second row in B. The last B row was unused. For text fields, see [preprocessing](#prepare-model-inputs).

### Get the larger examples

The ONS examples below use files in the [repository](https://github.com/Fariznt/bblink/tree/main/examples). After installing bblink, run the following commands to get them. Running inside the examples directory keeps the source package from shadowing the installed wheel.

```bash
git clone https://github.com/Fariznt/bblink.git
cd bblink/examples
```

### Link companies to establishments (example)

The [base example](https://github.com/Fariznt/bblink/blob/main/examples/gov_orgs_ons.py) uses real organization names from the UK Office for National Statistics (ONS) with simulated spelling errors, company groups and employment reports. The goal is to match 240 rows from 107 companies in file A to their establishments among 1,200 records in file B. We know 200 links and hold back 40 to check the predictions.

Run this block from the cloned `examples` directory.

```python
from bblink import link
import gov_orgs_ons_model as ons

# Load both files and prepare the comparisons the model will use.
# Keep the 40 hidden answers (truth) out of link(). We'll check them afterward.
data, groups, known, truth, names_a, names_b = ons.load_data()

# Each iteration gives every A row a distinct partner in B and updates
# the model's estimates of how closely matching records tend to agree.
result = link(
    loglik=ons.loglik,        # How well do the proposed matches explain a company's data?
    log_prior=ons.log_prior,  # Which parameter values seem plausible before seeing any data?

    # Six arrays for loglik() to use. For every A–B pair we have a name similarity
    # score and a flag for near-exact agreement. For each file we also have
    # employee totals and flags showing which states each record covers.
    # These are our matching signals.
    data=data,
    n_a=len(names_a),         # 240 rows to match, one per establishment in A.
    n_b=len(names_b),         # 1,200 possible partners in B.
    theta0=ons.THETA0,        # Initial guesses for the model's 105 parameters.
    n_iter=400,               # Repeat the matching and parameter updates 400 times.
    burn_in=200,              # Skip the first 200 iterations when summarizing results.
    groups=groups,            # Company ID for each A row, so we can compare company totals.
    known_links=known,        # Fix 200 matches. Use -1 for rows whose partner is unknown.
    within_group_swaps=True,  # Let two rows in the same company trade B partners.
    seed=1,                   # Make the random choices reproducible.
)

matches, probabilities = result.best_links()  # Predict a partner for every A row.
correct, mean_true = result.report(truth, names_a, names_b)  # Check the 40 hidden links.
```

Use **`best_links()`** to get predictions. It returns each row’s most frequent partner and the fraction of retained draws that chose it. You can use it even if you have no known matches.

Use **`report()`** when you have answers to check those predictions against. Here, `truth` contains the answers for 40 rows and `-1` for the 200 already fixed during fitting. The base model recovered **39 of the 40** hidden links.

See the [full ONS example](#full-ons-example) for the model and optimizations, or go to [Usage documentation](#usage-documentation) to work with your own data.

## Architecture and key design decisions

### Development

I generalized a [model-specific R prototype](https://github.com/Fariznt/bblink/blob/main/research-prototype-files/checkAlgoMult.r) from [Roee Gutman](https://vivo.brown.edu/display/rg5) into a record linkage engine, profiling each iteration to inform successive optimizations. The [resulting optimizations](#performance-and-benchmarks) made sampling **903× faster** on the ONS workload.

### A Python model inside a C sampler

<picture>
  <source type="image/svg+xml" srcset="https://raw.githubusercontent.com/Fariznt/bblink/main/assets/architecture.svg">
  <img src="https://raw.githubusercontent.com/Fariznt/bblink/main/assets/architecture.svg" alt="You define the model and pass data and settings from Python. Numba compiles your functions so the C sampler can call them directly as it updates links and parameters. It returns the samples to Python.">
</picture>

You write a log likelihood and a log prior in Python and decorate both with `@njit`. Numba compiles them to machine code. When you call `link()`, bblink uses `ctypes` to pass the data and function pointers to the C sampler. The sampler can then score millions of candidates without calling back into the Python interpreter.

By default, the engine evaluates one candidate at a time and updates each parameter by slice sampling. You can specialize either step independently. Supply `score_row` to share calculations across candidates, or `update_params` to draw parameters with known conditional distributions and leave the rest to the slice sampler.

### How the sampler moves between assignments

Every A row needs a distinct B partner. When B has unpaired rows, the sampler scores the current partner and every other unpaired B row to pick the next link assignment. With equally sized files, every B row is taken, so single-row updates would leave the sampler stuck. For each unfixed row, the sampler picks another unfixed row at random when possible. It then chooses whether to keep or swap their partners with probabilities proportional to the likelihoods of the two assignments.

### Two levels of parallelism

**Across chains.** Each chain has its own assignments, parameter values and random number stream, so chains can run independently. The engine divides the `n_threads` budget evenly among active chains. With eight threads and four chains, each chain gets two threads. If there are more chains than threads, the remaining chains wait their turn.

**Within a chain.** Each update in Gibbs sampling depends on earlier choices, but two expensive parts of an update can run in parallel.

1. **Scoring candidate matches.** Choosing a partner for one A row changes which B rows are available next. The engine therefore updates one row at a time, splitting that row’s eligible candidates for scoring evenly among workers. If you supply a batch scoring function `score_row`, each worker calls it on its own batch. Short lists stay on one thread.
2. **Evaluating parameter proposals.** During slice sampling, the engine evaluates each proposed parameter value against all groups. With the links and proposed parameters fixed, workers can compute each group’s log likelihood independently. The sampler then adds their contributions to the log prior in a fixed order to obtain the proposal’s unnormalized log posterior.

The engine keeps the order of random draws and sums fixed so that changing the thread count preserves reproducibility.

## Performance and benchmarks

**In progress.** Larger workloads are next. Each ONS chain runs for 4,000 iterations, including 2,000 for burn-in. The first two rows time **one chain**, starting with the [R prototype](#development). The parallelism row compares the total time for **four chains** running sequentially on one thread versus concurrently on eight threads.

| Optimization | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Native sampling engine | 47 min 42 s | 108.09 s | 26.48× |
| Algorithmic optimizations | 108.09 s | 14.64 s | 7.39× |
| Parallelism | 58.25 s | 8.26 s | 7.05× |

The table data above is from matching all eligible candidates. With the optional optimization of [name-based candidate lists](#restrict-the-possible-matches) the eight-thread run took **1.07 s** for one chain, including list construction (down from our original ~48 minutes!).

The R prototype recovered **38/40** hidden matches and bblink recovered **39/40**. I measured sampling time on an AMD Ryzen 9 8945HS after warm-up, using one run for R and the median of three runs at each optimization stage for bblink. Including model compilation, the first eight-thread run of one unrestricted chain took **7.83 s**.

The **26.48×** speedup in the first row includes both the [move to C](#a-python-model-inside-a-c-sampler) and the elimination of nested sampling. The R prototype spent [64% of its profiled runtime](https://github.com/Fariznt/bblink/blob/main/profiling/summary.md#ons-profiles--seconds-per-call--1-chain--10-sweeps) refitting a Bayesian regression in Stan at every iteration. I used slice sampling to update the two name-similarity parameters directly within the existing chain.

### Algorithmic optimizations

- **Cache distribution calculations.** Many candidate names have different similarity scores but share the same beta distribution. The engine computes the distribution’s normalizing constant once and reuses it as long as both shape parameters stay the same.
- **Track available partners.** Previously, updating one A row required scanning all of B to find the unassigned rows. The sampler now keeps an array of free B rows. When a row changes partners, its old partner takes the new partner’s place in that array.
- **Reuse the current log posterior.** Slice sampling updates one parameter at a time. At the end of each update we already know the log posterior at the starting point for the next parameter. Reusing it saves a pass over every group.
- **Tune the search interval.** The slice sampler used to start every parameter’s search with an interval of width one. If the interval is too narrow, the sampler repeatedly expands it. If it is too wide, the sampler spends time shrinking it. During burn-in, the engine counts expansions and contractions to tune a separate starting width for each parameter.
- **Reuse state scores across candidates.** For a given company and state, a candidate establishment either has employees there or it doesn’t. The [ONS batch scorer](#full-ons-example) computes the contribution of both possibilities once per batch. Scoring each candidate then takes one lookup per state.

### Parallelism

Within-chain parallelism alone reduced runtime from **14.64 s to 3.17 s (4.62×)** on eight threads, bringing the overall speedup over R to **903×**. With four chains, using both [levels of parallelism](#two-levels-of-parallelism) yielded a **7.05×** speedup on the same eight threads.

For both chain counts, the one-thread and eight-thread runs with the same seed produced byte-identical arrays of sampled links and parameters.

See the [profiling summary](https://github.com/Fariznt/bblink/blob/main/profiling/summary.md#full-ons-runs) for individual timings, run settings and sampling diagnostics. The [R prototype guide](https://github.com/Fariznt/bblink/tree/main/research-prototype-files) explains how to compare Python’s link recovery with the two [saved R runs](https://github.com/Fariznt/bblink/tree/main/research-prototype-files/checkAlgoMult_runs).

## Limitations and future work

- **Fixed match counts.** bblink specializes in two-file linkage where each A row has a distinct B partner. Sampling the addition and removal of links would allow us to support unmatched A records and unknown numbers of matches per group.
- **Nearly equal file sizes.** When few B rows are free, the chain can mix slowly. Extending the equal-size swap step would let any two unfixed rows exchange partners directly. The best threshold for switching to swaps is still an open question.
- **Thread scheduling.** When scoring possible partners for one A row, the engine requires at least 32 candidates per worker before splitting the work. Measuring scoring time during warm-up could help the sampler choose a better threshold for each model.
- **GPU acceleration.** [Sequential dependencies in MCMC](https://arxiv.org/abs/1608.04329) limit how much work a GPU can do at once. Here, each link update changes which partners are available next. A GPU prototype (run on RTX 4070 Mobile) tied eight CPU threads on the ONS link step. Larger candidate pools or batches of independent chains could give the GPU more work between updates.

## Usage documentation

[Full ONS example](#full-ons-example) · [Model](#write-a-likelihood-and-a-prior) · [`link()`](#run-the-sampler) · [Results](#read-the-results) · [Groups](#match-one-record-to-several-rows) · [Candidates](#restrict-the-possible-matches) · [Callbacks](#supply-optional-model-functions) · [Preprocessing](#prepare-model-inputs) · [Distributions](#evaluate-log-probabilities-and-densities)

Each **draw** is one sampled assignment of every row of A to a distinct row of B, together with the corresponding model parameters. Some B rows may remain unused. All row indices start at zero, so keep your input arrays, labels and any known matches in the same row order.

### Full ONS example

Here’s the [ONS model](https://github.com/Fariznt/bblink/blob/main/examples/gov_orgs_ons_all.py) from scratch, with candidate restriction, batch scoring and custom parameter updates to exercise most of the package's functionality. We run four chains on eight threads. The only file you need beyond the installed package to run this is the [example CSV](https://github.com/Fariznt/bblink/blob/main/examples/data/gov_orgs_ons.csv).

Run the blocks in order from the cloned `examples` directory. For a smaller starting point, skip to [Write a likelihood and a prior](#write-a-likelihood-and-a-prior).

#### 1. Prepare the two files

Each row of A names an establishment but reports employment for its whole company. Rows in the same group repeat that company report. Each row of B describes one establishment. We compare names individually and employment once per company.

```python
import csv
from math import exp, inf, log, sqrt

import numpy as np
from numba import njit

from bblink import link
from bblink.distributions import bernoulli_logpmf, beta_logpdf, normal_logpdf
from bblink.preprocessing import token_set_similarity, trigram_candidates

with open("data/gov_orgs_ons.csv", encoding="utf-8", newline="") as source:
    rows = list(csv.DictReader(source))

a = [row for row in rows if row["file"] == "A"]
b = [row for row in rows if row["file"] == "B"]
names_a = [row["name"] for row in a]
names_b = [row["name"] for row in b]
groups = np.array([int(row["group"]) for row in a])
known = np.array([int(row["known_b"]) for row in a])
truth = np.array([int(row["true_b"]) for row in a])

# Keep name scores inside (0, 1) for the beta density.
similarity = token_set_similarity(names_a, names_b)
similarity = np.clip(similarity, 0.0001, 0.9999)
near_exact = similarity >= 0.9

states = [f"state_{s:02d}" for s in range(1, 51)]
emp_a = np.array([[row[s] for s in states] for row in a], dtype=float)
emp_b = np.array([[row[s] for s in states] for row in b], dtype=float)

total_a = emp_a.sum(axis=1)
total_b = emp_b.sum(axis=1)
flags_a = emp_a != 0
flags_b = emp_b != 0
data = (similarity, near_exact, total_a, total_b, flags_a, flags_b)

# Keep the ten closest eligible names, ties and candidates shared by a group.
allowed = trigram_candidates(names_a, names_b, top_k=10, known_links=known, groups=groups)
```

#### 2. Define the 105 parameters and their prior

| Entries in `theta` | Meaning |
| --- | --- |
| `0`, `1` | Logit of mean name similarity and precision of the beta distribution |
| `2` | Probability that name similarity is at least 0.9 |
| `3`, `4` | Mean and standard deviation of the log ratio of reported to linked employment |
| `5:55`, `55:105` | State agreement probabilities for absence and presence of employment |

The original model scores agreement on both absence and presence in each state. These flags are complements, so they agree on the same observations. We keep both sets of parameters to reproduce the workload.

```python
theta0 = np.empty(105)
theta0[:5] = [1.3, 4.7, 0.2, 1.0, 1.0]
theta0[5:] = 0.7

@njit
def log_prior(theta):
    intercept, phi, p_exact, mean, sd = theta[:5]
    if phi <= 0 or sd <= 0 or not 0 < p_exact < 1:
        return -inf

    # Normal priors on the name coefficients and a uniform prior on p_exact.
    lp = -0.5 * ((intercept - 1.3) / 0.5) ** 2
    lp -= 0.5 * ((phi - 4.7) / 0.5) ** 2

    # Normal/inverse-gamma prior expressed in terms of sd rather than variance.
    lp -= 3 * log(sd) + (50 + mean**2) / sd**2
    for p in theta[5:]:
        if not 0 < p < 1:
            return -inf
        lp -= 0.3 * log(p) + 0.7 * log(1 - p)  # Beta(0.7, 0.3)
    return lp
```

#### 3. Score a company

For a proposed set of links, add up the individual name scores, sum the linked establishments’ employee counts and take the union of the states where they operate. The company contributes one employment residual and one pattern of state agreements, regardless of how many establishments it has.

```python
@njit
def name_score(x, near_exact, mu, theta):
    phi, p_exact = theta[1], theta[2]
    similarity_score = beta_logpdf(x, mu * phi, (1 - mu) * phi)
    flag_score = bernoulli_logpmf(near_exact, p_exact)
    return similarity_score + flag_score

@njit
def state_score(agree, s, theta):
    absence_score = bernoulli_logpmf(agree, theta[5 + s])
    presence_score = bernoulli_logpmf(agree, theta[55 + s])
    return absence_score + presence_score

@njit
def loglik(a_rows, b_rows, theta, data):
    similarity, near_exact, total_a, total_b, flags_a, flags_b = data
    mu = 1.0 / (1.0 + exp(-theta[0]))
    names, total = 0.0, 0.0
    present = np.zeros(50, np.bool_)
    for i, j in zip(a_rows, b_rows):
        names += name_score(similarity[i, j], near_exact[i, j], mu, theta)
        total += total_b[j]
        for s in range(50):
            if flags_b[j, s]:
                present[s] = True

    i = a_rows[0]  # All rows in this group carry the same company report.
    residual = log(max(total_a[i], 1e-8)) - log(max(total, 1e-8))
    company = normal_logpdf(residual, theta[3], theta[4])
    for s in range(50):
        company += state_score(present[s] == flags_a[i, s], s, theta)
    return names + company
```

#### 4. Reuse work across candidate matches

Only the partner at `pos` changes. Score the other establishments once, then tabulate how much each state contributes if the candidate has zero or nonzero employment there. Each output must equal the corresponding full company score.

```python
@njit
def score_row(a_rows, b_rows, pos, candidates, theta, data, out):
    similarity, near_exact, total_a, total_b, flags_a, flags_b = data
    mu = 1.0 / (1.0 + exp(-theta[0]))
    base, total = 0.0, 0.0
    present = np.zeros(50, np.bool_)
    for k in range(len(a_rows)):
        if k == pos:
            continue
        i, j = a_rows[k], b_rows[k]
        base += name_score(similarity[i, j], near_exact[i, j], mu, theta)
        total += total_b[j]
        for s in range(50):
            if flags_b[j, s]:
                present[s] = True

    i = a_rows[pos]
    lookup = np.empty((50, 2))
    for s in range(50):
        # Without employees in this state, the candidate leaves the group unchanged.
        lookup[s, 0] = state_score(present[s] == flags_a[i, s], s, theta)
        # With employees here, the group is guaranteed to be present.
        lookup[s, 1] = state_score(flags_a[i, s], s, theta)

    log_total = log(max(total_a[i], 1e-8))
    for k, j in enumerate(candidates):
        name = name_score(similarity[i, j], near_exact[i, j], mu, theta)
        residual = log_total - log(max(total + total_b[j], 1e-8))
        company = normal_logpdf(residual, theta[3], theta[4])
        for s in range(50):
            flag = int(flags_b[j, s])
            company += lookup[s, flag]
        out[k] = base + name + company
```

#### 5. Draw 103 parameters directly

The prior and likelihood give us closed-form conditional distributions for the name flag, employment residuals and state agreement probabilities. We draw these ourselves and return a mask telling the sampler which two parameters still need slice sampling.

```python
@njit
def beta_draw(alpha, beta):
    # Avoid rounding a draw to exactly 0 or 1, outside the prior support.
    draw = np.random.beta(alpha, beta)
    if draw == 0.0:
        return np.nextafter(0.0, 1.0)
    if draw == 1.0:
        return np.nextafter(1.0, 0.0)
    return draw

@njit
def update_params(theta, links, groups, data):
    _, near_exact, total_a, total_b, flags_a, flags_b = data
    n = groups.max() + 1  # The engine renumbers group labels from zero.
    n_exact = 0
    representative = np.empty(n, np.int64)
    totals = np.zeros(n)
    present = np.zeros((n, 50), np.bool_)
    for i, j in enumerate(links):
        g = groups[i]
        if near_exact[i, j]:
            n_exact += 1
        representative[g] = i
        totals[g] += total_b[j]
        for s in range(50):
            if flags_b[j, s]:
                present[g, s] = True
    theta[2] = beta_draw(1 + n_exact, 1 + len(links) - n_exact)

    # One observation per company for the employment model.
    residuals = np.empty(n)
    agreement_counts = np.zeros(50)
    for g, i in enumerate(representative):
        residuals[g] = log(max(total_a[i], 1e-8)) - log(max(totals[g], 1e-8))
        for s in range(50):
            if present[g, s] == flags_a[i, s]:
                agreement_counts[s] += 1

    mean = residuals.mean()
    sum_squares = ((residuals - mean) ** 2).sum()
    shape = (1 + n) / 2
    rate = (sum_squares + 100 + 2 * n * mean**2 / (2 + n)) / 2
    # Draw the precision, then convert it to a standard deviation.
    precision = np.random.gamma(shape, 1 / rate)  # NumPy expects a scale of 1 / rate.
    theta[4] = 1 / sqrt(precision)
    theta[3] = np.random.normal(n * mean / (2 + n), theta[4] / sqrt(2 + n))

    for s in range(50):
        alpha = 0.7 + agreement_counts[s]
        beta = 0.3 + (n - agreement_counts[s])
        theta[5 + s] = beta_draw(alpha, beta)
        theta[55 + s] = beta_draw(alpha, beta)

    updated = np.ones(len(theta), np.bool_)
    updated[:2] = False  # Slice-sample the name intercept and precision.
    return updated
```

#### 6. Run four chains and check the hidden matches

```python
result = link(
    loglik=loglik,
    log_prior=log_prior,
    data=data,
    n_a=len(a),
    n_b=len(b),
    theta0=theta0,
    n_iter=4000,
    burn_in=2000,
    groups=groups,
    known_links=known,
    within_group_swaps=True,
    candidates=allowed,
    score_row=score_row,
    update_params=update_params,
    n_chains=4,
    n_threads=8,
    seed=1,
)
matches, probabilities = result.best_links()
correct, mean_true = result.report(truth, names_a, names_b)
```

With this seed the four chains recovered **40 of 40** hidden matches. The example uses the same initial values and within-company swaps as the quickstart. The [benchmark](#performance-and-benchmarks) uses the prototype’s starting values and disables those swaps for comparison with R.

### Write a likelihood and a prior

Suppose two files measure the same quantity, but one instrument has an unknown offset. For a matched pair, assume the difference A minus B is normally distributed with mean `theta[0]` and standard deviation 1. Give the offset a standard normal prior.

```python
import numpy as np
from numba import njit
from bblink import link
from bblink.distributions import normal_logpdf

@njit
def loglik(a_rows, b_rows, theta, data):
    a, b = data
    difference = a[a_rows[0]] - b[b_rows[0]]
    return normal_logpdf(difference, theta[0], 1.0)

@njit
def log_prior(theta):
    return normal_logpdf(theta[0], 0.0, 1.0)

a = np.array([10.4, 20.3, 70.5])
b = np.array([20.0, 10.0, 70.0, 12.0])
result = link(
    loglik, log_prior, data=(a, b), n_a=len(a), n_b=len(b),
    theta0=[0.0], n_iter=500, known_links=[-1, -1, 2],
    n_chains=2, seed=7,
)
```

**`loglik(a_rows, b_rows, theta, data) → float`** returns the natural log likelihood of one group. The two index arrays have the same length. Each `a_rows[k]` is paired with `b_rows[k]`. By default each A row is its own group, so both arrays have length one. For multiple signals, add their log likelihoods if you model them as conditionally independent.

**`log_prior(theta) → float`** returns the joint log prior density of the parameters, up to an additive constant. The sampler gives all feasible assignments equal prior weight. It adds the parameter log prior once to the sum of the group log likelihoods, including groups with known matches. Return `-np.inf` for an invalid parameter proposal so the sampler can reject it before evaluating the likelihood. For a model with no unknown parameters, pass `theta0=[]` and return `0.0` from the prior.

Decorate these functions and any optional callbacks with Numba's `@njit`. Use Numba-compatible code inside them. Treat inputs as read-only except where specified below. Scoring functions must be deterministic and safe to call concurrently. Return finite log scores or `-np.inf` for impossible outcomes. Each link update needs at least one finite score. Use `candidates` for hard exclusions so the sampler respects them when it initializes the links.

### Run the sampler

```text
link(loglik, log_prior, data, n_a, n_b, theta0, n_iter,
     groups=None, known_links=None, n_chains=1, seed=None,
     score_row=None, update_params=None, within_group_swaps=False,
     candidates=None, burn_in=None, *, n_threads=1)
```

Each **chain** starts with its own random assignment consistent with the known links and candidate lists. All chains start at `theta0`. Each iteration updates the links, then the parameters, and saves both in a `LinkResult`. The initial iterations you set aside before summarizing the draws are called **burn-in**.

| Argument | What to supply |
| --- | --- |
| `loglik`, `log_prior` | The two required functions above. |
| `data` | A tuple of NumPy arrays for the model, such as two columns `(a, b)` or a single comparison matrix `(scores,)`. |
| `n_a`, `n_b` | Row counts after making any copies in A. They must satisfy `1 <= n_a <= n_b`. |
| `theta0` | A one-dimensional array of finite starting values with a finite log prior. Its order defines the meaning of each entry in `theta`. |
| `n_iter` | Positive number of iterations per chain, including burn-in. |
| `groups` | One integer label per A row. Equal labels tell the sampler to score those rows together. |
| `known_links` | One integer per A row. Use the fixed B index for a known match and `-1` for an unknown match. Fixed indices must be distinct. By default all links are unknown. |
| `n_chains` | Positive number of independent chains. |
| `seed` | A nonnegative integer for reproducible draws, including NumPy draws in `update_params`. Omit for a fresh seed. |
| `score_row`, `update_params` | Optional functions for scoring several candidates at once or drawing parameters yourself. |
| `within_group_swaps` | Set to `True` to try additional exchanges between unfixed rows in the same group. |
| `candidates` | One list of allowed B indices per A row. By default all pairs consistent with the known matches are allowed. |
| `burn_in` | Initial draws to skip per chain in summaries. Defaults to `n_iter // 5`. Choose `0 <= burn_in < n_iter`. Setting it to zero disables tuning of the slice sampler. |
| `n_threads` | Positive thread budget shared across chains and scoring within chains. Pass by keyword. Changing the thread count preserves the draws for a fixed seed. |

For example, `n_chains=4, n_threads=8` runs four chains with up to two threads each. If there are fewer threads than chains, the remaining chains wait their turn. With one chain, increasing `n_threads` lets the sampler divide expensive scoring work across threads.

### Read the results

Use `best_links()` to predict matches with or without labeled data. Use `report()` to evaluate those predictions when you have a separate answer key. Both summarize the same saved draws.

In the offset example, `known_links=[-1, -1, 2]` fixes only the third row during fitting. When evaluating, `truth=[1, 0, -1]` checks the first two rows and skips the third. Counting the fixed row would give the model credit for an answer it was given.

```python
matches, probabilities = result.best_links()
offsets = result.theta[:, result.burn_in:, 0]
print(matches, probabilities)
print(offsets.mean(), np.quantile(offsets, [0.025, 0.975]))

# Evaluate the two unknown links. Exclude the link fixed during fitting.
truth = [1, 0, -1]
correct, mean_true = result.report(truth, a, b)
```

**`result.best_links(burn_in=None) → (matches, probabilities)`** pools the retained draws across chains. For each A row `i`, `matches[i]` is the most frequent B partner and `probabilities[i]` is the fraction of draws that chose it. Ties go to the first partner observed in chain order, then draw order.

In the offset example, A row 0 matched B row 1 in 635 of 800 retained draws (79.4%). The fixed match for A row 2 appears in every draw.

These are **row-by-row summaries**. Two A rows can have the same most frequent partner. To see a complete assignment that obeys all constraints, use one draw, such as `result.links[0, -1]`.

**`result.report(truth, values_a, values_b, burn_in=None) → (correct, mean_true)`** prints the predicted and true B indices and the fraction of draws choosing each. Supply one true B index per A row, using `-1` to skip rows, and one display label per row of each file. Include at least one row to evaluate. The return values are the number of correct predictions and the average fraction of draws choosing the true partner across evaluated rows.

| `LinkResult` attribute | Contents |
| --- | --- |
| `links` | Integer array of shape `(n_chains, n_iter, n_a)`. Entry `[c, i, a]` is the B partner of A row `a` in draw `i` of chain `c`. |
| `theta` | Float array of shape `(n_chains, n_iter, len(theta0))`. Entry `[c, i]` gives the parameters for the same draw. |
| `burn_in` | Default number of initial draws to skip in each chain. |
| `tuning` | Smallest cutoff that excludes all iterations used to tune slice widths across all chains. Zero means no tuning occurred. |

Both arrays include burn-in. You can change the cutoff in either summary without rerunning the sampler. Both methods honor your cutoff and warn if it includes tuning draws. Leave at least one draw per chain. Before pooling results, compare link frequencies and parameter traces across chains to check for poor mixing.

### Match one record to several rows

Suppose a company reports 30 employees across two establishments. Create two A rows with the same group label and repeat the company total. Compare that total **once** with the sum of the two proposed B counts. Here the measurement error has a fixed standard deviation of one employee.

```python
@njit
def company_loglik(a_rows, b_rows, theta, data):
    totals, counts = data
    return normal_logpdf(totals[a_rows[0]], counts[b_rows].sum(), 1.0)

@njit
def fixed_prior(theta):
    return 0.0

totals = np.array([30.0, 30.0])
counts = np.array([20.0, 10.0, 50.0])
companies = link(
    company_loglik, fixed_prior, (totals, counts), n_a=2, n_b=3,
    theta0=[], n_iter=500, groups=[7, 7], seed=7,
)
pairs = np.sort(companies.links[:, companies.burn_in:, :2], axis=-1)
print(np.all(pairs == [0, 1], axis=-1).mean())
```

The last line estimates the probability that B rows 0 and 1 belong to the company, in either order. The total alone cannot distinguish which copy gets which establishment. If the copies also carry individual names, score each name against its own partner and add the company term once. With `within_group_swaps=True`, the sampler can exchange the two partners while preserving the total.

### Restrict the possible matches

For example, `candidates=[[1, 3], [0], [2]]` allows A row 0 to match B row 1 or 3, row 1 to match B row 0, and row 2 to match B row 2. Each list must be nonempty and include any fixed partner for that row. Repeated indices count once. If the lists and known links leave no way to assign distinct B rows to all A rows, `link` raises `ValueError`.

Some restrictions leave no free partner and no legal pair swap. The sampler can also rotate partners among several rows in a cycle, provided every new match is allowed.

**An excluded pair has zero posterior probability.** Before restricting a large run, check how often your rule retains the true partner on labeled examples.

**`trigram_candidates(values_a, values_b, top_k=10, *, known_links=None, groups=None) → list[list[int]]`** builds candidate lists from text. Pass one string per row. The function lowercases text, collapses whitespace and ranks eligible B rows by the Dice similarity of their sets of overlapping three-character strings.

```python
from bblink.preprocessing import trigram_candidates

allowed = trigram_candidates(["Bank", "School"], ["SCHOOL", "Bank", "BANK"], top_k=1)
print(allowed)  # [[1, 2], [0]]
```

The helper keeps ties at the cutoff. If fewer than `top_k` eligible rows have positive similarity, it keeps all eligible rows. Fixed partners are reserved, and unknown rows in the same group share the union of their lists. Choose a positive integer for `top_k`. The returned lists are sorted by B index. Pass them as `candidates=allowed` to `link` with the same `known_links` and `groups`.

### Supply optional model functions

By default, the sampler scores each candidate separately with `loglik` and updates each parameter by univariate slice sampling. You can replace either step independently.

**`score_row(a_rows, b_rows, pos, candidates, theta, data, out) → None`** scores a batch of possible partners for `a_rows[pos]`. For each `k`, write the full group log likelihood to `out[k]` as if `b_rows[pos]` had been replaced by `candidates[k]`. Only modify `out`. Each score must agree with `loglik` for that assignment. The sampler may split candidates across threads, so each score must be independent of batch size and order. When the files have equal sizes, the sampler uses `loglik` for exchanges and skips `score_row`.

For the company model, sum the employee counts of the other establishments once per batch.

```python
@njit
def score_row(a_rows, b_rows, pos, candidates, theta, data, out):
    totals, counts = data
    other = counts[b_rows].sum() - counts[b_rows[pos]]
    total = totals[a_rows[0]]
    for k, b_index in enumerate(candidates):
        out[k] = normal_logpdf(total, other + counts[b_index], 1.0)
```

**`update_params(theta, links, groups, data) → boolean array`** runs once per iteration after the link updates. Sample from the conditional distribution implied by your model. Update `theta` in place and return a Boolean vector of the same length, with `True` for each entry you updated. The sampler then slice-samples every entry marked `False`. Here `links[a]` is the current B partner and `groups[a]` is the group index, renumbered consecutively from zero.

For the offset example, the conditional distribution of the offset is normal. With `n` matched pairs, its variance is `1 / (n + 1)` and its mean is the sum of the differences divided by `n + 1`. The extra one comes from the standard normal prior.

```python
@njit
def update_params(theta, links, groups, data):
    a, b = data
    variance = 1.0 / (len(links) + 1)
    mean = (a - b[links]).sum() * variance
    theta[0] = np.random.normal(mean, np.sqrt(variance))
    return np.array([True])
```

Pass `score_row=score_row` to the company example or `update_params=update_params` to the offset example. For a model that uses both, see [the ONS model](https://github.com/Fariznt/bblink/blob/main/examples/gov_orgs_ons_model.py).

### Prepare model inputs

Import these functions from `bblink.preprocessing` and call them before fitting. The encoders return one array per file. The comparison functions return a dense matrix of shape `(n_a, n_b)`, indexed by `[a, b]`. A candidate restriction in `link` does not reduce the size of these matrices.

| Function | Inputs and return value |
| --- | --- |
| `encode_categories(values_a, values_b)` | One hashable label per row. Returns integer codes shared across files in order of first appearance. Missing labels get `-1`. Check both codes are nonnegative before testing agreement or indexing. An empty string is a valid label. |
| `encode_sets(values_a, values_b)` | One collection of sortable labels per row. Returns dense Boolean membership matrices with columns in the sorted union of labels. Repeats count once. Use an empty collection for known absence. Missing collections and labels are invalid. |
| `haversine_distance(coords_a, coords_b)` | One `(latitude, longitude)` pair per row in degrees. Returns great-circle distances in kilometers. A missing coordinate yields `NaN` for every pair involving that row. Handle these values before returning a log score. |
| `edit_similarity(values_a, values_b)` | Returns one minus the optimal string alignment distance divided by the longer length. Insertions, deletions, substitutions and adjacent swaps each cost one edit. |
| `jaro_winkler_similarity(values_a, values_b)` | Returns Jaro scores with a bonus for up to four matching initial characters when the score exceeds 0.7. |
| `token_set_similarity(values_a, values_b)` | Splits on punctuation and whitespace and ignores word order and repetition. A nonempty set of words scores 1 against any set containing it. Text without letters or digits scores 0. |

The three text comparisons take one string per row, preserve case and return scores from 0 to 1. An empty string scores zero against any string. Spaces and punctuation count in the two whole-string comparisons.

### Evaluate log probabilities and densities

Import these functions from `bblink.distributions`. Each returns one natural log probability (`logpmf`) or log density (`logpdf`), including the normalizing constant. You can call them directly from an `@njit` likelihood or prior. Use finite parameters and reject invalid proposals in `log_prior` before calling a helper. Probability vectors must be nonnegative and sum to one.

| Function | What it scores |
| --- | --- |
| `bernoulli_logpmf(event, p)` | A Boolean outcome with probability `p` of being true. |
| `binomial_logpmf(k, n, p)` | Exactly `k` successes in `n` independent trials with success probability `p`. |
| `categorical_logpmf(k, probs)` | A single zero-based level `k` with probability `probs[k]`. |
| `multinomial_logpmf(counts, probs)` | Counts from independent trials, one count per level in the same order as `probs`. |
| `poisson_logpmf(k, rate)` | A count `k` with nonnegative expected count `rate`. |
| `normal_logpdf(x, mean, sd)` | A measurement `x` with mean `mean` and positive standard deviation `sd`. |
| `beta_logpdf(x, alpha, beta)` | A score in [0, 1] with two positive shape parameters. The density can be infinite at either endpoint. |
| `zero_one_inflated_beta_logpdf(x, alpha, beta, p_zero, p_one)` | Exact zeros and ones with probabilities `p_zero` and `p_one`, and a beta density for the remaining mass. The two probabilities must sum to at most one. |
| `dirichlet_logpdf(x, alpha)` | A vector of at least two strictly positive probabilities with one positive concentration per entry. |
| `gamma_logpdf(x, shape, rate)` | A nonnegative value with positive shape and rate. The mean is `shape / rate`. The density is infinite at zero when `shape < 1`. |
| `inverse_gamma_logpdf(x, shape, scale)` | A positive value with positive shape and scale. Its reciprocal has a gamma distribution with the same shape and rate equal to `scale`. |


## Building from source

For development, clone the repository and run `python -m pip install -e .` from its root in a virtual environment. This builds the sampler in place. Use GCC with OpenMP on Linux or Visual Studio C++ Build Tools on Windows. On macOS, install the Xcode command line tools and run `brew install libomp`, then `OPENMP_PREFIX="$(brew --prefix libomp)" python -m pip install -e .`.

See the [test instructions](https://github.com/Fariznt/bblink/blob/main/tests/README.md) for the unit, integration and reference suites.
