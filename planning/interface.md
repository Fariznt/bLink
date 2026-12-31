# Matching engine interface

The engine links every A row to exactly one B row, and no B row to more than one A row.

- One-to-one matching: leave `groups=None`. `loglik` then scores a single pair, `a_rows[0]` with `b_rows[0]`.
- One-to-many matching: copy the A record once per expected match and give the copies the same label in `groups`. `loglik` then receives all of that record's links together.

## Functions the user writes

`loglik` and `log_prior` are required. `score_row` and `update_params` are optional; the example supplies both, as the script already does the same work. All must be Numba-compiled (`@njit`), as must anything they call.

```python
@njit
def loglik(a_rows, b_rows, theta, data) -> float:
    # Log-likelihood of one A record's links.
    # a_rows: int array, the A rows that are copies of this record (length 1 if it has no copies)
    # b_rows: int array, same length; b_rows[k] is the B row linked to a_rows[k]
    # theta:  float array (n_params,), current parameter values
    # data:   the tuple given to link(), unchanged
    # Must not modify its arguments.
    # Used for the parameter step, and for the link step when score_row is omitted.

@njit
def score_row(a_rows, b_rows, pos, candidates, theta, data, out) -> None:
    # Score one batch of candidates for one A row. Concurrent calls can receive
    # different chunks. Each score must be identical to scoring the full list.
    # a_rows, b_rows: this record's rows and their current partners
    # pos:        index in a_rows of the row being updated
    # candidates: int array of B rows to score
    # out:        float array, same length; out[k] is the log-likelihood of this record
    #             with a_rows[pos] linked to candidates[k]
    # Work on the other rows of this record does not depend on the candidate and belongs before the loop.
    # Candidate order may change between calls. Always use the supplied B indices.
    # Must not modify its arguments other than out.
    # Omit to have the engine call loglik once per candidate instead.

@njit
def log_prior(theta) -> float:
    # Log prior density of theta, up to a constant.
    # Return -inf where theta is invalid; loglik is never called with such a theta.

@njit
def update_params(theta, links, groups, data) -> updated:
    # Optional hand updates for parameters that have a formula.
    # links:   int array (n_a,), current B row for each A row
    # groups:  int array (n_a,), group labels renumbered to 0 .. n_groups-1
    # updated: bool array (n_params,); True where this function set theta[i]
    # The engine then slice-samples every parameter left False.
    # Omit to have the engine slice-sample every parameter.
```

## The `link` call

```python
result = link(
    loglik, log_prior,
    data,              # tuple of NumPy arrays; the engine never looks inside
    n_a, n_b,          # row counts of A and B; n_b >= n_a
    theta0,            # float array (n_params,): starting parameter values, valid under log_prior
    n_iter,            # rounds per chain, including burn-in. Each round updates links, then parameters.
    groups=None,       # int array (n_a,): A rows with the same label are copies of one record. None: no copies
    known_links=None,  # int array (n_a,): B row for A rows whose link is known and stays fixed, -1 elsewhere. None: none known
    n_chains=1,        # independent chains, each from its own random starting links
    seed=None,
    score_row=None,    # optional; see above. None: score with loglik once per candidate
    update_params=None,# optional; see above. None: slice-sample every parameter
    within_group_swaps=False,
    candidates=None,   # optional list of allowed B indices for each A row (for optimization/quicker run)
    burn_in=n_iter // 2,  # skip the first half in this example. The default is n_iter // 5.
    n_threads=1,       # keyword-only. Total budget for concurrent chains and scoring within each chain.
)

result.links   # int array (n_chains, n_iter, n_a): B row linked to each A row after each iteration
result.theta   # float array (n_chains, n_iter, n_params)

result.burn_in # number of initial rounds each summary skips per chain by default
result.tuning  # smallest burn_in that skips the search range adjustments in every chain (0 if none)
b_rows, prob = result.best_links()
# b_rows: the most frequent B partner for each A row in the remaining rounds
# prob:   how often that partner was chosen, as a fraction of those rounds
```

During burn-in, the engine can adjust the starting search range for each parameter to save time. Set `burn_in=0` in `link()` to turn this off. All rounds remain in `result.links` and `result.theta`.

You can try a different `burn_in` in `report()` or `best_links()` without rerunning the sampler. Both use your choice and warn if it includes rounds when any chain was still adjusting.

## Candidate restriction

For example, `candidates=[[1, 3], [0], [2, 3]]` allows A0 to match B1 or B3, A1 to match B0 and A2 to match B2 or B3. Supply one nonempty sequence of zero-based B indices per A row. Repeats count once. Include each fixed partner in its own list. The engine reserves known links first, then searches for a complete assignment using augmenting paths. It raises `ValueError` if no assignment exists.

The engine stores the lists as a flat array plus row offsets. These constraints apply to initialization, scoring, exchanges and saved draws. Removing an edge gives it zero posterior probability. Check how often the rule keeps the true partner on examples where you know the answer.

For names, the optional pure Python helper ranks candidates by Dice similarity of sets of three-character substrings. It keeps ties and shares lists among unknown copies when given `groups`. If fewer than ten candidates overlap, the default retains all eligible B rows for that record.

```python
from linkage.preprocessing import trigram_candidates

allowed = trigram_candidates(names_a, names_b, top_k=10,
                             known_links=known, groups=groups)
result = link(loglik, log_prior, data, len(names_a), len(names_b), theta0,
              n_iter=1000, candidates=allowed, known_links=known, groups=groups)
```

## What happens in one round

1. **Link step.** With spare B rows the sampler scores the current partner and all free eligible partners for each unknown row. It calls `loglik` once per candidate or `score_row` once per batch. Serial scoring uses one batch per row. Threads may score contiguous subsets concurrently before a single draw in the original order. Draw probabilities are proportional to `exp(score)`. With equal sizes it proposes pair exchanges. Optional within-group swaps follow the ordinary moves.
2. **Restricted moves.** If every allowed partner for a row is taken, several rows may need to exchange partners together. With candidate lists, the engine tries one such exchange per round. Every row must still receive a partner from its own list.
3. **Parameter step.** If supplied, `update_params` runs once per chain at the start of this step. The engine updates each remaining parameter in turn, holding the links and other parameters fixed. For each proposal it checks `log_prior` first. If the proposal is in support, threads may call `loglik` concurrently for different groups, including known links. The engine adds their scores to the prior in the original order.

## Usage: the checkAlgoMult.r model (one-to-many)

```python
from math import exp, inf, lgamma, log, pi
import numpy as np
from numba import njit

# theta: [0] logit of the name-similarity mean   [1] name-similarity precision
#        [2] P(exact-name flag = 1)              [3], [4] mean and sd of log(A total / linked B total)
#        [5:55] per-state agreement probability, zero channel   [55:105] same, nonzero channel

@njit
def loglik(a_rows, b_rows, theta, data):
    dist, equal, tot_a, tot_b, nz_a, nz_b = data
    mu = 1.0 / (1.0 + exp(-theta[0]))
    phi, p_exact, mu_emp, sd_emp = theta[1], theta[2], theta[3], theta[4]
    n_states = nz_a.shape[1]

    ll = 0.0
    linked_total = 0.0
    for k in range(len(a_rows)):                 # per-pair terms: name similarity, exact-name flag
        a, b = a_rows[k], b_rows[k]
        x = dist[a, b]
        ll += (lgamma(phi) - lgamma(mu * phi) - lgamma((1 - mu) * phi)
               + (mu * phi - 1) * log(x) + ((1 - mu) * phi - 1) * log(1 - x))
        ll += log(p_exact) if equal[a, b] == 1 else log(1 - p_exact)
        linked_total += tot_b[b]

    a0 = a_rows[0]                               # company-level data is identical on every copy
    z = (log(tot_a[a0]) - log(max(linked_total, 1e-8)) - mu_emp) / sd_emp
    ll += -0.5 * log(2 * pi) - log(sd_emp) - 0.5 * z * z

    for s in range(n_states):                    # state pattern: OR over linked B rows vs the company's flag
        any_nz = 0
        for k in range(len(b_rows)):
            if nz_b[b_rows[k], s] != 0:
                any_nz = 1
        if any_nz == nz_a[a0, s]:                # both channels score the same agreement, as the script does
            ll += log(theta[5 + s]) + log(theta[5 + n_states + s])
        else:
            ll += log(1 - theta[5 + s]) + log(1 - theta[5 + n_states + s])
    return ll

@njit
def log_prior(theta):
    phi, p_exact, mu_emp, sd_emp = theta[1], theta[2], theta[3], theta[4]
    if phi <= 0 or sd_emp <= 0 or not (0 < p_exact < 1):
        return -inf
    lp = -0.5 * ((theta[0] - 1.3) / 0.5) ** 2                   # script's prior_int
    lp += -0.5 * ((phi - 4.7) / 0.5) ** 2                       # script's prior_phi
    lp += -3 * log(sd_emp) - (50 + mu_emp ** 2) / sd_emp ** 2   # script's n_0=2, v_0=1, m_0=0, s2_0=100
    for i in range(5, len(theta)):                              # script's Beta(0.7, 0.3) per state
        p = theta[i]
        if not (0 < p < 1):
            return -inf
        lp += -0.3 * log(p) - 0.7 * log(1 - p)
    return lp

@njit
def score_row(a_rows, b_rows, pos, candidates, theta, data, out):
    dist, equal, tot_a, tot_b, nz_a, nz_b = data
    mu = 1.0 / (1.0 + exp(-theta[0]))
    phi, p_exact, mu_emp, sd_emp = theta[1], theta[2], theta[3], theta[4]
    n_states = nz_a.shape[1]
    j = a_rows[pos]

    sib_ll = 0.0                                 # the other rows' pair terms do not depend on the candidate
    sib_total = 0.0
    sib_nz = np.zeros(n_states, np.int64)
    for k in range(len(a_rows)):
        if k == pos:
            continue
        a, b = a_rows[k], b_rows[k]
        x = dist[a, b]
        sib_ll += (lgamma(phi) - lgamma(mu * phi) - lgamma((1 - mu) * phi)
                   + (mu * phi - 1) * log(x) + ((1 - mu) * phi - 1) * log(1 - x))
        sib_ll += log(p_exact) if equal[a, b] == 1 else log(1 - p_exact)
        sib_total += tot_b[b]
        for s in range(n_states):
            if nz_b[b, s] != 0:
                sib_nz[s] = 1

    for k in range(len(candidates)):
        b = candidates[k]
        x = dist[j, b]
        ll = sib_ll + (lgamma(phi) - lgamma(mu * phi) - lgamma((1 - mu) * phi)
                       + (mu * phi - 1) * log(x) + ((1 - mu) * phi - 1) * log(1 - x))
        ll += log(p_exact) if equal[j, b] == 1 else log(1 - p_exact)
        z = (log(tot_a[j]) - log(max(sib_total + tot_b[b], 1e-8)) - mu_emp) / sd_emp
        ll += -0.5 * log(2 * pi) - log(sd_emp) - 0.5 * z * z
        for s in range(n_states):
            any_nz = 1 if (sib_nz[s] != 0 or nz_b[b, s] != 0) else 0
            if any_nz == nz_a[j, s]:
                ll += log(theta[5 + s]) + log(theta[5 + n_states + s])
            else:
                ll += log(1 - theta[5 + s]) + log(1 - theta[5 + n_states + s])
        out[k] = ll

@njit
def update_params(theta, links, groups, data):
    dist, equal, tot_a, tot_b, nz_a, nz_b = data
    n_a = len(links)
    n_g = int(groups.max()) + 1
    n_states = nz_a.shape[1]
    updated = np.zeros(len(theta), np.bool_)

    n_eq = 0.0                                   # exact-name probability, script's rbeta update
    for a in range(n_a):
        n_eq += equal[a, links[a]]
    theta[2] = np.random.beta(1 + n_eq, 1 + n_a - n_eq)
    updated[2] = True

    diffs = np.empty(n_g)                        # one log employment residual and one state pattern per group
    agree = np.zeros(n_states)
    for g in range(n_g):
        tot = 0.0
        a0 = -1
        any_nz = np.zeros(n_states, np.int64)
        for a in range(n_a):
            if groups[a] != g:
                continue
            if a0 < 0:
                a0 = a
            tot += tot_b[links[a]]
            for s in range(n_states):
                if nz_b[links[a], s] != 0:
                    any_nz[s] = 1
        diffs[g] = log(tot_a[a0]) - log(max(tot, 1e-8))
        for s in range(n_states):
            if any_nz[s] == nz_a[a0, s]:
                agree[s] += 1

    m = diffs.mean()
    v = 0.0
    for g in range(n_g):
        v += (diffs[g] - m) ** 2
    v = v / (n_g - 1)
    n_n = 2 + n_g
    m_n = n_g * m / n_n
    v_n = 1 + n_g
    s2_n = ((n_g - 1) * v + 100 + 2 * n_g * m * m / n_n) / v_n
    theta[4] = 1.0 / np.sqrt(np.random.gamma(v_n / 2, 2.0 / (s2_n * v_n)))
    theta[3] = np.random.normal(m_n, theta[4] / np.sqrt(n_n))
    updated[3] = True
    updated[4] = True

    for s in range(n_states):                    # both channels use the same agreement count, as the script's flags do
        theta[5 + s] = np.random.beta(0.7 + agree[s], 0.3 + n_g - agree[s])
        theta[5 + n_states + s] = np.random.beta(0.7 + agree[s], 0.3 + n_g - agree[s])
        updated[5 + s] = True
        updated[5 + n_states + s] = True
    return updated                               # theta[0] and theta[1] stay False: the engine slice-samples them

data = (
    dist,    # (240, 1200) name similarity, clamped to [0.0001, 0.9999]      script: distMatrix
    equal,   # (240, 1200) 1 where similarity >= 0.9                         script: EqualMat
    tot_a,   # (240,) company total employment, same on every copy           script: FileA$numEmpTot
    tot_b,   # (1200,) establishment total employment                        script: FileB$numEmpTot
    nz_a,    # (240, 50) 1 where the company reports employment in the state script: FileAIsNZero
    nz_b,    # (1200, 50) same for B establishments                          script: FileBIsNZero
)
theta0 = np.concatenate([[1.3, 4.7, 0.2, 1.0, 1.0], np.full(100, 0.7)])
known = np.full(240, -1)
known[40:] = np.arange(1000, 1200)               # A rows 40..239 are the planted known links

n_iter = 4000
result = link(loglik, log_prior, data, n_a=240, n_b=1200, theta0=theta0, n_iter=n_iter,
              burn_in=n_iter // 2,
              groups=same_group, known_links=known, seed=1,
              score_row=score_row, update_params=update_params)   # same_group: script's sameGroup
b_rows, prob = result.best_links()
```
