/* One independent chain. All buffers and function pointers are borrowed
   from _bindings.py for the lifetime of run_chain. No Python API calls. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <numpy/random/bitgen.h>
#ifndef _OPENMP
#error "The linkage sampler requires a compiler with OpenMP enabled"
#endif
#include <omp.h>

int openmp_version(void) {
    return _OPENMP;
}

/* libnpyrandom's scalar distributions. Its full distributions.h also
   depends on the Python development headers, which ctypes doesn't need. */
extern double random_standard_exponential(bitgen_t *);
extern uint64_t random_bounded_uint64(bitgen_t *, uint64_t, uint64_t, uint64_t, bool);

#ifdef _WIN32
#include <windows.h>
static double now(void) {
    LARGE_INTEGER t, frequency;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / frequency.QuadPart;
}
#else
#include <time.h>
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
#endif

typedef int64_t Index;
typedef const char *Error;
#define CHECK(call) do { Error err = (call); if (err) return err; } while (0)

/* Numba treats global arrays as constants. Give each calling thread its own
   last (alpha, beta, log normalizer) instead. Zero shapes cannot be hits. */
double *beta_cache(void) {
#ifdef _MSC_VER
    static __declspec(thread) double entry[3];
#else
    static _Thread_local double entry[3];
#endif
    return entry;
}

typedef struct {
    double links, parameters, prefix;
    Index prefix_length, parallel_rows, peak_workers, parallel_densities, group_workers;
} Timers;

typedef struct {
    double width;
    Index expansions, contractions, balanced;
} SliceState;

typedef struct {
    Index na, nb, niter, p, ngroups, nunknown, nswaps;
    Index *groups, *rows, *offsets, *positions, *unknown, *swap_rows, *swap_offsets;
    Index *links, *partners, *candidates, *link_draws;
    double *theta, *scores, *theta_draws;
    uint8_t *available, *updated;
    bitgen_t *rng;
    void **data;
    int (*loglik)(Index *, Index *, Index, double *, Index, void **, double *);
    int (*prior)(double *, Index, double *);
    int (*batch)(Index *, Index *, Index, Index, Index *, Index,
                 double *, Index, void **, double *);
    int (*update)(double *, Index, Index *, Index *, Index, void **, uint8_t *);
    Index *edges, *edge_offsets, *owner, *path;
    uint8_t *seen;
    SliceState *slices;
    Index tune, tuned;
    Timers *timers;
    Index *scratch;
    Index min_candidates_per_worker;
    int candidate_workers, group_workers;
    double *group_scores;
} Chain;

int chain_size(void) {
    return (int)sizeof(Chain);
}

static double uniform(Chain *c) {
    return c->rng->next_double(c->rng->state);
}

/* Match Generator.integers(stop), including its handling of stop == 1. */
static Index integer(Chain *c, Index stop) {
    return (Index)random_bounded_uint64(c->rng, 0, stop - 1, 0, false);
}

/* Convert log weights to cumulative weights in place. */
static Error draw(Chain *c, double *scores, Index count, Index *winner) {
    double peak = -INFINITY;
    for (Index i = 0; i < count; ++i) {
        if (isnan(scores[i]) || scores[i] == INFINITY)
            return "Candidate scores must be finite or -inf with at least one finite score";
        if (scores[i] > peak) peak = scores[i];
    }
    if (!isfinite(peak))
        return "Candidate scores must be finite or -inf with at least one finite score";

    double total = 0;
    for (Index i = 0; i < count; ++i) {
        total += exp(scores[i] - peak);
        scores[i] = total;
    }
    double target = uniform(c) * total;
    Index lo = 0, hi = count - 1;
    while (lo < hi) {
        Index mid = lo + (hi - lo) / 2;
        if (scores[mid] <= target) lo = mid + 1;
        else hi = mid;
    }
    *winner = lo;
    return NULL;
}

/* The same offsets index both A rows and their current partners. */
static void gather(Chain *c, Index group) {
    for (Index k = c->offsets[group]; k < c->offsets[group + 1]; ++k)
        c->partners[k] = c->links[c->rows[k]];
}

static Error likelihood(Chain *c, Index group, double *out) {
    Index start = c->offsets[group], n = c->offsets[group + 1] - start;
    if (!c->loglik(c->rows + start, c->partners + start, n, c->theta, c->p, c->data, out))
        return "loglik raised an exception";
    return NULL;
}

/* One contiguous slice of a row. The batch callback only reads partners.
   Scalar scoring substitutes each candidate in a private partner vector. */
static int score_chunk(Chain *c, Index start, Index n, Index pos, Index *partners,
                       Index first, Index end) {
    if (c->batch) {
        for (Index k = first; k < end; ++k) c->scores[k] = NAN;
        return c->batch(c->rows + start, partners, n, pos, c->candidates + first,
                        end - first, c->theta, c->p, c->data, c->scores + first);
    }
    for (Index k = first; k < end; ++k) {
        partners[pos] = c->candidates[k];
        if (!c->loglik(c->rows + start, partners, n, c->theta, c->p, c->data, c->scores + k))
            return 0;
    }
    return 1;
}

static Error score_candidates(Chain *c, Index start, Index n, Index pos, Index count) {
    Index *partners = c->partners + start;
    int failed = 0;
    /* Eligibility can change after every draw. Size the team for this row. */
    if (c->candidate_workers > 1 && count >= 2 * c->min_candidates_per_worker) {
        Index limit = count / c->min_candidates_per_worker;
        int requested = limit < c->candidate_workers ? (int)limit : c->candidate_workers;
        int actual = 0;
        #pragma omp parallel num_threads(requested) reduction(|:failed)
        {
            int id = omp_get_thread_num(), team = omp_get_num_threads();
            if (id == 0) actual = team;
            if (team == requested) {
                Index width = count / team, extra = count % team;
                Index first = id * width + (id < extra ? id : extra);
                Index end = first + width + (id < extra);
                Index *local = partners;
                if (!c->batch) {
                    local = c->scratch + id * n;
                    memcpy(local, partners, n * sizeof(Index));
                }
                failed |= !score_chunk(c, start, n, pos, local, first, end);
            }
        }
        if (actual != requested)
            return "OpenMP could not supply the requested candidate threads. Check OMP_THREAD_LIMIT and OMP_DYNAMIC.";
        if (c->timers) {
            c->timers->parallel_rows++;
            if (actual > c->timers->peak_workers) c->timers->peak_workers = actual;
        }
    } else {
        failed = !score_chunk(c, start, n, pos, partners, 0, count);
    }
    /* All chunks call the same function. Report failure only after joining. */
    if (failed) return c->batch ? "score_row raised an exception" : "loglik raised an exception";
    return NULL;
}

static Error sweep(Chain *c) {
    for (Index i = 0; i < c->nunknown; ++i) {
        Index a = c->unknown[i], g = c->groups[a], pos = c->positions[a];
        Index start = c->offsets[g], n = c->offsets[g + 1] - start;
        Index old = c->links[a], count = 0;
        if (c->edges) {
            c->owner[old] = -1;
            for (Index j = c->edge_offsets[a]; j < c->edge_offsets[a+1]; ++j) {
                Index b = c->edges[j];
                if (c->owner[b] < 0) c->candidates[count++] = b;
            }
        } else {
            /* Maintain a permanent prefix of free partners and one extra
               slot so the row can keep its current partner. */
            count = c->nb - c->na + 1;
            c->candidates[count - 1] = old;
        }

        gather(c, g);
        CHECK(score_candidates(c, start, n, pos, count));
        Index k;
        CHECK(draw(c, c->scores, count, &k));
        c->links[a] = c->candidates[k];
        if (c->edges) c->owner[c->links[a]] = a;
        else c->candidates[k] = old;
    }
    return NULL;
}

static Error affected_score(Chain *c, Index g, Index h, double *score) {
    gather(c, g);
    CHECK(likelihood(c, g, score));
    if (g != h) {
        double other;
        gather(c, h);
        CHECK(likelihood(c, h, &other));
        *score += other;
    }
    return NULL;
}

static bool allowed(Chain *c, Index a, Index b) {
    Index lo = c->edge_offsets[a], hi = c->edge_offsets[a+1];
    while (lo < hi) {
        Index mid = lo + (hi - lo) / 2;
        if (c->edges[mid] == b) return true;
        if (c->edges[mid] < b) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

static void exchange(Chain *c, Index a, Index b) {
    Index tmp = c->links[a];
    c->links[a] = c->links[b];
    c->links[b] = tmp;
    if (c->edges) {
        c->owner[c->links[a]] = a;
        c->owner[c->links[b]] = b;
    }
}

static Error swaps(Chain *c, Index *rows, Index n) {
    for (Index i = 0; i < n; ++i) {
        Index j = (i + 1 + integer(c, n - 1)) % n;
        Index a = rows[i], b = rows[j], g = c->groups[a], h = c->groups[b];
        if (c->edges && (!allowed(c, a, c->links[b]) || !allowed(c, b, c->links[a])))
            continue;
        double scores[2];
        CHECK(affected_score(c, g, h, &scores[0]));
        exchange(c, a, b);
        CHECK(affected_score(c, g, h, &scores[1]));
        Index choice;
        CHECK(draw(c, scores, 2, &choice));
        if (!choice) exchange(c, a, b);
    }
    return NULL;
}

static Error path_score(Chain *c, Index n, double *score) {
    *score = 0;
    for (Index i = 0; i < n; ++i) {
        Index g = c->groups[c->path[i]];
        if (c->seen[g]) continue;
        c->seen[g] = 1;
        double term;
        gather(c, g);
        CHECK(likelihood(c, g, &term));
        *score += term;
    }
    for (Index i = 0; i < n; ++i) c->seen[c->groups[c->path[i]]] = 0;
    return NULL;
}

/* A restricted component can have no free partners and no legal pair swaps.
   Follow uniformly chosen alternative edges to their owners. A closed cycle
   and its reverse have the same proposal probability (same root and same
   product of 1/(degree - 1)). Never score a partially rotated group. */
static Error cycle(Chain *c) {
    Index root = c->unknown[integer(c, c->nunknown)], a = root, n = 0;
    while (a >= 0 && !c->seen[a]) {
        c->seen[a] = 1;
        c->path[n++] = a;
        Index start = c->edge_offsets[a], degree = c->edge_offsets[a+1] - start;
        if (degree < 2) break;
        Index b;
        do { b = c->edges[start + integer(c, degree)]; } while (b == c->links[a]);
        a = c->owner[b];
    }
    for (Index i = 0; i < n; ++i) c->seen[c->path[i]] = 0;
    if (a != root || n < 2) return NULL;
    double scores[2];
    CHECK(path_score(c, n, &scores[0]));
    for (Index i = 1; i < n; ++i) exchange(c, c->path[i-1], c->path[i]);
    CHECK(path_score(c, n, &scores[1]));
    Index choice;
    CHECK(draw(c, scores, 2, &choice));
    if (!choice)
        for (Index i = n-1; i > 0; --i) exchange(c, c->path[i-1], c->path[i]);
    return NULL;
}

static Error prior(Chain *c, double *out) {
    for (Index i = 0; i < c->p; ++i)
        if (!isfinite(c->theta[i])) return "theta must contain finite values";
    if (!c->prior(c->theta, c->p, out)) return "log_prior raised an exception";
    if (isnan(*out) || *out == INFINITY) return "log_prior must return a finite value or -inf";
    return NULL;
}

/* All groups use the same proposal and the partners gathered before slicing.
   Only the error flag can be reduced in arbitrary order. */
static Error score_groups(Chain *c, double *out) {
    int actual = 0, failed = 0;
    #pragma omp parallel num_threads(c->group_workers) reduction(|:failed)
    {
        int team = omp_get_num_threads();
        if (omp_get_thread_num() == 0) actual = team;
        if (team == c->group_workers) {
            Index g;  /* MSVC OpenMP requires a predeclared loop variable. */
            #pragma omp for schedule(static) nowait
            for (g = 0; g < c->ngroups; ++g)
                failed |= likelihood(c, g, &c->group_scores[g]) != NULL;
        }
    }
    if (actual != c->group_workers)
        return "OpenMP could not supply the requested group threads. Check OMP_THREAD_LIMIT and OMP_DYNAMIC.";
    if (failed) return "loglik raised an exception";
    if (c->timers) {
        c->timers->parallel_densities++;
        c->timers->group_workers = actual;
    }
    /* Start at the prior and add in serial order, preserving seeded draws. */
    for (Index g = 0; g < c->ngroups; ++g) *out += c->group_scores[g];
    return NULL;
}

static Error density(Chain *c, double *out) {
    CHECK(prior(c, out));
    if (*out == -INFINITY) return NULL;
    if (c->group_workers > 1) {
        CHECK(score_groups(c, out));
    } else {
        for (Index g = 0; g < c->ngroups; ++g) {
            double value;
            CHECK(likelihood(c, g, &value));
            *out += value;
        }
    }
    if (isnan(*out) || *out == INFINITY) return "The log posterior must be finite or -inf";
    return NULL;
}

/* Zeus-style expansion/contraction balance, accumulated per coordinate.
   Learn once early, then use longer windows to avoid reacting to every draw.
   A window with no expansions or contractions needs no correction. */
static void tune_width(SliceState *s, Index step, Index limit) {
    if (step != 2 && step % 20 != 0 && step != limit) return;
    Index total = s->expansions + s->contractions;
    double ratio = total ? (double)s->expansions / total : 0.5;
    if (ratio >= 0.45 && ratio <= 0.55) {
        s->balanced++;
    } else {
        /* Limit shrinkage even when all observations are contractions. */
        double next = s->width * fmax(0.25, 2.0 * ratio);
        if (next > 0 && isfinite(next)) s->width = next;
    }
    s->expansions = s->contractions = 0;
}

/* The width stays fixed for the entire draw, including both stepping-out
   loops. Retain the same random split of the 99-step budget. */
static Error slice(Chain *c, Index index, double *current, Index step) {
    double *x = c->theta + index, start = *x, value;
    if (!isfinite(*current)) return "Slice sampling needs a finite current log posterior";
    double height = *current - random_standard_exponential(c->rng);
    SliceState *s = &c->slices[index];
    double width = s->width;
    double left = start - width * uniform(c), right = left + width;
    Index expansions = 0, contractions = 0;
    Index steps = integer(c, 100);
    for (Index i = 0; i < steps; ++i) {
        *x = left;
        CHECK(density(c, &value));
        if (value <= height) break;
        left -= width;
        ++expansions;
    }
    for (Index i = 0; i < 99 - steps; ++i) {
        *x = right;
        CHECK(density(c, &value));
        if (value <= height) break;
        right += width;
        ++expansions;
    }
    for (;;) {
        *x = left + (right - left) * uniform(c);
        CHECK(density(c, &value));
        if (value >= height) {
            if (step <= c->tune && s->balanced < 5) {
                s->expansions += expansions;
                s->contractions += contractions;
                tune_width(s, step, c->tune);
                c->tuned = step;
            }
            *current = value;
            return NULL;
        }
        ++contractions;
        if (*x < start) left = *x;
        else right = *x;
    }
}

static Error parameters(Chain *c, Index step) {
    if (c->update) {
        int status = c->update(c->theta, c->p, c->links, c->groups, c->na, c->data, c->updated);
        if (!status) return "update_params raised an exception";
        if (status < 0) return "update_params must return a boolean mask matching theta";
        double value;
        CHECK(prior(c, &value));
        if (value == -INFINITY) return "update_params produced a theta outside the prior support";
    }
    /* Reuse only within this parameter sweep. Both links and custom
       updates may change the joint density before the next sweep. */
    double current = 0;
    bool ready = false;
    for (Index i = 0; i < c->p; ++i) {
        if (c->update && c->updated[i]) continue;
        if (!ready)
            for (Index g = 0; g < c->ngroups; ++g) gather(c, g);
        bool timed = c->timers && i < c->timers->prefix_length;
        double start = timed ? now() : 0;
        if (!ready) {
            CHECK(density(c, &current));
            ready = true;
        }
        CHECK(slice(c, i, &current, step));
        if (timed) c->timers->prefix += now() - start;
    }
    return NULL;
}

Error run_chain(Chain *c) {
    Timers *timers = c->timers;
    for (Index k = 0; k < c->p; ++k) c->slices[k].width = 1.0;
    if (!c->edges && c->na < c->nb && c->nunknown) {
        Index count = 0;
        for (Index b = 0; b < c->nb; ++b)
            if (c->available[b]) c->candidates[count++] = b;
    }
    for (Index i = 0; i < c->niter; ++i) {
        double start = timers ? now() : 0;
        if (c->na < c->nb) CHECK(sweep(c));
        if (c->edges && c->nunknown > 1) CHECK(cycle(c));
        for (Index k = 0; k < c->nswaps; ++k) {
            Index off = c->swap_offsets[k];
            CHECK(swaps(c, c->swap_rows + off, c->swap_offsets[k + 1] - off));
        }
        if (timers) {
            double after_links = now();
            timers->links += after_links - start;
            start = after_links;
        }
        CHECK(parameters(c, i+1));
        if (timers) timers->parameters += now() - start;
        memcpy(c->link_draws + i * c->na, c->links, c->na * sizeof(Index));
        memcpy(c->theta_draws + i * c->p, c->theta, c->p * sizeof(double));
    }
    return NULL;
}
