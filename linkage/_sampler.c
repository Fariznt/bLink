/* One independent chain. All buffers and function pointers are borrowed
   from _bindings.py for the lifetime of run_chain. No Python API calls. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <numpy/random/bitgen.h>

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

typedef struct {
    double links, parameters, prefix;
    Index prefix_length;
} Timers;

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
    Timers *timers;
} Chain;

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

static Error sweep(Chain *c) {
    for (Index i = 0; i < c->nunknown; ++i) {
        Index a = c->unknown[i], g = c->groups[a], pos = c->positions[a];
        Index start = c->offsets[g], n = c->offsets[g + 1] - start;
        c->available[c->links[a]] = 1;
        Index count = 0;
        for (Index b = 0; b < c->nb; ++b)
            if (c->available[b]) c->candidates[count++] = b;

        gather(c, g);
        if (c->batch) {
            for (Index k = 0; k < count; ++k) c->scores[k] = NAN;
            if (!c->batch(c->rows + start, c->partners + start, n, pos, c->candidates,
                          count, c->theta, c->p, c->data, c->scores))
                return "score_row raised an exception";
        } else {
            for (Index k = 0; k < count; ++k) {
                c->partners[start + pos] = c->candidates[k];
                CHECK(likelihood(c, g, &c->scores[k]));
            }
        }
        Index k;
        CHECK(draw(c, c->scores, count, &k));
        c->links[a] = c->candidates[k];
        c->available[c->links[a]] = 0;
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

static void exchange(Index *links, Index a, Index b) {
    Index tmp = links[a];
    links[a] = links[b];
    links[b] = tmp;
}

static Error swaps(Chain *c, Index *rows, Index n) {
    for (Index i = 0; i < n; ++i) {
        Index j = (i + 1 + integer(c, n - 1)) % n;
        Index a = rows[i], b = rows[j], g = c->groups[a], h = c->groups[b];
        double scores[2];
        CHECK(affected_score(c, g, h, &scores[0]));
        exchange(c->links, a, b);
        CHECK(affected_score(c, g, h, &scores[1]));
        Index choice;
        CHECK(draw(c, scores, 2, &choice));
        if (!choice) exchange(c->links, a, b);
    }
    return NULL;
}

static Error prior(Chain *c, double *out) {
    for (Index i = 0; i < c->p; ++i)
        if (!isfinite(c->theta[i])) return "theta must contain finite values";
    if (!c->prior(c->theta, c->p, out)) return "log_prior raised an exception";
    if (isnan(*out) || *out == INFINITY) return "log_prior must return a finite value or -inf";
    return NULL;
}

static Error density(Chain *c, double *out) {
    CHECK(prior(c, out));
    if (*out == -INFINITY) return NULL;
    for (Index g = 0; g < c->ngroups; ++g) {
        double value;
        CHECK(likelihood(c, g, &value));
        *out += value;
    }
    if (isnan(*out) || *out == INFINITY) return "The log posterior must be finite or -inf";
    return NULL;
}

/* Unit-width slice sampling with a shared budget of 99 stepping-out moves. */
static Error slice(Chain *c, Index index) {
    double *x = c->theta + index, start = *x, value;
    CHECK(density(c, &value));
    if (!isfinite(value)) return "Slice sampling needs a finite current log posterior";
    double height = value - random_standard_exponential(c->rng);
    double left = start - uniform(c), right = left + 1.0;
    Index steps = integer(c, 100);
    for (Index i = 0; i < steps; ++i) {
        *x = left;
        CHECK(density(c, &value));
        if (value <= height) break;
        left -= 1.0;
    }
    for (Index i = 0; i < 99 - steps; ++i) {
        *x = right;
        CHECK(density(c, &value));
        if (value <= height) break;
        right += 1.0;
    }
    for (;;) {
        *x = left + (right - left) * uniform(c);
        CHECK(density(c, &value));
        if (value >= height) return NULL;
        if (*x < start) left = *x;
        else right = *x;
    }
}

static Error parameters(Chain *c) {
    if (c->update) {
        int status = c->update(c->theta, c->p, c->links, c->groups, c->na, c->data, c->updated);
        if (!status) return "update_params raised an exception";
        if (status < 0) return "update_params must return a boolean mask matching theta";
        double value;
        CHECK(prior(c, &value));
        if (value == -INFINITY) return "update_params produced a theta outside the prior support";
    }
    /* Links are fixed for all density evaluations in this sweep. */
    bool ready = false;
    for (Index i = 0; i < c->p; ++i) {
        if (c->update && c->updated[i]) continue;
        if (!ready) {
            for (Index g = 0; g < c->ngroups; ++g) gather(c, g);
            ready = true;
        }
        bool timed = c->timers && i < c->timers->prefix_length;
        double start = timed ? now() : 0;
        CHECK(slice(c, i));
        if (timed) c->timers->prefix += now() - start;
    }
    return NULL;
}

Error run_chain(Chain *c) {
    Timers *timers = c->timers;
    for (Index i = 0; i < c->niter; ++i) {
        double start = timers ? now() : 0;
        if (c->na < c->nb) CHECK(sweep(c));
        for (Index k = 0; k < c->nswaps; ++k) {
            Index off = c->swap_offsets[k];
            CHECK(swaps(c, c->swap_rows + off, c->swap_offsets[k + 1] - off));
        }
        if (timers) {
            double after_links = now();
            timers->links += after_links - start;
            start = after_links;
        }
        CHECK(parameters(c));
        if (timers) timers->parameters += now() - start;
        memcpy(c->link_draws + i * c->na, c->links, c->na * sizeof(Index));
        memcpy(c->theta_draws + i * c->p, c->theta, c->p * sizeof(double));
    }
    return NULL;
}
