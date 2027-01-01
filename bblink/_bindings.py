"""Bind Python-owned arrays and compiled callbacks for one C call per chain."""

import ctypes as ct
from contextvars import ContextVar
from importlib.util import find_spec
from time import perf_counter

import numpy as np
from numba import config
from numba.core.registry import CPUDispatcher

from . import _callbacks, _candidates


class Timers(ct.Structure):
    """Accumulate phase times for one chain. ONS profiles time the first two parameters separately."""
    _fields_ = [
        ("link_sampling_s", ct.c_double), ("parameter_sampling_s", ct.c_double),
        ("prefix_s", ct.c_double), ("prefix_length", ct.c_int64),
        ("parallel_rows", ct.c_int64), ("peak_workers", ct.c_int64),
        ("parallel_densities", ct.c_int64), ("group_workers", ct.c_int64),
    ]


timers = ContextVar("timers", default=None)


class _SliceState(ct.Structure):
    _fields_ = [("width", ct.c_double), ("expansions", ct.c_int64),
                ("contractions", ct.c_int64), ("balanced", ct.c_int64)]


class _Chain(ct.Structure):
    """Field order matches Chain in _sampler.c. Pointers are borrowed."""
    _fields_ = [(key, ct.c_int64) for key in (
        "na", "nb", "niter", "p", "ngroups", "nunknown", "nswaps"
    )] + [(key, ct.c_void_p) for key in (
        "groups", "rows", "offsets", "positions", "unknown", "swap_rows", "swap_offsets",
        "links", "partners", "candidates", "link_draws", "theta", "scores", "theta_draws",
        "available", "updated", "rng", "data", "loglik", "prior", "batch", "update",
        "edges", "edge_offsets", "owner", "path", "seen",
    )] + [("slices", ct.POINTER(_SliceState)), ("tune", ct.c_int64),
          ("tuned", ct.c_int64), ("timers", ct.POINTER(Timers)),
          ("scratch", ct.c_void_p), ("min_candidates_per_worker", ct.c_int64),
          ("candidate_workers", ct.c_int), ("group_workers", ct.c_int), ("group_scores", ct.c_void_p)]


_spec = find_spec("._sampler", __package__)
if _spec is None:
    raise ImportError("Missing C sampler. Reinstall bblink or build the source checkout with pip install -e .")
# CDLL releases the GIL until run_chain returns, including during model calls.
_lib = ct.CDLL(_spec.origin)
try:
    if _lib.chain_size() != ct.sizeof(_Chain):
        raise ImportError("C sampler layout mismatch. Reinstall bblink or rebuild the source checkout.")
    OPENMP = _lib.openmp_version()
    if not OPENMP:
        raise ImportError("Rebuild the bblink sampler with OpenMP enabled.")
except AttributeError as exc:
    raise ImportError("Outdated C sampler. Reinstall bblink or rebuild the source checkout.") from exc

# Minimum chunk size when splitting a row. See profiling/candidate_cutoff.py.
MIN_CANDIDATES_PER_WORKER = 32
# Fixed for the chain, independent of link eligibility. See profiling/group_cutoff.py.
MIN_GROUPS_PER_WORKER = 12

beta_cache = _lib.beta_cache
beta_cache.argtypes = []
beta_cache.restype = ct.POINTER(ct.c_double)
_run = _lib.run_chain
_run.argtypes = [ct.POINTER(_Chain)]
_run.restype = ct.c_char_p


def validate_callbacks(loglik, log_prior, score_row, update_params):
    """Reject uncompiled functions before calling the prior or building wrappers."""
    if config.DISABLE_JIT:
        raise RuntimeError("The C sampler requires Numba JIT. Unset NUMBA_DISABLE_JIT.")
    for name, fn in (("loglik", loglik), ("log_prior", log_prior),
                     ("score_row", score_row), ("update_params", update_params)):
        if fn is None and name in ("score_row", "update_params"):
            continue
        if not isinstance(fn, CPUDispatcher):
            raise TypeError(f"{name} must be compiled with Numba's @njit")


def _pack(groups):
    """Store ragged row lists as one contiguous array plus group boundaries."""
    offsets = np.zeros(len(groups) + 1, dtype=np.int64)
    np.cumsum([len(group) for group in groups], out=offsets[1:])
    rows = np.concatenate(groups) if groups else np.empty(0, dtype=np.int64)
    return rows, offsets


class Sampler:
    """Keep all shared arrays and compiled functions alive across chain calls."""

    def __init__(self, ids, members, positions, unknown, swap_groups, data,
                 loglik, log_prior, score_row, update_params, allowed):
        self.groups = np.ascontiguousarray(ids, dtype=np.int64)
        self.positions = positions
        self.unknown = np.ascontiguousarray(unknown, dtype=np.int64)
        self.rows, self.offsets = _pack(members)
        self.swap_rows, self.swap_offsets = _pack(swap_groups)
        self.allowed = allowed
        if allowed is not None:
            self.edges, self.edge_offsets = _pack(allowed)
            self.max_degree = max(map(len, allowed))

        # carray expects aligned C-order storage. Keep ndim even for scalars.
        self.arrays = tuple(np.require(x, requirements=["C", "A"]) for x in data)
        layout = tuple((x.dtype, x.ndim) for x in self.arrays)
        self.shapes = tuple(np.asarray(x.shape, dtype=np.intp) for x in self.arrays)
        self.data = np.array([(x.ctypes.data, shape.ctypes.data)
                              for x, shape in zip(self.arrays, self.shapes)], dtype=np.uintp)
        self.loglik = _callbacks.likelihood(loglik, layout)
        self.prior = _callbacks.prior(log_prior)
        self.batch = _callbacks.batch(score_row, layout) if score_row is not None else None
        self.update = _callbacks.update(update_params, layout) if update_params is not None else None

    def run(self, fixed, n_b, theta0, rng, samples, parameters, tune, stats=None, workers=1):
        """Initialize one chain's private state and run the C sampler.

        Parameters
        ----------
        fixed : ndarray of int, shape (n_a,)
            Known B partners, with -1 for unknown links.
        n_b : int
            Number of B rows.
        theta0 : ndarray of float, shape (n_params,)
            Initial parameter values shared by all chains.
        rng : numpy.random.Generator
            Random number generator for this chain.
        samples : ndarray of int, shape (n_iter, n_a)
            Output array for the matching after each sweep.
        parameters : ndarray of float, shape (n_iter, n_params)
            Output array for the parameter values after each sweep.
        tune : int
            Maximum number of initial sweeps for adjusting slice widths.
        stats : Timers or None
            Private phase counters for this chain when profiling.
        workers : int
            Thread budget for this chain, including its calling thread.

        Returns
        -------
        int
            Number of initial sweeps used for tuning in this chain.
        """
        links = fixed.copy()
        theta = theta0.copy()
        partners = np.empty_like(links)
        capacity = int(n_b) - len(links) + 1
        if self.allowed is not None:
            capacity = min(capacity, self.max_degree)
        candidates = np.empty(capacity, dtype=np.int64)
        scores = np.empty(len(candidates))
        updated = np.empty(len(theta), dtype=np.uint8)
        # Slice proposals score all groups, even when each candidate list is tiny.
        ngroups = len(self.offsets) - 1
        group_workers = max(1, min(workers, ngroups // MIN_GROUPS_PER_WORKER))
        # Bound scratch space by the largest possible team. C checks the actual
        # eligible count for each row, which can be smaller than capacity.
        candidate_workers = max(1, min(workers, capacity // MIN_CANDIDATES_PER_WORKER))
        chain = _Chain(
            candidate_workers=candidate_workers, min_candidates_per_worker=MIN_CANDIDATES_PER_WORKER,
            na=len(links), nb=n_b, niter=len(samples), p=len(theta),
            ngroups=ngroups, group_workers=group_workers, nunknown=len(self.unknown),
            nswaps=len(self.swap_offsets) - 1,
            groups=self.groups.ctypes.data, rows=self.rows.ctypes.data,
            offsets=self.offsets.ctypes.data, positions=self.positions.ctypes.data,
            unknown=self.unknown.ctypes.data, swap_rows=self.swap_rows.ctypes.data,
            swap_offsets=self.swap_offsets.ctypes.data,
            links=links.ctypes.data, partners=partners.ctypes.data,
            candidates=candidates.ctypes.data, link_draws=samples.ctypes.data,
            theta=theta.ctypes.data, scores=scores.ctypes.data,
            theta_draws=parameters.ctypes.data,
            updated=updated.ctypes.data, rng=rng.bit_generator.ctypes.bit_generator,
            data=self.data.ctypes.data, loglik=self.loglik.address, prior=self.prior.address,
            batch=self.batch.address if self.batch else None,
            update=self.update.address if self.update else None,
            slices=(_SliceState * len(theta))(), tune=tune,
            timers=ct.pointer(stats) if stats is not None else None,
        )
        if candidate_workers > 1 and self.batch is None and len(self.unknown):
            scratch = np.empty((candidate_workers, np.diff(self.offsets).max()), dtype=np.int64)
            chain.scratch = scratch.ctypes.data
        if group_workers > 1 and len(theta):
            group_scores = np.empty(ngroups)
            chain.group_scores = group_scores.ctypes.data
        # The two link sweeps use different representations of availability.
        # Keep the arrays alive here while C borrows their pointers.
        if self.allowed is None:
            free = np.ones(n_b, dtype=bool)
            free[fixed[fixed >= 0]] = False
            links[self.unknown] = rng.choice(np.flatnonzero(free), len(self.unknown), replace=False)
            free[links] = False
            chain.available = free.ctypes.data
        else:
            owner = _candidates.match(self.allowed, links, self.unknown, n_b, rng)
            path = np.empty_like(self.unknown)
            seen = np.zeros(len(links), dtype=np.uint8)
            chain.edges = self.edges.ctypes.data
            chain.edge_offsets = self.edge_offsets.ctypes.data
            chain.owner = owner.ctypes.data
            chain.path = path.ctypes.data
            chain.seen = seen.ctypes.data
        if stats is not None:
            stats.started = perf_counter()
        error = _run(ct.byref(chain))
        if stats is not None:
            stats.finished = perf_counter()
        if error:
            message = error.decode()
            if message.startswith("OpenMP") or "raised an exception" in message:
                raise RuntimeError(message)
            raise ValueError(message)
        return chain.tuned
