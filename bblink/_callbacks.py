"""Adapt @njit model functions to the C sampler's pointer-based signatures."""

from functools import lru_cache

import numpy as np
from numba import carray, cfunc, njit, types
from numba.np.unsafe.ndarray import to_fixed_tuple

_indices = types.CPointer(types.int64)
_values = types.CPointer(types.float64)
_data = types.CPointer(types.voidptr)
_size = types.int64
_status = types.int32


@njit
def _empty_data(pointers):
    return ()


def _append_array(previous, index, dtype, ndim):
    """Specialize one tuple element by dtype and rank, keeping shapes dynamic."""
    @njit
    def read(pointers):
        shape = carray(pointers[2 * index + 1], ndim, np.intp)
        array = carray(pointers[2 * index], to_fixed_tuple(shape, ndim), dtype)
        return previous(pointers) + (array,)
    return read


@lru_cache(maxsize=32)
def _reader(layout):
    # Each element may have a different Numba type. Build the tuple at
    # compile time without embedding any dataset addresses in the machine code.
    read = _empty_data
    for i, (dtype, ndim) in enumerate(layout):
        read = _append_array(read, i, dtype, ndim)
    return read


# An exception cannot unwind through a C function pointer. Report it to
# the caller explicitly, including when zero is itself a valid model score.
@lru_cache(maxsize=32)
def likelihood(fn, layout):
    read = _reader(layout)

    @cfunc(_status(_indices, _indices, _size, _values, _size, _data, _values))
    def callback(a, b, n, theta, p, data, out):
        try:
            out[0] = fn(carray(a, n), carray(b, n), carray(theta, p), read(data))
            return 1
        except Exception:
            return 0
    return callback


@lru_cache(maxsize=32)
def prior(fn):
    @cfunc(_status(_values, _size, _values))
    def callback(theta, p, out):
        try:
            out[0] = fn(carray(theta, p))
            return 1
        except Exception:
            return 0
    return callback


@lru_cache(maxsize=32)
def batch(fn, layout):
    read = _reader(layout)

    @cfunc(_status(_indices, _indices, _size, _size, _indices, _size,
                   _values, _size, _data, _values))
    def callback(a, b, n, pos, candidates, count, theta, p, data, out):
        try:
            fn(carray(a, n), carray(b, n), pos, carray(candidates, count),
               carray(theta, p), read(data), carray(out, count))
            return 1
        except Exception:
            return 0
    return callback


@lru_cache(maxsize=32)
def update(fn, layout):
    read = _reader(layout)

    @cfunc(_status(_values, _size, _indices, _indices, _size, _data,
                   types.CPointer(types.uint8)))
    def callback(theta, p, links, groups, n, data, out):
        try:
            mask = np.asarray(fn(carray(theta, p), carray(links, n),
                                 carray(groups, n), read(data)))
            if mask.ndim != 1 or mask.size != p or not (mask.dtype == np.dtype(np.bool_)):
                return -1
            for i in range(p):
                out[i] = mask.flat[i]
            return 1
        except Exception:
            return 0
    return callback
