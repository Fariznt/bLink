"""Bayesian record linkage with a C sampler and user-defined Numba models."""

from .engine import LinkResult, link

__all__ = ["LinkResult", "link"]
