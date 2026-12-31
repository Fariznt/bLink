"""Sequential Gibbs sweeps over links followed by model parameter updates."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import warnings

import numpy as np
from numba import njit

from . import _bindings, _candidates


def _check_burn_in(burn_in, n_iter):
    """Require a whole number of discarded draws and at least one retained draw.

    Parameters
    ----------
    burn_in : int
        Number of initial sweeps to skip in each chain.
    n_iter : int
        Total sweeps per chain.

    Raises
    ------
    ValueError
        The cutoff is not an integer in the range from zero to n_iter - 1.
    """
    if (isinstance(burn_in, bool) or not isinstance(burn_in, (int, np.integer))
            or not 0 <= burn_in < n_iter):
        raise ValueError("burn_in must be a nonnegative integer smaller than n_iter")


@dataclass
class LinkResult:
    """Store link and parameter draws after each completed iteration.

    Attributes
    ----------
    links : ndarray of int, shape (n_chains, n_iter, n_a)
        Zero-based B index assigned to each A row in each draw.
    theta : ndarray of float, shape (n_chains, n_iter, n_params)
        Parameter values in the same order as the initial parameter vector.
    burn_in : int
        Default number of initial draws to skip per chain in both summaries.
    tuning : int
        Last sweep used for slice tuning across all chains, or zero if none.
    """

    links: np.ndarray
    theta: np.ndarray
    burn_in: int = 0
    tuning: int = 0

    def best_links(self, burn_in=None):
        """Find each A row's most frequent partner across chains.

        Parameters
        ----------
        burn_in : int, optional
            Override the cutoff set by ``link`` for this summary only. An
            earlier cutoff that includes tuning draws triggers a warning.

        Returns
        -------
        modes : ndarray of int, shape (n_a,)
            Zero-based B indices. Ties favor the first partner observed in
            chain order, then iteration order.
        probabilities : ndarray of float, shape (n_a,)
            Fraction of retained draws in which each row held its modal link.

        Notes
        -----
        Modes are computed independently for each A row. Two modes can refer
        to the same B row even though every individual draw is one-to-one.
        """
        modes, probabilities, _ = self._summarize(burn_in)
        return modes, probabilities

    def _summarize(self, burn_in):
        """Pool the requested draws and count the most frequent partner per row.

        Parameters
        ----------
        burn_in : int or None
            Draws to skip per chain, or None to use the stored default.

        Returns
        -------
        modes, probabilities : ndarray
            Most frequent B index for each A row and its observed frequency.
        draws : ndarray of int
            Retained links with all chains combined in chain order.
        """
        if burn_in is None:
            burn_in = self.burn_in
        _check_burn_in(burn_in, self.links.shape[1])
        if burn_in < self.tuning:
            warnings.warn(
                f"burn_in={burn_in} includes draws from slice tuning, which ended "
                f"at sweep {self.tuning}. Using the requested cutoff.",
                UserWarning, stacklevel=3,
            )
        draws = self.links[:, burn_in:].reshape(-1, self.links.shape[2])
        modes = np.empty(draws.shape[1], dtype=np.int64)
        probabilities = np.empty(draws.shape[1])
        for a, column in enumerate(draws.T):
            values, first, counts = np.unique(column, return_index=True, return_counts=True)
            tied = np.flatnonzero(counts == counts.max())
            winner = tied[first[tied].argmin()]
            modes[a] = values[winner]
            probabilities[a] = counts[winner] / len(column)
        return modes, probabilities, draws

    def report(self, truth, values_a, values_b, burn_in=None):
        """Print predicted and true partners for rows with evaluation labels.

        Parameters
        ----------
        truth : array_like of int, shape (n_a,)
            True B indices. Use -1 for A rows to exclude from evaluation.
        values_a, values_b : sequence
            Display values indexed by A row and B row, respectively.
        burn_in : int, optional
            Override the cutoff set by ``link`` for this report only. An
            earlier cutoff that includes tuning draws triggers a warning.

        Returns
        -------
        correct : int
            Number of evaluated rows whose most frequent partner was correct.
        mean_true : float
            Mean fraction of retained draws assigned to the true partner.
        """
        n_a = self.links.shape[2]
        truth = _row_vector(truth, n_a, "truth")
        rows = np.flatnonzero(truth >= 0)
        if not len(rows) or np.any(truth < -1) or np.any(truth >= len(values_b)):
            raise ValueError("truth must contain valid B indices or -1 and label at least one row")
        if len(values_a) != n_a or self.links.max() >= len(values_b):
            raise ValueError("Display values must cover every A row and sampled B index")

        # The most frequent partner and the true partner may differ.
        modes, prob, draws = self._summarize(burn_in)
        p_true = (draws[:, rows] == truth[rows]).mean(axis=0)
        print("  A   Pred B   True B   P(pred)   P(true)   A value -> predicted B value")
        for a, probability in zip(rows, p_true):
            b = modes[a]
            detail = f"{values_a[a]} -> {values_b[b]}"
            if b != truth[a]:
                detail += f"  [miss, true value = {values_b[truth[a]]}]"
            print(f"{a:3}   {b:6}   {truth[a]:6}   {prob[a]:7.3f}   {probability:7.3f}   {detail}")

        correct = int(np.count_nonzero(modes[rows] == truth[rows]))
        mean_true = float(p_true.mean())
        print(f"Correct links   {correct}/{len(rows)} ({correct / len(rows):.1%})")
        print(f"Mean P(true)    {mean_true:.4f}", flush=True)
        return correct, mean_true


@njit
def _seed_callback(seed):
    """Seed the random stream used by NumPy calls inside compiled callbacks.

    Parameters
    ----------
    seed : numpy.uint32
        Seed derived from the current chain's random stream.
    """
    np.random.seed(seed)


def _row_vector(values, n_a, name):
    """Validate an integer vector indexed by A row.

    Parameters
    ----------
    values : array_like
        Row labels or partner indices to validate.
    n_a : int
        Required vector length.
    name : str
        Argument name to include in validation errors.

    Returns
    -------
    values : ndarray of int, shape (n_a,)
        Validated vector, which may share memory with the input.
    """
    values = np.asarray(values)
    if values.shape != (n_a,) or values.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a length-{n_a} integer vector")
    return values


def _group_rows(groups, n_a):
    """Index A rows by group and position within the group.

    Parameters
    ----------
    groups : array_like of int or None
        One label per A row. None assigns a distinct label to each row.
    n_a : int
        Number of A rows.

    Returns
    -------
    ids : ndarray of int, shape (n_a,)
        Group index for each A row, numbered consecutively from zero.
    members : list of ndarray
        A row indices in each group, ordered by input position.
    positions : ndarray of int, shape (n_a,)
        Local indices satisfying ``members[ids[a]][positions[a]] == a``.
    """
    if groups is None:
        groups = np.arange(n_a)
    labels, ids = np.unique(_row_vector(groups, n_a, "groups"), return_inverse=True)
    members = [[] for _ in labels]
    positions = np.empty(n_a, dtype=np.int64)
    for a, group in enumerate(ids):
        positions[a] = len(members[group])
        members[group].append(a)
    return ids, [np.array(rows, dtype=np.int64) for rows in members], positions


def _fixed_links(known_links, n_a, n_b):
    """Validate fixed partners and reserve slots for unknown links.

    Parameters
    ----------
    known_links : array_like of int or None
        One B index per A row, with -1 for unknown links. None marks
        every link as unknown.
    n_a : int
        Number of A rows.
    n_b : int
        Exclusive upper bound for B indices.

    Returns
    -------
    fixed : ndarray of int, shape (n_a,)
        Private copy of the assignment with distinct fixed B indices.
    """
    if known_links is None:
        return np.full(n_a, -1, dtype=np.int64)
    known = _row_vector(known_links, n_a, "known_links")
    if np.any(known < -1) or np.any(known >= n_b):
        raise ValueError("known_links must contain -1 or valid B indices")
    fixed = known[known != -1]
    if len(np.unique(fixed)) != len(fixed):
        raise ValueError("Known B indices must be unique")
    return known.astype(np.int64)


def link(loglik, log_prior, data, n_a, n_b, theta0, n_iter, groups=None,
         known_links=None, n_chains=1, seed=None, score_row=None, update_params=None,
         within_group_swaps=False, candidates=None, burn_in=None, *, n_threads=1):
    """Sample one-to-one assignments of A rows to B rows and model parameters.

    Each chain starts with a random assignment of the unknown links. Each
    iteration updates the links first, then the parameters.

    Parameters
    ----------
    loglik : callable
        ``loglik(a_rows, b_rows, theta, data)`` returns the log likelihood of
        one group as a float. The integer arrays pair each ``a_rows[k]``
        with ``b_rows[k]``. For an ungrouped record both arrays have length
        one. Use the current parameter vector ``theta`` to score the group.
    log_prior : callable
        ``log_prior(theta)`` returns the joint log prior up to a constant.
        Return negative infinity to reject a proposal before calling
        ``loglik``.
    data : tuple of ndarray
        Model inputs passed unchanged to the likelihood and optional callbacks.
    n_a : int
        Number of A rows, including copies. Must be positive.
    n_b : int
        Number of B rows. Must be at least ``n_a``.
    theta0 : array_like of float, shape (n_params,)
        Initial parameter values for each chain. The log prior must be
        finite at this point. Use an empty vector for a fixed model.
    n_iter : int
        Positive number of iterations to store per chain, including burn-in.
    groups : array_like of int, shape (n_a,), optional
        Give copies of a record the same label to score their links jointly.
        Labels may be nonconsecutive. By default each row forms its own group.
    known_links : array_like of int, shape (n_a,), optional
        Fixed zero-based B indices, with ``-1`` for unknown links. Fixed
        indices must be unique. By default all links are unknown.
    n_chains : int, default 1
        Positive number of independent chains to sample.
    seed : int, optional
        Nonnegative seed for the sampler and NumPy random draws inside
        Numba-compiled parameter updates. By default use fresh entropy.
    score_row : callable, optional
        ``score_row(a_rows, b_rows, pos, candidates, theta, data, out)``
        fills the float array ``out`` in place. For each candidate B index
        ``candidates[k]``, write the full group log likelihood to ``out[k]``
        with only ``b_rows[pos]`` replaced by that index. By default the
        sampler calls ``loglik`` for each candidate. Serial scoring supplies
        all candidates in one call. Threaded scoring may supply contiguous
        subsets concurrently. Each score must be independent of the subset.
    update_params : callable, optional
        ``update_params(theta, links, groups, data)`` updates parameters in
        place. Here ``links[a]`` is the current B partner and ``groups[a]``
        is the group index, renumbered from zero. Return a boolean vector
        matching ``theta`` with True for each updated parameter. The sampler
        slice-samples all remaining parameters, or all parameters by default.
    within_group_swaps : bool, default False
        After the regular link sweep, use ``loglik`` to sample exchanges
        between unknown rows of the same group. This can help when the
        group has plausible partners assigned to the wrong rows. Groups
        with fewer than two unknown links are unaffected.
    candidates : sequence of integer sequences, optional
        Allowed B indices for each A row. Include the known partner of each
        fixed row. Duplicates are ignored. The lists must admit a complete
        one-to-one assignment. Omit to allow all pairs. These are hard
        constraints and can change the posterior.
    burn_in : int, optional
        Initial sweeps to skip by default in summaries. Defaults to
        ``n_iter // 5``. Slice widths adapt for at most
        ``min(burn_in, 400, n_iter // 5)`` sweeps. Zero disables tuning.
        The returned arrays keep all ``n_iter`` draws.
    n_threads : int, keyword-only, default 1
        Total thread budget. Run independent chains first, queue excess
        chains, and divide the budget equally among active chains, leaving
        any remainder unused. Each chain can use its OpenMP threads to
        score candidates for one row or groups for one slice proposal.
        A split requires at least 32 candidates or 12 groups per worker,
        respectively. The default runs all work sequentially.

    Returns
    -------
    result : LinkResult
        Link and parameter draws for each chain, excluding initialization.
        Call ``result.best_links()`` to summarize links after burn-in.

    Raises
    ------
    TypeError
        If any supplied callback lacks Numba compilation.
    ValueError
        If dimensions, fixed links or starting parameters are invalid, a
        callback returns an invalid update mask, or a link update has no
        finite candidate score.
    RuntimeError
        If OpenMP supplies fewer threads than requested for scoring,
        or a compiled callback raises during sampling.

    Notes
    -----
    Callbacks must leave inputs unchanged except for the designated outputs
    of ``score_row`` and ``update_params``. Use Numba's ``@njit`` to compile them.
    Each chain runs in one call to the C sampler. Concurrent chains share
    model data and callbacks. Scorers must be deterministic and safe to
    call concurrently. Keep random draws in ``update_params``.
    With a fixed seed, chain order and random streams are independent of
    the thread count.

    When the files have equal sizes, every B row is occupied. The sampler
    uses ``loglik`` to choose between keeping and swapping two unknown links.
    It skips ``score_row`` in this case. With fewer than two unknown links
    the assignment is fixed.

    Examples
    --------
    Match two measurements using a fixed Gaussian error model.

    >>> import numpy as np
    >>> from numba import njit
    >>> from linkage import link
    >>> @njit
    ... def loglik(a_rows, b_rows, theta, data):
    ...     a, b = data
    ...     return -0.5 * (a[a_rows[0]] - b[b_rows[0]]) ** 2
    >>> @njit
    ... def log_prior(theta):
    ...     return 0.0
    >>> data = (np.array([10., 20.]), np.array([20., 10., 30.]))
    >>> result = link(loglik, log_prior, data, 2, 3, [], 100,
    ...               known_links=[1, -1], seed=7)
    >>> rows, probabilities = result.best_links(burn_in=20)
    >>> rows.tolist()
    [1, 0]
    """
    for name, count in (("n_a", n_a), ("n_b", n_b), ("n_iter", n_iter), ("n_chains", n_chains)):
        if not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or n_threads < 1:
        raise ValueError("n_threads must be a positive integer")
    if burn_in is None:
        burn_in = n_iter // 5
    _check_burn_in(burn_in, n_iter)
    tune = min(burn_in, 400, n_iter // 5)
    if n_b < n_a:
        raise ValueError("n_b must be at least n_a")
    _bindings.validate_callbacks(loglik, log_prior, score_row, update_params)
    theta0 = np.asarray(theta0, dtype=np.float64)
    if theta0.ndim != 1 or not np.isfinite(theta0).all() or not math.isfinite(log_prior(theta0)):
        raise ValueError("theta0 must be a vector inside the prior support")

    # Precompute the traversal in A order. Group labels need not be contiguous.
    ids, members, positions = _group_rows(groups, n_a)
    fixed = _fixed_links(known_links, n_a, n_b)
    unknown = np.flatnonzero(fixed == -1)

    # Equal-size files require swaps across all unknown rows. Optional
    # within-group exchanges follow the ordinary link or swap sweep.
    swap_groups = []
    if n_a == n_b and len(unknown) >= 2:
        swap_groups.append(unknown)
    if within_group_swaps:
        for rows in members:
            eligible = rows[fixed[rows] == -1]
            if len(eligible) >= 2:
                swap_groups.append(eligible)

    allowed = _candidates.candidate_rows(candidates, fixed, n_b)
    sampler = _bindings.Sampler(ids, members, positions, unknown, swap_groups, data,
                                loglik, log_prior, score_row, update_params, allowed)
    samples = np.empty((n_chains, n_iter, n_a), dtype=np.int64)
    parameters = np.empty((n_chains, n_iter, len(theta0)))
    streams = np.random.SeedSequence(seed).spawn(n_chains)
    timers = _bindings.timers.get()
    workers = min(int(n_threads), int(n_chains))
    team = int(n_threads) // workers

    def run_chain(chain):
        # Index streams and outputs by chain, even when workers are reused.
        # Numba's NumPy RNG is thread-local, so seed it on the executing thread.
        stream = streams[chain]
        rng = np.random.default_rng(stream)
        if update_params is not None:
            _seed_callback(stream.spawn(1)[0].generate_state(1)[0])

        # Draw a random injection from the B pool left after the fixed links.
        theta = theta0.copy()
        links = fixed.copy()
        free = np.ones(n_b, dtype=bool)
        free[fixed[fixed >= 0]] = False
        if allowed is None:
            links[unknown] = rng.choice(np.flatnonzero(free), size=len(unknown), replace=False)
        else:
            _candidates.match(allowed, links, unknown, n_b, rng)
        free[links] = False

        stats = timers[chain] if timers is not None else None
        return sampler.run(links, free, theta, rng, samples[chain], parameters[chain], tune, stats, team)

    if workers == 1:
        tuning = max(map(run_chain, range(n_chains)))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tuning = max(pool.map(run_chain, range(n_chains)))

    return LinkResult(samples, parameters, burn_in=burn_in, tuning=tuning)
