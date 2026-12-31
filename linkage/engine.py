"""Bayesian record linkage for individual rows and groups of rows."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import warnings

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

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
    """Matches and model parameters returned by ``link``, including burn-in.

    Each draw gives one B index per A row. If rows 0 and 1 represent
    the same company, ``links[0, -1, :2]`` gives both of its matches
    in the last draw of the first chain.

    Attributes
    ----------
    links : ndarray of int, shape (n_chains, n_iter, n_a)
        Zero-based B row indices, one per A row.
    theta : ndarray of float, shape (n_chains, n_iter, n_params)
        Parameter values in the order supplied in ``theta0``. The last
        dimension is empty for a model with no unknown parameters.
    burn_in : int
        Draws to skip at the start of each chain in ``best_links`` and
        ``report`` unless you specify a different cutoff.
    tuning : int
        Last iteration used to tune slice widths in any chain, counting
        from one. Zero means no tuning took place.
    """

    links: np.ndarray
    theta: np.ndarray
    burn_in: int = 0
    tuning: int = 0

    def best_links(self, burn_in: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return each A row's most frequent B match and how often it occurred.

        This summary treats each A row separately, even within a group.
        Two rows can have the same best match. To see which B rows were
        matched together, use a single draw such as ``result.links[0, -1]``.

        Parameters
        ----------
        burn_in : int, optional
            Skip this many draws per chain for this call. Defaults to
            ``result.burn_in``. Leave at least one draw per chain.

        Returns
        -------
        matches : ndarray of int, shape (n_a,)
            Zero-based B indices. Ties go to the match seen first, reading
            chains in order and draws in order within each chain.
        probabilities : ndarray of float, shape (n_a,)
            Fraction of retained draws across all chains in which A row
            ``a`` matched ``matches[a]``.

        Warns
        -----
        UserWarning
            If the cutoff includes draws used for tuning.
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

    def report(self, truth: ArrayLike, values_a: Sequence[object] | np.ndarray,
               values_b: Sequence[object] | np.ndarray,
               burn_in: int | None = None) -> tuple[int, float]:
        """Print a row-by-row comparison and return the number correct and mean P(true).

        For each evaluated A row, the report shows the match from
        ``best_links()`` and the fractions of retained draws that chose
        the predicted partner and the true partner.

        Parameters
        ----------
        truth : array_like of int, shape (n_a,)
            True zero-based B index for each A row. Use ``-1`` to exclude a
            row, for example a link fixed during fitting. Include at least
            one row to evaluate.
        values_a, values_b : sequence
            Labels to print, such as names or record IDs, in A and B row
            order. Supply one label per row in each file.
        burn_in : int, optional
            Skip this many draws per chain for this report. Defaults to
            ``result.burn_in``. Leave at least one draw per chain.

        Returns
        -------
        correct : int
            Number of evaluated rows whose most frequent match was correct.
        mean_true : float
            Fraction of retained draws that chose the true partner,
            averaged over the evaluated rows.

        Warns
        -----
        UserWarning
            If the cutoff includes draws used for tuning.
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


def link(loglik: Callable[..., float], log_prior: Callable[..., float],
         data: tuple[np.ndarray, ...], n_a: int, n_b: int, theta0: ArrayLike, n_iter: int,
         groups: ArrayLike | None = None, known_links: ArrayLike | None = None,
         n_chains: int = 1, seed: int | None = None,
         score_row: Callable[..., None] | None = None,
         update_params: Callable[..., np.ndarray] | None = None,
         within_group_swaps: bool = False, candidates: Sequence[ArrayLike] | np.ndarray | None = None,
         burn_in: int | None = None, *, n_threads: int = 1) -> LinkResult:
    """Return Gibbs samples of record links and model parameters.

    Each draw matches every A row to a distinct B row. For one-to-many
    linkage, represent a record with one A row per link and give those
    rows the same label in ``groups``.

    Use ``result.links`` and ``result.theta`` for the joint posterior draws.
    Call ``result.best_links()`` for each A row's most frequent match and
    the fraction of retained draws that chose it.

    Parameters
    ----------
    loglik : callable
        ``loglik(a_rows, b_rows, theta, data)`` returns the log likelihood
        of one group. Each ``a_rows[k]`` is paired with ``b_rows[k]``. Both
        arrays contain zero-based indices and have length one by default.
    log_prior : callable
        ``log_prior(theta)`` returns the joint log prior up to a constant.
        Return ``-np.inf`` to reject a parameter proposal before scoring it.
    data : tuple of ndarray
        Model inputs passed to ``loglik``, ``score_row`` and ``update_params``.
        For example, pass ``(a, b)`` for two columns in file order.
    n_a, n_b : int
        Row counts in A and B, including copies. Must satisfy ``1 <= n_a <= n_b``.
    theta0 : array_like of float, shape (n_params,)
        Starting parameter values for each chain. The values and their
        log prior must be finite. Use ``[]`` for a fixed model.
    n_iter : int
        Number of draws to store per chain, including burn-in. Must be positive.
    groups : array_like of int, shape (n_a,), optional
        Score A rows with the same label jointly. With ``groups=[7, 7, 9]``,
        record 7 has two B matches and record 9 has one. By default
        each A row forms its own group.
    known_links : array_like of int, shape (n_a,), optional
        Set ``known_links[a] = b`` to fix A row ``a`` to B row ``b`` in every
        draw. Use ``-1`` for unknown links. Fixed B indices must be unique.
        By default all links are unknown.
    n_chains : int, default 1
        Number of independent chains to run.
    seed : int, optional
        Nonnegative seed for reproducible draws, including NumPy random
        draws in ``update_params``. By default each call uses a fresh seed.
    score_row : callable, optional
        ``score_row(a_rows, b_rows, pos, candidates, theta, data, out)``
        scores a batch of possible partners for ``a_rows[pos]``. Write
        the full group log likelihood to ``out[k]`` for each replacement
        of ``b_rows[pos]`` by ``candidates[k]``. Scores must be independent
        of batch size and order. The default calls ``loglik`` for each choice.
    update_params : callable, optional
        ``update_params(theta, links, groups, data)`` draws parameters in
        place. Return a boolean vector the same length as ``theta`` with
        ``True`` for each updated entry. The sampler uses univariate slice
        sampling for the rest, or for all parameters if omitted. Here
        ``links[a]`` is the current B match and ``groups[a]`` is the group
        index, renumbered from zero.
    within_group_swaps : bool, default False
        Allow additional exchanges of partners between unfixed A rows
        in the same group.
    candidates : sequence of integer sequences, optional
        Allowed B indices for each A row. Include each fixed partner.
        The lists must allow every A row to match a distinct B row.
        Omit to allow all pairs consistent with ``known_links``.
    burn_in : int, optional
        Initial draws to skip per chain in summaries. Defaults to
        ``n_iter // 5`` and must satisfy ``0 <= burn_in < n_iter``. Set to
        zero to disable slice tuning. All draws remain available.
    n_threads : int, keyword-only, default 1
        Total threads available across chains. With a fixed seed, changing
        the thread count preserves the sequence of draws.

    Returns
    -------
    result : LinkResult
        ``result.links[c, i, a]`` is the B index for A row ``a`` in draw
        ``i`` of chain ``c``. ``result.theta[c, i]`` holds the corresponding
        parameters in the order of ``theta0``.

    Raises
    ------
    TypeError
        If a callback is missing Numba's ``@njit`` decorator.
    ValueError
        If inputs are invalid, no feasible assignment exists, scores are
        invalid or a custom update returns an invalid mask.
    RuntimeError
        If a callback raises during sampling or the requested scoring
        threads are unavailable.

    Notes
    -----
    Decorate all callbacks with ``@njit``. Treat their inputs as read-only
    except for ``out`` in ``score_row`` and ``theta`` in ``update_params``.
    Scoring functions must be deterministic and safe to call concurrently.
    Use finite log scores or ``-np.inf`` for impossible outcomes. Every link
    update needs at least one finite score.

    When ``n_a == n_b``, all B rows are occupied. The sampler scores
    exchanges with ``loglik`` and skips ``score_row``.

    Examples
    --------
    A company reports 30 employees across two establishments. Repeat
    the company total in two A rows and compare it with the sum of
    the two proposed B counts under standard normal measurement error.

    >>> import numpy as np
    >>> from numba import njit
    >>> from linkage import link
    >>> @njit
    ... def loglik(a_rows, b_rows, theta, data):
    ...     totals, counts = data
    ...     return -0.5 * (totals[a_rows[0]] - counts[b_rows].sum()) ** 2
    >>> @njit
    ... def log_prior(theta):
    ...     return 0.0
    >>> data = (np.array([30., 30.]), np.array([20., 10., 50.]))
    >>> result = link(loglik, log_prior, data, n_a=2, n_b=3, theta0=[],
    ...               n_iter=100, groups=[7, 7], seed=7)
    >>> sorted(result.links[0, -1].tolist())
    [0, 1]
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

        stats = timers[chain] if timers is not None else None
        return sampler.run(fixed, n_b, theta0, rng, samples[chain], parameters[chain], tune, stats, team)

    if workers == 1:
        tuning = max(map(run_chain, range(n_chains)))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tuning = max(pool.map(run_chain, range(n_chains)))

    return LinkResult(samples, parameters, burn_in=burn_in, tuning=tuning)
