"""Sequential Gibbs sweeps over links followed by model parameter updates."""

from dataclasses import dataclass
import math

import numpy as np
from numba import njit

from ._slice import draw_coordinate


@dataclass
class LinkResult:
    """Store link and parameter draws after each completed iteration.

    Attributes
    ----------
    links : ndarray of int, shape (n_chains, n_iter, n_a)
        Zero-based B index assigned to each A row in each draw.
    theta : ndarray of float, shape (n_chains, n_iter, n_params)
        Parameter values in the same order as the initial parameter vector.
    """

    links: np.ndarray
    theta: np.ndarray

    def best_links(self, burn_in):
        """Find each A row's most frequent partner across chains.

        Parameters
        ----------
        burn_in : int
            Number of initial iterations to discard from each chain. Must be
            at least zero and less than the number of iterations per chain.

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
        if not isinstance(burn_in, (int, np.integer)) or not 0 <= burn_in < self.links.shape[1]:
            raise ValueError("burn_in must leave at least one draw per chain")
        draws = self.links[:, burn_in:].reshape(-1, self.links.shape[2])
        modes = np.empty(draws.shape[1], dtype=np.int64)
        probabilities = np.empty(draws.shape[1])
        for a, column in enumerate(draws.T):
            values, first, counts = np.unique(column, return_index=True, return_counts=True)
            tied = np.flatnonzero(counts == counts.max())
            winner = tied[first[tied].argmin()]
            modes[a] = values[winner]
            probabilities[a] = counts[winner] / len(column)
        return modes, probabilities

    def report(self, truth, values_a, values_b, burn_in=0):
        """Print predicted and true partners for rows with evaluation labels.

        Parameters
        ----------
        truth : array_like of int, shape (n_a,)
            True B indices. Use -1 for A rows to exclude from evaluation.
        values_a, values_b : sequence
            Display values indexed by A row and B row, respectively.
        burn_in : int, default 0
            Number of initial draws to discard per chain.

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
        modes, prob = self.best_links(burn_in)
        draws = self.links[:, burn_in:, rows]
        p_true = (draws == truth[rows]).mean(axis=(0, 1))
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


def _draw_link(scores, rng):
    """Draw a position with probability proportional to its exponentiated score.

    Parameters
    ----------
    scores : ndarray of float
        One log weight per candidate. Negative infinity excludes a candidate.
    rng : numpy.random.Generator
        Random stream for the current chain.

    Returns
    -------
    index : numpy.integer
        Position in the candidate array.

    Raises
    ------
    ValueError
        If all scores are negative infinity or any score is NaN or positive
        infinity.
    """
    peak = scores.max()
    if not math.isfinite(peak):
        raise ValueError("Candidate scores must be finite or -inf with at least one finite score")
    cumulative = np.cumsum(np.exp(scores - peak))
    # Skip zero-weight candidates even when the uniform draw is exactly zero.
    return cumulative.searchsorted(rng.random() * cumulative[-1], side="right")


def _sweep(links, free, moves, theta, data, loglik, score_row, rng):
    """Redraw unknown links one at a time and update availability in place.

    Parameters
    ----------
    links : ndarray of int
        Current B index for each A row, updated in place.
    free : ndarray of bool
        Availability of each B row, updated after every draw.
    moves : list of tuple
        Each entry contains an unknown A row, its group's A indices and
        its position in that group, in sweep order.
    theta : ndarray of float
        Current parameter vector, held fixed during the sweep.
    data : tuple of ndarray
        Model inputs passed to the scoring callbacks.
    loglik : callable
        Compute the group log likelihood for one assignment.
    score_row : callable or None
        Fill all candidate scores in one call, or use individual likelihood
        evaluations when None.
    rng : numpy.random.Generator
        Random stream for candidate selection.
    """
    for a, rows, pos in moves:
        # Release just this partner. Keeping the current link is a valid move.
        free[links[a]] = True
        candidates = np.flatnonzero(free)
        partners = links[rows]
        scores = np.full(len(candidates), np.nan)

        # Fancy indexing made a private copy of the group's B rows. The
        # scalar path can substitute each candidate without changing links.
        if score_row is None:
            for k, b in enumerate(candidates):
                partners[pos] = b
                scores[k] = loglik(rows, partners, theta, data)
        else:
            score_row(rows, partners, pos, candidates, theta, data, scores)

        links[a] = candidates[_draw_link(scores, rng)]
        free[links[a]] = False


def _swap_sweep(links, moves, theta, data, loglik, rng):
    """Draw between keeping and swapping the partners of two unknown rows.

    Parameters
    ----------
    links : ndarray of int
        Current B index for each A row, updated in place.
    moves : list of tuple
        At least two entries, each containing an unknown A row, its group's
        A indices and its position in the group.
    theta : ndarray of float
        Current parameter vector, held fixed during the sweep.
    data : tuple of ndarray
        Model inputs passed to the likelihood.
    loglik : callable
        Compute the log likelihood of each affected group.
    rng : numpy.random.Generator
        Random stream for choosing pairs and sampling their assignments.

    Notes
    -----
    The caller supplies all unknown rows or just those in one group.
    Each row gets a uniformly chosen partner from the other supplied
    rows. Pair selection is independent of the current matching.
    """
    for i, (a, rows, _) in enumerate(moves):
        j = (i + rng.integers(1, len(moves))) % len(moves)
        other, other_rows, _ = moves[j]

        # Only the affected groups enter the conditional. Moves for two
        # copies of one record refer to the same precomputed rows array.
        affected = (rows,) if rows is other_rows else (rows, other_rows)
        keep = sum(loglik(r, links[r], theta, data) for r in affected)

        # Swap both links together so even a within-group proposal is a
        # valid assignment. score_row can vary only one position at a time.
        links[a], links[other] = links[other], links[a]
        swap = sum(loglik(r, links[r], theta, data) for r in affected)
        if _draw_link(np.array([keep, swap], dtype=float), rng) == 0:
            links[a], links[other] = links[other], links[a]


def _prior(log_prior, theta):
    """Evaluate the log prior and reject undefined densities.

    Parameters
    ----------
    log_prior : callable
        Joint log prior function of the parameter vector.
    theta : ndarray of float
        Finite parameter values to evaluate.

    Returns
    -------
    value : float
        Log prior density or negative infinity outside the prior support.
    """
    if not np.isfinite(theta).all():
        raise ValueError("theta must contain finite values")
    value = log_prior(theta)
    if math.isnan(value) or value == math.inf:
        raise ValueError("log_prior must return a finite value or -inf")
    return value


def _update(theta, links, ids, members, data, loglik, log_prior, update_params, rng):
    """Apply custom parameter updates and slice-sample remaining coordinates.

    Parameters
    ----------
    theta : ndarray of float
        Current parameter vector, updated in place.
    links : ndarray of int
        Current B index for each A row, held fixed during the update.
    ids : ndarray of int
        Consecutive zero-based group indices for the A rows.
    members : list of ndarray
        A row indices for each group, including known links.
    data : tuple of ndarray
        Model inputs passed to the likelihood and custom update.
    loglik : callable
        Compute the log likelihood for one group.
    log_prior : callable
        Compute the joint log prior for the parameter vector.
    update_params : callable or None
        Update selected parameters and return their boolean mask. None
        leaves every coordinate for slice sampling.
    rng : numpy.random.Generator
        Random stream for the slice sampler.
    """
    if update_params is None:
        remaining = range(len(theta))
    else:
        updated = np.asarray(update_params(theta, links, ids, data))
        if updated.shape != theta.shape or updated.dtype != np.bool_:
            raise ValueError("update_params must return a boolean mask matching theta")
        if _prior(log_prior, theta) == -math.inf:
            raise ValueError("update_params produced a theta outside the prior support")
        remaining = np.flatnonzero(~updated)
    if not len(remaining):
        return

    # Links stay fixed throughout the parameter sweep. Each record enters
    # exactly once, including groups made up entirely of known links.
    records = [(rows, links[rows]) for rows in members]

    def log_density():
        """Evaluate the current parameter proposal with the links held fixed.

        Returns
        -------
        total : float
            Log posterior up to a constant, or negative infinity for a
            proposal outside the prior support.
        """
        total = _prior(log_prior, theta)
        if total == -math.inf:
            return total
        for rows, partners in records:
            total += loglik(rows, partners, theta, data)
        if math.isnan(total) or total == math.inf:
            raise ValueError("The log posterior must be finite or -inf")
        return total

    for index in remaining:
        draw_coordinate(theta, index, log_density, rng)


def link(loglik, log_prior, data, n_a, n_b, theta0, n_iter, groups=None,
         known_links=None, n_chains=1, seed=None, score_row=None, update_params=None,
         within_group_swaps=False):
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
        Positive number of independent chains to run sequentially.
    seed : int, optional
        Nonnegative seed for the sampler and NumPy random draws inside
        Numba-compiled parameter updates. By default use fresh entropy.
    score_row : callable, optional
        ``score_row(a_rows, b_rows, pos, candidates, theta, data, out)``
        fills the float array ``out`` in place. For each candidate B index
        ``candidates[k]``, write the full group log likelihood to ``out[k]``
        with only ``b_rows[pos]`` replaced by that index. By default the
        sampler calls ``loglik`` for each candidate.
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

    Returns
    -------
    result : LinkResult
        Link and parameter draws for each chain, excluding initialization.
        Call ``result.best_links(burn_in)`` to summarize the retained links.

    Raises
    ------
    ValueError
        If dimensions, fixed links or starting parameters are invalid, a
        callback returns an invalid update mask, or a link update has no
        finite candidate score.

    Notes
    -----
    Callbacks must leave inputs unchanged except for the designated outputs
    of ``score_row`` and ``update_params``. Use Numba's ``@njit`` to compile them.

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
    if n_b < n_a:
        raise ValueError("n_b must be at least n_a")
    theta0 = np.asarray(theta0, dtype=np.float64)
    if theta0.ndim != 1 or _prior(log_prior, theta0) == -math.inf:
        raise ValueError("theta0 must be a vector inside the prior support")

    # Precompute the traversal in A order. Group labels need not be contiguous.
    ids, members, positions = _group_rows(groups, n_a)
    fixed = _fixed_links(known_links, n_a, n_b)
    unknown = np.flatnonzero(fixed == -1)
    moves = [(a, members[ids[a]], positions[a]) for a in unknown]

    # Group membership and known links stay fixed, so the eligible pairs
    # are independent of which partners happen to score well in a draw.
    swap_groups = []
    if within_group_swaps:
        by_group = [[] for _ in members]
        for move in moves:
            by_group[ids[move[0]]].append(move)
        swap_groups = [group for group in by_group if len(group) >= 2]

    samples = np.empty((n_chains, n_iter, n_a), dtype=np.int64)
    parameters = np.empty((n_chains, n_iter, len(theta0)))
    for chain, stream in enumerate(np.random.SeedSequence(seed).spawn(n_chains)):
        # The engine uses a local Generator. Compiled updates use Numba's own RNG.
        rng = np.random.default_rng(stream)
        if update_params is not None:
            _seed_callback(stream.spawn(1)[0].generate_state(1)[0])

        # Draw a random injection from the B pool left after the fixed links.
        theta = theta0.copy()
        links = fixed.copy()
        free = np.ones(n_b, dtype=bool)
        free[fixed[fixed >= 0]] = False
        links[unknown] = rng.choice(np.flatnonzero(free), size=len(unknown), replace=False)
        free[links] = False

        for i in range(n_iter):
            if n_a < n_b:
                _sweep(links, free, moves, theta, data, loglik, score_row, rng)
            elif len(moves) >= 2:
                _swap_sweep(links, moves, theta, data, loglik, rng)
            # An exchange keeps the same set of occupied B rows.
            for group in swap_groups:
                _swap_sweep(links, group, theta, data, loglik, rng)
            _update(theta, links, ids, members, data, loglik, log_prior, update_params, rng)
            samples[chain, i] = links
            parameters[chain, i] = theta

    return LinkResult(samples, parameters)
