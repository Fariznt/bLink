"""Compare text fields or restrict which records can match."""

from collections.abc import Sequence
import re

import numpy as np
from numba import njit
from numpy.typing import ArrayLike


@njit
def _edit_similarity(a, b):
    """Compute normalized optimal string alignment similarity between strings.

    Parameters
    ----------
    a, b : str or bytes
        Strings to compare, using bytes for ASCII input.

    Returns
    -------
    float
        One minus the edit distance divided by the longer length.
    """
    # Each cell is the minimum edit cost for the first i and j characters.
    # Retain two previous rows to allow a single adjacent transposition.
    n, m = len(a), len(b)
    if max(n, m) == 0:
        return 1.0
    previous = np.arange(m + 1)
    older = np.empty_like(previous)
    current = np.empty_like(previous)
    for i in range(1, n + 1):
        current[0] = i
        for j in range(1, m + 1):
            substitution = previous[j - 1] + (a[i - 1] != b[j - 1])
            cost = min(previous[j] + 1, current[j - 1] + 1, substitution)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cost = min(cost, older[j - 2] + 1)
            current[j] = cost
        older, previous, current = previous, current, older
    return 1.0 - previous[m] / max(n, m)


def _tokens(name):
    """Split on punctuation and spaces, preserving case and removing repeats.

    Parameters
    ----------
    name : str
        Input text.

    Returns
    -------
    set of str
        Distinct alphanumeric tokens.
    """
    return set(re.findall(r"[^\W_]+", name))


def _sort_key(token):
    """Order words alphabetically, breaking case ties with lowercase first.

    Parameters
    ----------
    token : str
        Word to order.

    Returns
    -------
    tuple of str
        Case-insensitive sort key with a deterministic tie breaker.
    """
    return token.lower(), token.swapcase()


def _token_set_ratio(left, right):
    """Compare the shared tokens and each complete name with shared tokens first.

    Parameters
    ----------
    left : set of str
        Distinct tokens from the first name.
    right : set of str
        Distinct tokens from the second name.

    Returns
    -------
    float
        Largest similarity among the two full names and their common prefix.
    """
    if not left or not right:
        return 0.0
    common = sorted(left & right, key=_sort_key)
    a = " ".join(common + sorted(left - right, key=_sort_key))
    b = " ".join(common + sorted(right - left, key=_sort_key))
    # The common text is a prefix of each string, so the edit cost is just
    # the length of the suffix. The shorter name gives the larger ratio.
    prefix = len(" ".join(common)) / min(len(a), len(b))
    # Use one-byte indexing for ASCII and character indexing for Unicode.
    if a.isascii() and b.isascii():
        return max(prefix, _edit_similarity(a.encode(), b.encode()))
    return max(prefix, _edit_similarity(a, b))


def token_set_similarity(values_a: Sequence[str], values_b: Sequence[str]) -> np.ndarray:
    """Return a matrix of text similarities for all A and B row pairs.

    Parameters
    ----------
    values_a, values_b : sequence of str
        One text value per row in each file. Comparison is case-sensitive.
        Punctuation separates words. Word order and repetitions are ignored.

    Returns
    -------
    ndarray of float, shape (len(values_a), len(values_b))
        ``scores[a, b]`` is the similarity of A row ``a`` and B row ``b``,
        from 0 to 1. A nonempty set of words scores 1 against any set
        containing all of them. Text with no letters or digits scores 0.

    Notes
    -----
    For partial matches, the score is the larger of the normalized edit
    similarity with shared words first and the fraction of the shorter
    text covered by the shared words. Swapping adjacent characters counts
    as one edit.

    Examples
    --------
    >>> from linkage.preprocessing import token_set_similarity
    >>> token_set_similarity(["River Bank"], ["Bank, River", "XYZ"]).tolist()
    [[1.0, 0.0]]
    """
    left = [_tokens(value) for value in values_a]
    right = [_tokens(value) for value in values_b]
    return np.array([[_token_set_ratio(a, b) for b in right] for a in left]).reshape(
        len(left), len(right)
    )


def _trigrams(text):
    """Extract overlapping groups of three characters from a string.

    Parameters
    ----------
    text : str
        Text to lowercase and split on whitespace before rejoining with
        one space between words.

    Returns
    -------
    set of str
        Distinct three-character strings. For example, "Bank" gives
        {"ban", "ank"}. Strings shorter than three characters give an empty set.
    """
    text = " ".join(text.lower().split())
    return {text[i:i + 3] for i in range(len(text) - 2)}


def trigram_candidates(values_a: Sequence[str], values_b: Sequence[str], top_k: int = 10, *,
                       known_links: ArrayLike | None = None,
                       groups: ArrayLike | None = None) -> list[list[int]]:
    """Return candidate B row indices for each A row based on text similarity.

    Pass the result as ``candidates`` to ``link`` to rule out all other pairs.
    The score is the Dice similarity of sets of overlapping three-character
    strings, ignoring case and collapsing repeated whitespace.

    Parameters
    ----------
    values_a, values_b : sequence of str
        One text value per row in each file.
    top_k : int, default 10
        Keep the best ``top_k`` eligible matches and all ties at the cutoff.
        Must be positive. If fewer than ``top_k`` scores are positive, all
        eligible B rows are included.
    known_links : array_like of int, shape (len(values_a),), optional
        Fixed zero-based B index for each A row, or ``-1`` for an unknown
        match. Fixed partners are reserved for their known A rows.
    groups : array_like of int, shape (len(values_a),), optional
        Pool the candidate lists of unknown A rows with the same group
        label. By default each row keeps its own list.

    Returns
    -------
    list of list of int
        One list per A row, sorted by B index. A fixed row has just its
        known partner. Ties and pooling can produce more than ``top_k`` entries.

    Notes
    -----
    The lists may exclude a true match or leave too few distinct B rows
    to match every A row. Pass the same ``known_links`` and ``groups`` to
    ``link`` when fitting the model.

    Examples
    --------
    >>> from linkage.preprocessing import trigram_candidates
    >>> trigram_candidates(["Bank", "School"], ["SCHOOL", "Bank", "BANK"], top_k=1)
    [[1, 2], [0]]
    """
    from collections import Counter, defaultdict
    from heapq import nlargest
    from .engine import _fixed_links, _row_vector

    if not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    n_a, n_b = len(values_a), len(values_b)
    fixed = _fixed_links(known_links, n_a, n_b).tolist()
    labels = range(n_a) if groups is None else _row_vector(groups, n_a, "groups").tolist()

    reserved = set(fixed)
    index = defaultdict(list)
    sizes = {}
    for b, name in enumerate(values_b):
        if b in reserved:
            continue
        tokens = _trigrams(name)
        sizes[b] = len(tokens)
        for token in tokens:
            index[token].append(b)

    shared = defaultdict(set)
    for a, name in enumerate(values_a):
        if fixed[a] >= 0:
            continue
        selected = shared[labels[a]]
        tokens = _trigrams(name)
        counts = Counter(b for token in tokens for b in index.get(token, ()))
        if len(counts) < top_k:
            selected.update(sizes)
            continue
        scores = {b: 2 * count / (len(tokens) + sizes[b]) for b, count in counts.items()}
        cutoff = nlargest(top_k, scores.values())[-1]
        selected.update(b for b, score in scores.items() if score >= cutoff)
    return [[b] if b >= 0 else sorted(shared[labels[a]]) for a, b in enumerate(fixed)]
