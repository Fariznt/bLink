"""Prepare raw record fields for the data argument of linkage.link."""

import re

import numpy as np
from numba import njit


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


def token_set_similarity(values_a, values_b):
    """Compare every pair of strings using case-sensitive token sets.

    Parameters
    ----------
    values_a, values_b : sequence of str
        Text fields in each file. Punctuation and repeated tokens are ignored.

    Returns
    -------
    ndarray of float, shape (len(values_a), len(values_b))
        Similarities in [0, 1]. A token subset scores one. A string without
        alphanumeric tokens scores zero. Other pairs use normalized edit
        similarity with shared tokens first, including adjacent transpositions.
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


def trigram_candidates(values_a, values_b, top_k=10, *, known_links=None, groups=None):
    """Find the B rows whose text most closely matches each A row.

    Compare sets of three-character strings, ignoring case and repeated
    whitespace. The score is twice the number of shared strings divided
    by the sum of the two set sizes (Dice similarity).

    Parameters
    ----------
    values_a, values_b : sequence of str
        One text value per row of each file.
    top_k : int, default 10
        Keep the highest-scoring B rows, including ties for the last place.
        If fewer than this many B rows share any three-character string,
        all remaining B rows tie at zero and are included.
    known_links : array_like of int, shape (n_a,), optional
        Fixed B index or -1 per A row. A fixed B cannot appear in an
        unknown row's list. By default all links are unknown.
    groups : array_like of int, shape (n_a,), optional
        Give unknown rows in the same group all candidates found for any
        of them. By default each row keeps its own candidates.

    Returns
    -------
    list of list of int
        Allowed B indices per A row, sorted by index. A known link gives
        a one-element list. Pass the result to ``link(candidates=...)``.

    Notes
    -----
    A true match can fall outside the selected rows. The lists can also
    leave several A rows competing for too few distinct B partners.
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
