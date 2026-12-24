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
