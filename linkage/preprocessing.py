"""Prepare record fields, pairwise comparisons and candidates for linkage models."""

from collections.abc import Collection, Hashable, Sequence
from itertools import chain
import re

import numpy as np
from numba import njit
from numpy.typing import ArrayLike


def _missing_label(value):
    """Recognize missing scalar labels without importing a dataframe library."""
    if value is None or value is np.ma.masked:
        return True
    equal = value == value
    if isinstance(equal, (bool, np.bool_)):
        return not equal  # NaN and NaT
    if equal is value:  # pandas.NA propagates through comparisons
        return True
    raise TypeError("Labels must have scalar equality")


def encode_categories(
    values_a: Sequence[Hashable], values_b: Sequence[Hashable]
) -> tuple[np.ndarray, np.ndarray]:
    """Give equal category labels the same integer code across both files.

    Parameters
    ----------
    values_a, values_b : sequence of hashable labels
        One label per record, such as an occupation or industry code.
        Labels use Python equality. An empty string is a valid label.

    Returns
    -------
    codes_a, codes_b : ndarray of int64
        One code per row in each file, numbered from zero in order of first
        appearance in A followed by B. Missing values (None, NaN, NaT,
        pandas.NA or masked entries) get -1. Check that both codes are
        nonnegative before scoring agreement or indexing an array.

    Examples
    --------
    >>> from linkage.preprocessing import encode_categories
    >>> a, b = encode_categories(["nurse", None, "cook"], ["cook", "pilot"])
    >>> a.tolist(), b.tolist()
    ([0, -1, 1], [1, 2])
    """
    codes = {}

    def encode(values):
        if isinstance(values, (str, bytes)):
            raise TypeError("Pass a sequence with one category per record")
        result = np.full(len(values), -1, dtype=np.int64)
        for i, value in enumerate(values):
            if not _missing_label(value):
                result[i] = codes.setdefault(value, len(codes))
        return result

    return encode(values_a), encode(values_b)


def encode_sets(
    values_a: Sequence[Collection[Hashable]], values_b: Sequence[Collection[Hashable]]
) -> tuple[np.ndarray, np.ndarray]:
    """Build aligned Boolean membership matrices for records with multiple labels.

    Parameters
    ----------
    values_a, values_b : sequence of collections
        Each record holds a collection of sortable labels, such as the
        states where a company operates. Use an empty collection for known
        absence. Missing collections and missing labels are invalid.

    Returns
    -------
    flags_a, flags_b : ndarray of bool
        One row per record and one column per distinct label in the sorted
        union of both files. Repeated labels count once. The matrices are
        dense, so use this for a modest number of distinct labels.

    Examples
    --------
    >>> from linkage.preprocessing import encode_sets
    >>> a, b = encode_sets([["NY", "NJ"], []], [["CA", "NY"]])
    >>> a.tolist(), b.tolist()  # columns CA, NJ, NY
    ([[False, True, True], [False, False, False]], [[True, False, True]])
    """
    labels = set()
    for row in chain(values_a, values_b):
        if isinstance(row, (str, bytes)) or not isinstance(row, Collection):
            raise TypeError("Each record must contain a collection of labels")
        labels.update(row)
    if any(_missing_label(label) for label in labels):
        raise ValueError("Set labels cannot be missing")
    columns = {label: i for i, label in enumerate(sorted(labels))}

    def encode(rows):
        flags = np.zeros((len(rows), len(columns)), dtype=bool)
        for i, row in enumerate(rows):
            for label in row:
                flags[i, columns[label]] = True
        return flags

    return encode(values_a), encode(values_b)


def _coordinates(values, name):
    """Validate latitude/longitude pairs in degrees and convert to radians."""
    coords = np.ma.asarray(values)
    if coords.shape == (0,):
        coords = coords.reshape(0, 2)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n, 2) in latitude, longitude order")
    if coords.dtype.kind == "O":
        # Nullable dataframe columns can contain scalars that cannot be
        # converted directly to float, even when the column is numeric.
        numbers = (np.nan if _missing_label(x) else x for x in coords.flat)
        coords = np.fromiter(numbers, float, count=coords.size).reshape(coords.shape)
    else:
        coords = coords.astype(float, copy=False).filled(np.nan)
    if np.any(np.abs(coords) > [90, 180]):
        raise ValueError(f"{name} latitude must be in [-90, 90] and longitude in [-180, 180]")
    return np.radians(coords)


def haversine_distance(coords_a: ArrayLike, coords_b: ArrayLike) -> np.ndarray:
    """Return great-circle distances in kilometers for all A and B row pairs.

    Parameters
    ----------
    coords_a, coords_b : array_like, shape (n, 2)
        One (latitude, longitude) pair per record in degrees. Latitude must
        be in [-90, 90] and longitude in [-180, 180].

    Returns
    -------
    ndarray of float, shape (len(coords_a), len(coords_b))
        Distances on a sphere of radius 6,371 km. A missing or masked coordinate
        gives NaN for all pairs involving that record.

    Examples
    --------
    >>> from linkage.preprocessing import haversine_distance
    >>> haversine_distance([[0, 0]], [[0, 0], [0, 1]]).round(2).tolist()
    [[0.0, 111.19]]
    """
    a = _coordinates(coords_a, "coords_a")
    b = _coordinates(coords_b, "coords_b")
    distances = np.empty((len(a), len(b)))
    lat_b, lon_b = b.T
    cos_b = np.cos(lat_b)
    # Work one row at a time to avoid allocating additional A-by-B matrices.
    for i, (lat, lon) in enumerate(a):
        delta = np.abs(lon_b - lon)
        delta = np.minimum(delta, 2 * np.pi - delta)
        h = np.sin((lat_b - lat) / 2)**2 + np.cos(lat) * cos_b * np.sin(delta / 2)**2
        # Roundoff can put antipodal pairs just above one.
        distances[i] = 2 * 6371.0 * np.arcsin(np.sqrt(np.minimum(h, 1.0)))
    return distances


@njit
def _edit_similarity(a, b):
    """Compute normalized optimal string alignment similarity between strings.

    Parameters
    ----------
    a, b : str, bytes or ndarray
        Strings, ASCII bytes or arrays of Unicode code points.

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


@njit
def _jaro_winkler_similarity(a, b):
    """Compare two nonempty sequences of Unicode code points."""
    n, m = len(a), len(b)
    radius = max(0, max(n, m) // 2 - 1)
    matched_a = np.zeros(n, np.bool_)
    matched_b = np.zeros(m, np.bool_)
    matches = 0
    for i in range(n):
        for j in range(max(0, i - radius), min(m, i + radius + 1)):
            if not matched_b[j] and a[i] == b[j]:
                matched_a[i] = matched_b[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0

    # Compare the matched characters in their original order in each string.
    differences = 0
    j = 0
    for i in range(n):
        if matched_a[i]:
            while not matched_b[j]:
                j += 1
            differences += a[i] != b[j]
            j += 1
    transpositions = differences // 2
    score = (matches / n + matches / m + (matches - transpositions) / matches) / 3
    if score > 0.7:
        prefix = 0
        while prefix < min(4, n, m) and a[prefix] == b[prefix]:
            prefix += 1
        score += 0.1 * prefix * (1.0 - score)
    return score


def _character_scores(values_a, values_b, similarity):
    """Encode each string once for constant-time character access in Numba."""
    left = [np.fromiter(map(ord, s), np.int32, count=len(s)) for s in values_a]
    right = [np.fromiter(map(ord, s), np.int32, count=len(s)) for s in values_b]
    scores = np.zeros((len(left), len(right)))
    for i, a in enumerate(left):
        if len(a):
            for j, b in enumerate(right):
                if len(b):
                    scores[i, j] = similarity(a, b)
    return scores


def edit_similarity(values_a: Sequence[str], values_b: Sequence[str]) -> np.ndarray:
    """Compare whole strings using normalized optimal string alignment distance.

    Parameters
    ----------
    values_a, values_b : sequence of str
        One text value per row in each file. Case, punctuation and spaces count.

    Returns
    -------
    ndarray of float, shape (len(values_a), len(values_b))
        One minus the edit distance divided by the longer string length.
        Insertions, deletions, substitutions and adjacent swaps cost one
        edit each. Any pair containing an empty string scores zero.

    Examples
    --------
    >>> from linkage.preprocessing import edit_similarity
    >>> edit_similarity(["Bank"], ["Bank", "Bakn"]).tolist()
    [[1.0, 0.75]]
    """
    return _character_scores(values_a, values_b, _edit_similarity)


def jaro_winkler_similarity(values_a: Sequence[str], values_b: Sequence[str]) -> np.ndarray:
    """Return Jaro–Winkler similarities for all A and B row pairs.

    Parameters
    ----------
    values_a, values_b : sequence of str
        One text value per row in each file. Case, punctuation and spaces count.

    Returns
    -------
    ndarray of float, shape (len(values_a), len(values_b))
        Scores from 0 to 1. Jaro scores above 0.7 receive a prefix boost
        of 0.1 times the remaining gap to 1 per shared initial character,
        up to four characters. Any pair containing an empty string scores zero.

    Examples
    --------
    >>> from linkage.preprocessing import jaro_winkler_similarity
    >>> jaro_winkler_similarity(["MARTHA"], ["MARHTA"]).round(4).tolist()
    [[0.9611]]
    """
    return _character_scores(values_a, values_b, _jaro_winkler_similarity)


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
