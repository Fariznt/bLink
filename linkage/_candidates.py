"""Check which B rows each A row can use and assign distinct starting partners."""

from collections import deque

import numpy as np


def candidate_rows(candidates, fixed, n_b):
    """Check each A row's list and remove B rows reserved by known links.

    Parameters
    ----------
    candidates : sequence of integer sequences or None
        Allowed B indices for each A row. None allows all pairs.
    fixed : ndarray of int, shape (n_a,)
        Known B index for each A row, or -1 for an unknown link.
    n_b : int
        Number of rows in file B.

    Returns
    -------
    list of ndarray of int or None
        Sorted, unique B indices per A row. A fixed row keeps only its
        known partner. Returns None when no lists were supplied.

    Raises
    ------
    ValueError
        A list is missing, empty, contains an invalid index, excludes a
        known partner or leaves an unknown row with no available partner.
    """
    if candidates is None:
        return None
    if len(candidates) != len(fixed):
        raise ValueError("candidates must contain one list per A row")
    reserved = set(fixed[fixed >= 0].tolist())
    rows = []
    for a, (values, known) in enumerate(zip(candidates, fixed.tolist())):
        # A set checks duplicates and removes reserved partners without
        # allocating several temporary arrays for each short list.
        if isinstance(values, np.ndarray):
            if values.ndim != 1 or values.dtype.kind not in 'iu':
                raise ValueError(f"candidates[{a}] must contain valid B indices")
            values = values.tolist()
        try:
            indices = iter(values)
        except TypeError:
            raise ValueError(f"candidates[{a}] must be a sequence of B indices") from None
        row = set()
        for b in indices:
            if type(b) is not int and not isinstance(b, np.integer):
                raise ValueError(f"candidates[{a}] must contain integer B indices")
            if not 0 <= b < n_b:
                raise ValueError(f"candidates[{a}] must contain valid B indices")
            row.add(int(b))
        if not row:
            raise ValueError(f"candidates[{a}] must contain valid B indices")
        if known >= 0:
            if known not in row:
                raise ValueError(f"candidates[{a}] excludes its known link")
            rows.append(fixed[a:a+1])
        else:
            row.difference_update(reserved)
            if not row:
                raise ValueError(f"candidates[{a}] contains only reserved B rows")
            rows.append(np.array(sorted(row), dtype=np.int64))
    return rows


def match(rows, links, unknown, n_b, rng):
    """Match the unknown A rows in place and return the inverse assignment.

    If all of a row's candidates are taken, search for a way to move
    earlier assignments to other allowed partners. Known links stay fixed.

    Parameters
    ----------
    rows : list of ndarray of int
        Allowed B indices per A row, as returned by ``candidate_rows``.
    links : ndarray of int, shape (n_a,)
        Starting links. The function replaces each -1 with a B index.
    unknown : ndarray of int
        Indices of the A rows that need partners.
    n_b : int
        Number of rows in file B.
    rng : numpy.random.Generator
        Randomizes the order of A rows and their candidate lists.

    Returns
    -------
    owner : ndarray of int, shape (n_b,)
        For each eligible B row, the A row holding it or -1 if free.
        Known partners were removed from every unknown row's candidates.

    Raises
    ------
    ValueError
        No assignment can give every A row a different allowed B row.
    """
    owner = np.full(n_b, -1, dtype=np.int64)
    # Use the starting A index as a search marker to avoid clearing seen.
    seen = np.full(n_b, -1, dtype=np.int64)
    parent = np.empty(n_b, dtype=np.int64)
    for root in rng.permutation(unknown):
        queue = deque([root])
        while queue:
            a = queue.popleft()
            for b in rng.permutation(rows[a]):
                if seen[b] == root:
                    continue
                seen[b] = root
                parent[b] = a
                if owner[b] == -1:
                    break
                queue.append(owner[b])
            else:
                continue
            # Follow the previous links back from the free B to the root.
            while b != -1:
                a = parent[b]
                owner[b] = a
                links[a], b = b, links[a]
            break
        else:
            raise ValueError("candidates and known links admit no complete one-to-one matching")
    return owner
