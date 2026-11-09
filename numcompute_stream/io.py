"""CSV loading for streams.

Re-exports NumCompute's readers (load_csv, load_csv_chunks, read_header) and
adds iter_chunks, which cuts in-memory arrays into consecutive chunks to
simulate a stream.
"""

import numpy as np

from numcompute.io import load_csv, load_csv_chunks, read_header
from numcompute.utils import check_same_length

__all__ = ["load_csv", "load_csv_chunks", "read_header", "iter_chunks"]


def iter_chunks(X, y=None, chunk_size=100):
    """Yield consecutive chunks of X (and y) in order.

    Parameters
    ----------
    X : array_like, shape (n, ...)
    y : array_like, shape (n,), optional
    chunk_size : int, default 100
        Rows per chunk; the last chunk may be shorter.

    Yields
    ------
    X_chunk or (X_chunk, y_chunk)

    Raises
    ------
    ValueError
        If chunk_size < 1 or X and y differ in length.

    Complexity
    ----------
    O(1) per chunk (slices are views, nothing is copied).

    Examples
    --------
    >>> [c.tolist() for c in iter_chunks([1, 2, 3, 4, 5], chunk_size=2)]
    [[1, 2], [3, 4], [5]]
    """
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive int; got {chunk_size!r}")
    X = np.asarray(X)
    if y is not None:
        y = np.asarray(y)
        check_same_length(X, y)
    for start in range(0, X.shape[0], chunk_size):
        stop = start + chunk_size
        yield X[start:stop] if y is None else (X[start:stop], y[start:stop])