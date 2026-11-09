"""Chunk-wise statistics for streams.

StreamingStats keeps per-column statistics that are updated one chunk at a
time with update_stats(X_chunk):

* count, mean and population variance over everything seen so far, merged with
  the parallel form of Welford's algorithm (Chan et al.), so no raw data is kept;
* running min and max;
* quantiles and histograms over a sliding window of the most recent rows
  (or, for histograms, cumulative counts over fixed bin edges).

NaNs are ignored per column, so a column that is missing in one chunk keeps
the statistics it already has.
"""

from collections import deque

import numpy as np

from numcompute.utils import check_array

__all__ = ["StreamingStats", "merge_moments"]


def merge_moments(count_a, mean_a, m2_a, count_b, mean_b, m2_b):
    """Combine two sets of (count, mean, M2) per column into one.

    M2 is the sum of squared deviations from the mean, so variance = M2 / count.
    This is the parallel version of Welford's update (Chan, Golub and LeVeque).

    Parameters
    ----------
    count_a, mean_a, m2_a : ndarray, shape (n_features,)
        Statistics of the data seen so far.
    count_b, mean_b, m2_b : ndarray, shape (n_features,)
        Statistics of the new chunk.

    Returns
    -------
    count, mean, m2 : ndarray, shape (n_features,)
        Statistics of both parts together. Columns with no data keep mean 0.

    Complexity
    ----------
    Time and space O(n_features).

    Examples
    --------
    >>> import numpy as np
    >>> c, m, s = merge_moments(np.array([2]), np.array([1.5]), np.array([0.5]),
    ...                         np.array([2]), np.array([3.5]), np.array([0.5]))
    >>> c, m, s / c
    (array([4]), array([2.5]), array([1.25]))
    """
    count = count_a + count_b
    safe = np.where(count > 0, count, 1)
    delta = mean_b - mean_a
    mean = mean_a + delta * (count_b / safe)
    m2 = m2_a + m2_b + delta**2 * (count_a * count_b / safe)
    return count, mean, m2


def _chunk_moments(X):
    """Non-NaN count, mean and M2 of every column of one chunk."""
    valid = ~np.isnan(X)
    count = valid.sum(axis=0)
    safe = np.maximum(count, 1)
    mean = np.where(valid, X, 0.0).sum(axis=0) / safe
    m2 = (np.where(valid, X - mean, 0.0) ** 2).sum(axis=0)
    return count, mean, m2


class StreamingStats:
    """Per-column statistics updated one chunk at a time.

    Parameters
    ----------
    window : int or None, default 10_000
        How many of the most recent rows to keep for quantiles (and for
        histograms when ``hist_range`` is None). None keeps every row.
    bins : int, default 10
        Number of histogram bins.
    hist_range : (float, float) or None, default None
        Fixed histogram edges. When given, histogram counts are cumulative over
        the whole stream; otherwise the histogram describes the window.

    Attributes
    ----------
    n_seen_ : ndarray of int, shape (n_features,)
        Non-NaN values seen per column.
    n_chunks_ : int
        Number of chunks processed.
    min_, max_ : ndarray, shape (n_features,)
        Running min and max (NaN until a column has data).
    n_features_in_ : int

    Raises
    ------
    ValueError
        Bad window/bins/hist_range, infinite values, or chunks whose number of
        columns changes.

    Complexity
    ----------
    update_stats: O(m * d) for an m-row chunk. Memory O(window * d).

    Examples
    --------
    >>> import numpy as np
    >>> s = StreamingStats()
    >>> _ = s.update_stats([[1.0], [2.0]]).update_stats([[3.0], [4.0]])
    >>> s.mean_, s.var_
    (array([2.5]), array([1.25]))
    """

    def __init__(self, window=10_000, bins=10, hist_range=None):
        if window is not None and (not isinstance(window, (int, np.integer)) or window < 1):
            raise ValueError(f"window must be a positive int or None; got {window!r}")
        if not isinstance(bins, (int, np.integer)) or bins < 1:
            raise ValueError(f"bins must be a positive int; got {bins!r}")
        if hist_range is not None:
            lo, hi = (float(v) for v in hist_range)
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError(f"hist_range must be finite with min < max; got {hist_range!r}")
        self.window = window
        self.bins = bins
        self.hist_range = hist_range
        self.reset()

    def reset(self):
        """Forget everything seen so far; return self."""
        self.n_chunks_ = 0
        self._rows = deque()
        self._rows_kept = 0
        for name in ("n_features_in_", "n_seen_", "_mean", "_m2", "min_", "max_",
                     "_hist_counts"):
            self.__dict__.pop(name, None)
        return self

    def update_stats(self, X_chunk):
        """Add one chunk to the statistics.

        Parameters
        ----------
        X_chunk : array_like, shape (m, n_features) or (m,)
            A 1-D chunk is treated as a single column. NaNs are ignored.

        Returns
        -------
        self : StreamingStats
        """
        X = check_array(X_chunk, dtype=np.float64, allow_inf=False)
        if X.ndim == 1:
            X = X[:, np.newaxis]
        if X.ndim != 2:
            raise ValueError(f"X_chunk must be 1-D or 2-D; got shape {X.shape}")
        if not hasattr(self, "n_features_in_"):
            d = X.shape[1]
            self.n_features_in_ = d
            self.n_seen_ = np.zeros(d, dtype=np.int64)
            self._mean = np.zeros(d)
            self._m2 = np.zeros(d)
            self.min_ = np.full(d, np.nan)
            self.max_ = np.full(d, np.nan)
            if self.hist_range is not None:
                self._hist_counts = np.zeros((d, self.bins), dtype=np.int64)
        elif X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"chunk has {X.shape[1]} columns, but earlier chunks had {self.n_features_in_}"
            )
        if X.shape[0] == 0:
            return self

        count, mean, m2 = _chunk_moments(X)
        self.n_seen_, self._mean, self._m2 = merge_moments(
            self.n_seen_, self._mean, self._m2, count, mean, m2
        )
        valid = ~np.isnan(X)
        has = valid.any(axis=0)
        chunk_min = np.where(valid, X, np.inf).min(axis=0)
        chunk_max = np.where(valid, X, -np.inf).max(axis=0)
        self.min_ = np.where(has, np.fmin(self.min_, chunk_min), self.min_)
        self.max_ = np.where(has, np.fmax(self.max_, chunk_max), self.max_)

        if self.hist_range is not None:
            edges = np.linspace(*self.hist_range, self.bins + 1)
            # Bin index per value; values outside the range are not counted.
            idx = np.searchsorted(edges, X, side="right") - 1
            idx[X == edges[-1]] = self.bins - 1  # right edge belongs to the last bin
            inside = valid & (idx >= 0) & (idx < self.bins)
            cols = np.broadcast_to(np.arange(X.shape[1]), X.shape)
            np.add.at(self._hist_counts, (cols[inside], idx[inside]), 1)

        self._rows.append(X)
        self._rows_kept += X.shape[0]
        self._trim_window()
        self.n_chunks_ += 1
        return self

    # Same method under the names the other streaming components use.
    update = update_stats

    def partial_fit(self, X_chunk, y=None):
        """Alias of update_stats so StreamingStats can sit in a pipeline."""
        return self.update_stats(X_chunk)

    def _trim_window(self):
        if self.window is None:
            return
        while self._rows_kept - self._rows[0].shape[0] >= self.window:
            self._rows_kept -= self._rows.popleft().shape[0]
        extra = self._rows_kept - self.window
        if extra > 0:
            self._rows[0] = self._rows[0][extra:]
            self._rows_kept -= extra

    def _check_started(self):
        if not hasattr(self, "n_features_in_"):
            raise ValueError("no data yet; call update_stats first")

    @property
    def mean_(self):
        """Running mean per column (NaN for a column with no data)."""
        self._check_started()
        return np.where(self.n_seen_ > 0, self._mean, np.nan)

    @property
    def var_(self):
        """Running population variance per column (NaN for a column with no data)."""
        self._check_started()
        return np.where(self.n_seen_ > 0, self._m2 / np.maximum(self.n_seen_, 1), np.nan)

    @property
    def std_(self):
        """Running population standard deviation per column."""
        return np.sqrt(self.var_)

    def window_data(self):
        """Return the rows currently in the window, shape (rows_kept, n_features)."""
        self._check_started()
        if not self._rows:
            return np.empty((0, self.n_features_in_))
        return np.vstack(list(self._rows))

    def quantile(self, q):
        """Quantiles of each column over the window, ignoring NaNs.

        Parameters
        ----------
        q : float or array_like of float in [0, 1]

        Returns
        -------
        out : ndarray, shape (n_features,) or (len(q), n_features)
            NaN for a column with no data in the window.

        Complexity
        ----------
        O(w log w * d) for w rows in the window.
        """
        q_arr = np.asarray(q, dtype=np.float64)
        if np.any((q_arr < 0) | (q_arr > 1)) or np.any(np.isnan(q_arr)):
            raise ValueError(f"q must be in [0, 1]; got {q!r}")
        data = self.window_data()
        out = np.full(q_arr.shape + (self.n_features_in_,), np.nan)
        has = (~np.isnan(data)).any(axis=0)
        if has.any():
            out[..., has] = np.nanquantile(data[:, has], q_arr, axis=0)
        return out

    def histogram(self, feature=0):
        """Histogram of one column.

        Cumulative over the whole stream when ``hist_range`` was given,
        otherwise over the window (with edges from the window's min and max).

        Returns
        -------
        counts : ndarray of int, shape (bins,)
        edges : ndarray, shape (bins + 1,)
        """
        self._check_started()
        if not -self.n_features_in_ <= feature < self.n_features_in_:
            raise ValueError(f"feature {feature} out of range for {self.n_features_in_} columns")
        if self.hist_range is not None:
            return self._hist_counts[feature].copy(), np.linspace(*self.hist_range, self.bins + 1)
        column = self.window_data()[:, feature]
        column = column[~np.isnan(column)]
        if column.size == 0:
            return np.zeros(self.bins, dtype=np.int64), np.linspace(0.0, 1.0, self.bins + 1)
        lo, hi = column.min(), column.max()
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        return np.histogram(column, bins=self.bins, range=(lo, hi))