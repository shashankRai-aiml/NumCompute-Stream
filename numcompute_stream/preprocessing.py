"""Streaming preprocessors: the NumCompute transformers plus partial_fit.

Each class extends its NumCompute version, so fit, transform and
fit_transform behave exactly as before. partial_fit(X_chunk) updates the
learned values one chunk at a time:

* StandardScaler keeps a running mean and variance (parallel Welford merge).
* MinMaxScaler keeps a running min and max.
* SimpleImputer keeps running sums (mean), category counts (most_frequent)
  or a sliding window of recent values (median).
* OneHotEncoder adds categories as they first appear, appending them so the
  existing output columns keep their positions.
"""

import numpy as np

from numcompute import preprocessing as base
from numcompute.preprocessing import _check_numeric, _missing_mask, _safe_scale

from .stats import StreamingStats, _chunk_moments, merge_moments

__all__ = ["StandardScaler", "MinMaxScaler", "SimpleImputer", "OneHotEncoder"]


def _check_width(model, X):
    if hasattr(model, "n_features_in_") and X.shape[1] != model.n_features_in_:
        raise ValueError(
            f"chunk has {X.shape[1]} features, but {type(model).__name__} has seen "
            f"{model.n_features_in_}"
        )


class StandardScaler(base.StandardScaler):
    """StandardScaler whose mean and variance can be updated chunk by chunk.

    partial_fit merges each chunk's count, mean and sum of squared deviations
    into the running totals, so after any sequence of chunks the result equals
    fitting on all of them at once. NaNs are ignored.

    Complexity
    ----------
    partial_fit: O(m * d) time and space for an m-row chunk; O(d) state.

    Examples
    --------
    >>> import numpy as np
    >>> s = StandardScaler().partial_fit([[1.0], [3.0]]).partial_fit([[5.0], [7.0]])
    >>> s.mean_, s.scale_.round(4)
    (array([4.]), array([2.2361]))
    """

    def fit(self, X, y=None):
        """Fit from scratch on X (forgets earlier chunks); return self."""
        self.__dict__.pop("n_features_in_", None)
        return self.partial_fit(X)

    def partial_fit(self, X, y=None):
        """Update the running mean and variance with one chunk; return self.

        Parameters
        ----------
        X : array_like, shape (m, n_features)
        y : ignored

        Raises
        ------
        ValueError
            If the chunk is not 2-D, contains inf, or its width changes.
        """
        X = _check_numeric(X)
        _check_width(self, X)
        if not hasattr(self, "n_features_in_"):
            d = X.shape[1]
            self.n_features_in_ = d
            self.n_samples_seen_ = np.zeros(d, dtype=np.int64)
            self._running_mean = np.zeros(d)
            self._m2 = np.zeros(d)
        count, mean, m2 = _chunk_moments(X)
        self.n_samples_seen_, self._running_mean, self._m2 = merge_moments(
            self.n_samples_seen_, self._running_mean, self._m2, count, mean, m2
        )
        self.var_ = self._m2 / np.maximum(self.n_samples_seen_, 1)
        d = self.n_features_in_
        self.mean_ = self._running_mean.copy() if self.with_mean else np.zeros(d)
        std = np.sqrt(self.var_)
        self.scale_ = _safe_scale(std, self._running_mean) if self.with_std else np.ones(d)
        return self


class MinMaxScaler(base.MinMaxScaler):
    """MinMaxScaler whose min and max are updated chunk by chunk.

    Examples
    --------
    >>> import numpy as np
    >>> s = MinMaxScaler().partial_fit([[2.0], [4.0]]).partial_fit([[0.0]])
    >>> s.transform([[1.0], [4.0]]).ravel()
    array([0.25, 1.  ])
    """

    def fit(self, X, y=None):
        """Fit from scratch on X (forgets earlier chunks); return self."""
        self.__dict__.pop("n_features_in_", None)
        return self.partial_fit(X)

    def partial_fit(self, X, y=None):
        """Widen the running min/max with one chunk; return self.

        Complexity
        ----------
        O(m * d) time for an m-row chunk; O(d) state.
        """
        self._range()
        X = _check_numeric(X)
        _check_width(self, X)
        if not hasattr(self, "n_features_in_"):
            self.n_features_in_ = X.shape[1]
            self.data_min_ = np.full(X.shape[1], np.nan)
            self.data_max_ = np.full(X.shape[1], np.nan)
        valid = ~np.isnan(X)
        chunk_min = np.where(valid, X, np.inf).min(axis=0, initial=np.inf)
        chunk_max = np.where(valid, X, -np.inf).max(axis=0, initial=-np.inf)
        has = valid.any(axis=0)
        self.data_min_ = np.where(has, np.fmin(self.data_min_, chunk_min), self.data_min_)
        self.data_max_ = np.where(has, np.fmax(self.data_max_, chunk_max), self.data_max_)
        seen = ~np.isnan(self.data_min_)
        # Same overflow-safe half range the NumCompute transform expects.
        self._half_range = np.where(
            seen, np.nan_to_num(self.data_max_) / 2 - np.nan_to_num(self.data_min_) / 2, 0.0
        )
        with np.errstate(over="ignore"):
            self.data_range_ = self.data_max_ - self.data_min_
        return self


class SimpleImputer(base.SimpleImputer):
    """SimpleImputer whose fill values are updated chunk by chunk.

    Parameters
    ----------
    strategy, fill_value, missing_values
        As in NumCompute's SimpleImputer.
    window : int, default 10_000
        For strategy="median": number of recent rows used to estimate the
        median (an exact running median would need every value ever seen).

    Notes
    -----
    A column with no observed value yet has statistic NaN, so its missing
    entries stay missing until a later chunk provides data.

    Examples
    --------
    >>> import numpy as np
    >>> imp = SimpleImputer().partial_fit([[1.0], [np.nan]]).partial_fit([[5.0]])
    >>> imp.transform([[np.nan]])
    array([[3.]])
    """

    def __init__(self, strategy="mean", fill_value=None, missing_values=np.nan, window=10_000):
        super().__init__(strategy=strategy, fill_value=fill_value, missing_values=missing_values)
        self.window = window

    def fit(self, X, y=None):
        """Fit from scratch on X (forgets earlier chunks); return self."""
        self.__dict__.pop("n_features_in_", None)
        return self.partial_fit(X)

    def partial_fit(self, X, y=None):
        """Update the fill values with one chunk; return self.

        Complexity
        ----------
        mean/constant: O(m * d). most_frequent: O(d * m log m) plus a loop over
        the distinct values of each column. median: O(w log w * d) for window w.
        """
        X = self._validate(X)
        _check_width(self, X)
        mask = _missing_mask(X, self.missing_values)
        first = not hasattr(self, "n_features_in_")
        if first:
            self.n_features_in_ = X.shape[1]
        if self.strategy == "mean":
            if first:
                self._sum = np.zeros(X.shape[1])
                self._count = np.zeros(X.shape[1], dtype=np.int64)
            self._sum += np.where(mask, 0.0, X).sum(axis=0)
            self._count += (~mask).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                self.statistics_ = np.where(self._count > 0, self._sum / self._count, np.nan)
        elif self.strategy == "median":
            if first:
                self._window = StreamingStats(window=self.window)
            self._window.update_stats(np.where(mask, np.nan, X))
            self.statistics_ = self._window.quantile(0.5)
        elif self.strategy == "constant":
            self.statistics_ = self._constant_fill(X)
        else:
            if first:
                self._counts = [dict() for _ in range(X.shape[1])]
            # Loop over features; each column is counted with np.unique.
            for j, counts in enumerate(self._counts):
                values, n = np.unique(X[~mask[:, j], j], return_counts=True)
                for value, k in zip(values.tolist(), n.tolist()):
                    counts[value] = counts.get(value, 0) + k
            # Most common value; ties go to the smallest value, as in NumCompute.
            modes = [min(c, key=lambda v: (-c[v], v)) if c else np.nan for c in self._counts]
            complete = all(self._counts) and X.dtype.kind in "USf"
            self.statistics_ = np.array(modes, dtype=X.dtype if complete else object)
        return self


class OneHotEncoder(base.OneHotEncoder):
    """OneHotEncoder that learns new categories chunk by chunk.

    New categories are appended after the ones already known, so existing
    output columns never move. Note that the output width grows when a new
    category appears; a model downstream must be able to handle that, or the
    categories can be fixed up front with ``categories``.

    Parameters
    ----------
    handle_unknown : {"error", "ignore"}, default "error"
    categories : list of array_like or None, default None
        Fixed categories per column. When given, partial_fit only checks the
        width and never adds categories.

    Examples
    --------
    >>> import numpy as np
    >>> enc = OneHotEncoder().partial_fit([["b"], ["a"]]).partial_fit([["c"], ["a"]])
    >>> [c.tolist() for c in enc.categories_]
    [['a', 'b', 'c']]
    >>> enc.transform([["c"]])
    array([[0., 0., 1.]])
    """

    def __init__(self, handle_unknown="error", categories=None):
        super().__init__(handle_unknown=handle_unknown)
        self.categories = categories

    def fit(self, X, y=None):
        """Fit from scratch on X (forgets earlier chunks); return self."""
        self.__dict__.pop("n_features_in_", None)
        return self.partial_fit(X)

    def partial_fit(self, X, y=None):
        """Add categories first seen in this chunk; return self."""
        X = self._validate(X)
        _check_width(self, X)
        if not hasattr(self, "n_features_in_"):
            self.n_features_in_ = X.shape[1]
            if self.categories is not None:
                if len(self.categories) != X.shape[1]:
                    raise ValueError(
                        f"categories has {len(self.categories)} entries for {X.shape[1]} columns"
                    )
                self.categories_ = [np.asarray(c) for c in self.categories]
                return self
            self.categories_ = [np.unique(X[:, j]) for j in range(X.shape[1])]
            return self
        if self.categories is not None:
            return self
        for j, known in enumerate(self.categories_):
            seen = np.unique(X[:, j])
            new = seen[~np.isin(seen, known)]
            if new.size:
                self.categories_[j] = np.concatenate([known, new])
        return self