"""Decision tree classifier with buffered streaming retraining.

DecisionTreeClassifier grows a binary tree top-down. At each node it tries
every allowed feature and every threshold between two different sorted values,
and keeps the split with the lowest weighted child impurity (Gini or entropy).
Growth stops at max_depth, when a node is pure, has fewer than
min_samples_split samples, or no split lowers the impurity.

The best-split search is vectorised: all candidate features are sorted at once,
class counts on the left of every cut come from one cumulative sum, and the
impurity of every (cut, feature) pair is computed in a single array operation.
A pure-Python version (splitter="loop") is kept for benchmarking.

Streaming: partial_fit appends each chunk to a buffer. When the buffer holds
at least buffer_size samples the tree is retrained on the buffer, which is then
cleared. Between retrains predict uses the most recently trained tree.
"""

import time

import numpy as np

from numcompute.pipeline import BaseEstimator
from numcompute.utils import check_array, check_labels, check_same_length

__all__ = ["DecisionTreeClassifier", "impurity"]

_LEAF = -1


def impurity(counts, criterion="gini"):
    """Impurity of class-count vectors along the last axis.

    Parameters
    ----------
    counts : array_like, shape (..., n_classes)
        Class counts (any non-negative numbers).
    criterion : {"gini", "entropy"}

    Returns
    -------
    out : ndarray, shape (...)
        Gini = 1 - sum(p^2); entropy = -sum(p log2 p), with 0 log 0 = 0.
        Empty count vectors give 0.

    Complexity
    ----------
    O(size of counts).

    Examples
    --------
    >>> impurity([[5, 5], [10, 0]])
    array([0.5, 0. ])
    >>> float(impurity([5, 5], "entropy"))
    1.0
    """
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.where(total > 0, total, 1.0)
    empty = total[..., 0] == 0
    if criterion == "gini":
        return np.where(empty, 0.0, 1.0 - (p**2).sum(axis=-1))
    if criterion == "entropy":
        logp = np.log2(np.where(p > 0, p, 1.0))
        return np.where(empty, 0.0, -(p * logp).sum(axis=-1))
    raise ValueError(f"criterion must be 'gini' or 'entropy'; got {criterion!r}")


def _best_split_vectorised(X, y, n_classes, criterion):
    """Best (feature, threshold, weighted impurity) over all columns of X.

    X has shape (n, d) with no NaN, y holds class indices 0..k-1. Returns
    (None, None, inf) when no column has two different values.
    """
    n, d = X.shape
    order = np.argsort(X, axis=0, kind="stable")
    xs = np.take_along_axis(X, order, axis=0)
    ys = y[order]                                            # (n, d)
    onehot = np.eye(n_classes)[ys]                           # (n, d, k)
    left = np.cumsum(onehot, axis=0)[:-1]                    # cut after row i: (n-1, d, k)
    right = left[-1:] + onehot[-1:] - left                   # totals minus left
    n_left = np.arange(1, n)[:, None]                        # (n-1, 1)
    score = (n_left * impurity(left, criterion)
             + (n - n_left) * impurity(right, criterion)) / n
    # Only cut between two different values, so tied values stay together.
    score[xs[1:] == xs[:-1]] = np.inf
    # First minimum in (feature, cut) order, the same tie rule as the loop version.
    j, i = np.unravel_index(np.argmin(score.T), score.T.shape)
    if not np.isfinite(score[i, j]):
        return None, None, np.inf
    return int(j), _midpoint(xs[i, j], xs[i + 1, j]), float(score[i, j])


def _best_split_loop(X, y, n_classes, criterion):
    """Same result as _best_split_vectorised, written with plain Python loops."""
    n, d = X.shape
    best = (None, None, np.inf)
    for j in range(d):
        order = sorted(range(n), key=lambda r: X[r, j])
        total = [0] * n_classes
        for r in order:
            total[y[r]] += 1
        left = [0] * n_classes
        for pos in range(n - 1):
            left[y[order[pos]]] += 1
            a, b = X[order[pos], j], X[order[pos + 1], j]
            if a == b:
                continue
            right = [t - lc for t, lc in zip(total, left)]
            n_l = pos + 1
            s = (n_l * _impurity_list(left, criterion)
                 + (n - n_l) * _impurity_list(right, criterion)) / n
            if s < best[2]:
                best = (j, _midpoint(a, b), s)
    return best


def _impurity_list(counts, criterion):
    total = sum(counts)
    if total == 0:
        return 0.0
    ps = [c / total for c in counts]
    if criterion == "gini":
        return 1.0 - sum(p * p for p in ps)
    return -sum(p * np.log2(p) for p in ps if p > 0)


def _midpoint(a, b):
    """Threshold between a < b that sends a left and b right, without overflow."""
    with np.errstate(over="ignore"):
        gap = b - a
    t = a + gap / 2 if np.isfinite(gap) else a / 2 + b / 2
    return float(a if t >= b else t)  # adjacent floats: fall back to a


class DecisionTreeClassifier(BaseEstimator):
    """Depth-limited decision tree with Gini or entropy splits.

    Parameters
    ----------
    max_depth : int or None, default None
        Maximum depth (root = depth 0). None grows until leaves are pure.
    min_samples_split : int, default 2
        A node needs at least this many samples to be split.
    max_features : None, int, float, "sqrt" or "log2", default None
        Number of features tried at each node (a random subset). None = all.
    criterion : {"gini", "entropy"}, default "gini"
    buffer_size : int, default 500
        Samples to collect with partial_fit before retraining.
    splitter : {"vectorised", "loop"}, default "vectorised"
        Split-search implementation; "loop" exists for benchmarks.
    random_state : int or None, default None
        Seed for the feature subsets used with max_features.

    Attributes
    ----------
    classes_ : ndarray, shape (n_classes,)
    n_features_in_ : int
    n_nodes_, n_leaves_, depth_ : int
    fill_values_ : ndarray, shape (n_features,)
        Column means used to replace NaNs (0 for an all-NaN column).
    n_retrains_ : int
        Retrains triggered by partial_fit (fit itself counts as one).
    n_buffered_ : int
        Samples waiting in the buffer.
    last_fit_seconds_ : float
        Wall-clock time of the most recent (re)training.

    Raises
    ------
    ValueError
        For invalid hyperparameters, inputs of the wrong shape, infinite values
        or different numbers of features between calls.
    NotFittedError
        If predict is called before the tree has been trained.

    Complexity
    ----------
    fit: about O(depth * n * d * (log n + k)) time and O(n * d * k) memory per
    level for n samples, d features and k classes. predict: O(m * depth).

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[1.0], [2.0], [8.0], [9.0]])
    >>> tree = DecisionTreeClassifier(max_depth=1).fit(X, [0, 0, 1, 1])
    >>> tree.predict([[1.5], [8.5]])
    array([0, 1])
    >>> float(tree.threshold_[0])
    5.0
    """

    _MAX_FEATURES = ("sqrt", "log2")

    def __init__(self, max_depth=None, min_samples_split=2, max_features=None,
                 criterion="gini", buffer_size=500, splitter="vectorised", random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.criterion = criterion
        self.buffer_size = buffer_size
        self.splitter = splitter
        self.random_state = random_state
        self._validate_params()
        self.reset_stream()

    # ------------------------------------------------------------ parameters
    def _validate_params(self):
        depth = self.max_depth
        if depth is not None and (not isinstance(depth, (int, np.integer)) or depth < 0):
            raise ValueError(f"max_depth must be a non-negative int or None; got {depth!r}")
        mss = self.min_samples_split
        if not isinstance(mss, (int, np.integer)) or mss < 2:
            raise ValueError(f"min_samples_split must be an int >= 2; got {mss!r}")
        if not isinstance(self.buffer_size, (int, np.integer)) or self.buffer_size < 1:
            raise ValueError(f"buffer_size must be a positive int; got {self.buffer_size!r}")
        if self.criterion not in ("gini", "entropy"):
            raise ValueError(f"criterion must be 'gini' or 'entropy'; got {self.criterion!r}")
        if self.splitter not in ("vectorised", "loop"):
            raise ValueError(f"splitter must be 'vectorised' or 'loop'; got {self.splitter!r}")
        mf = self.max_features
        ok = (mf is None or mf in self._MAX_FEATURES
              or (isinstance(mf, (int, np.integer)) and not isinstance(mf, bool) and mf >= 1)
              or (isinstance(mf, float) and 0.0 < mf <= 1.0))
        if not ok:
            raise ValueError(
                f"max_features must be None, a positive int, a float in (0, 1], "
                f"'sqrt' or 'log2'; got {mf!r}"
            )

    def _n_features_per_split(self, d):
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if mf == "log2":
            return max(1, int(np.log2(d))) if d > 1 else 1
        if isinstance(mf, float):
            return max(1, int(mf * d))
        return min(int(mf), d)

    # ------------------------------------------------------------ batch training
    def fit(self, X, y):
        """Train a new tree on X and y from scratch; return self.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            NaNs are replaced by the column mean of this training data.
        y : array_like, shape (n_samples,)
            Class labels (numbers or strings).
        """
        self._validate_params()
        X = check_array(X, ensure_2d=True, dtype=np.float64, allow_inf=False)
        y = check_labels(y)
        check_same_length(X, y)
        if X.shape[0] == 0:
            raise ValueError("fit needs at least one sample")
        start = time.perf_counter()
        self.n_features_in_ = X.shape[1]
        valid = ~np.isnan(X)
        counts = valid.sum(axis=0)
        sums = np.where(valid, X, 0.0).sum(axis=0)
        self.fill_values_ = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
        X = np.where(valid, X, self.fill_values_)

        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self._rng = np.random.default_rng(self.random_state)
        self._search = (_best_split_vectorised if self.splitter == "vectorised"
                        else _best_split_loop)
        self._nodes = {"feature": [], "threshold": [], "left": [], "right": [], "value": []}
        self._build(X, y_enc.ravel(), depth=0)

        nodes = self._nodes
        self.feature_ = np.array(nodes["feature"], dtype=np.intp)
        self.threshold_ = np.array(nodes["threshold"], dtype=np.float64)
        self.children_left_ = np.array(nodes["left"], dtype=np.intp)
        self.children_right_ = np.array(nodes["right"], dtype=np.intp)
        self.value_ = np.array(nodes["value"], dtype=np.float64)
        del self._nodes
        self.n_nodes_ = self.feature_.size
        self.n_leaves_ = int((self.feature_ == _LEAF).sum())
        self.depth_ = self._max_depth_reached
        self.n_retrains_ += 1
        self.last_fit_seconds_ = time.perf_counter() - start
        return self

    def _new_node(self, counts):
        nodes = self._nodes
        for key, val in (("feature", _LEAF), ("threshold", np.nan), ("left", _LEAF),
                         ("right", _LEAF), ("value", counts)):
            nodes[key].append(val)
        return len(nodes["feature"]) - 1

    def _build(self, X, y, depth):
        """Add the subtree for (X, y) and return its root index (recursive)."""
        if depth == 0:
            self._max_depth_reached = 0
        self._max_depth_reached = max(self._max_depth_reached, depth)
        counts = np.bincount(y, minlength=self.classes_.size).astype(np.float64)
        node = self._new_node(counts)
        n = y.size
        if ((self.max_depth is not None and depth >= self.max_depth)
                or n < self.min_samples_split or np.count_nonzero(counts) <= 1):
            return node
        d = X.shape[1]
        k = self._n_features_per_split(d)
        cols = np.sort(self._rng.choice(d, size=k, replace=False)) if k < d else np.arange(d)
        j, threshold, score = self._search(X[:, cols], y, self.classes_.size, self.criterion)
        if j is None or score >= impurity(counts, self.criterion) - 1e-12:
            return node  # no split, or no split lowers the impurity
        feature = int(cols[j])
        go_left = X[:, feature] <= threshold
        self._nodes["feature"][node] = feature
        self._nodes["threshold"][node] = threshold
        self._nodes["left"][node] = self._build(X[go_left], y[go_left], depth + 1)
        self._nodes["right"][node] = self._build(X[~go_left], y[~go_left], depth + 1)
        return node

    # ------------------------------------------------------------ prediction
    def _leaf_index(self, X):
        self._check_is_fitted("feature_")
        X = check_array(X, ensure_2d=True, dtype=np.float64, allow_inf=False)
        self._check_n_features(X)
        X = np.where(np.isnan(X), self.fill_values_, X)
        node = np.zeros(X.shape[0], dtype=np.intp)
        rows = np.arange(X.shape[0])
        # One vectorised step per tree level: every sample moves down together.
        for _ in range(self.depth_):
            feat = self.feature_[node]
            inner = feat != _LEAF
            if not inner.any():
                break
            go_left = X[rows[inner], feat[inner]] <= self.threshold_[node[inner]]
            node[inner] = np.where(go_left, self.children_left_[node[inner]],
                                   self.children_right_[node[inner]])
        return node

    def predict_proba(self, X):
        """Class probabilities from leaf counts, shape (n_samples, n_classes)."""
        leaves = self._leaf_index(X)
        counts = self.value_[leaves]
        return counts / counts.sum(axis=1, keepdims=True)

    def predict(self, X):
        """Predicted labels, shape (n_samples,). Ties go to the first class in classes_."""
        leaves = self._leaf_index(X)
        return self.classes_[np.argmax(self.value_[leaves], axis=1)]

    # ------------------------------------------------------------ streaming
    def reset_stream(self):
        """Empty the buffer and reset the retrain counter; return self."""
        self._buffer_X, self._buffer_y = [], []
        self.n_buffered_ = 0
        self.n_retrains_ = 0
        self.last_fit_seconds_ = 0.0
        return self

    @property
    def is_trained(self):
        """True once at least one tree has been trained."""
        return hasattr(self, "feature_")

    def partial_fit(self, X_chunk, y_chunk):
        """Add a chunk to the buffer; retrain when it holds >= buffer_size samples.

        Parameters
        ----------
        X_chunk : array_like, shape (m, n_features)
        y_chunk : array_like, shape (m,)

        Returns
        -------
        self : DecisionTreeClassifier
            ``self.retrained_`` tells whether this call triggered a retrain.

        Complexity
        ----------
        O(m * d) to buffer; a retrain costs one fit on the buffered samples.
        """
        X = check_array(X_chunk, ensure_2d=True, dtype=np.float64, allow_inf=False)
        y = check_labels(y_chunk)
        check_same_length(X, y)
        width = self._buffer_X[0].shape[1] if self._buffer_X else getattr(
            self, "n_features_in_", X.shape[1])
        if X.shape[1] != width:
            raise ValueError(f"chunk has {X.shape[1]} features; expected {width}")
        self.retrained_ = False
        if X.shape[0]:
            self._buffer_X.append(X)
            self._buffer_y.append(y)
            self.n_buffered_ += X.shape[0]
        if self.n_buffered_ >= self.buffer_size:
            self.flush()
        return self

    def flush(self):
        """Retrain on whatever is in the buffer now (if anything); return self."""
        if self.n_buffered_ == 0:
            self.retrained_ = False
            return self
        X = np.vstack(self._buffer_X)
        y = np.concatenate(self._buffer_y)
        self._buffer_X, self._buffer_y = [], []
        self.n_buffered_ = 0
        self.fit(X, y)
        self.retrained_ = True
        return self

    def memory_bytes(self):
        """Approximate bytes held by the tree arrays and the buffer."""
        arrays = [getattr(self, a) for a in ("feature_", "threshold_", "children_left_",
                                             "children_right_", "value_") if hasattr(self, a)]
        return int(sum(a.nbytes for a in arrays + self._buffer_X + self._buffer_y))