"""Streaming metrics: update(y_true_chunk, y_pred_chunk), result(), reset().

Every classification metric here is computed from a running confusion
matrix, so accuracy, precision, recall and F1 always agree with each other.
Labels are learned as they appear; a label first seen in a later chunk is
appended, so the rows and columns already counted never move.

``window`` turns any metric into a rolling metric over the most recent
``window`` chunks; ``window=None`` (default) accumulates over the whole stream.

StreamingAUC keeps the scores it has seen (or only the recent window) and
recomputes the ROC curve with NumCompute's roc_curve and auc.
"""

from collections import deque

import numpy as np

from numcompute.metrics import auc as _auc
from numcompute.metrics import confusion_matrix as _confusion_matrix
from numcompute.metrics import roc_curve as _roc_curve
from numcompute.utils import check_same_length

__all__ = [
    "StreamingConfusionMatrix",
    "StreamingAccuracy",
    "StreamingPrecision",
    "StreamingRecall",
    "StreamingF1",
    "StreamingAUC",
]


def _check_window(window):
    if window is not None and (not isinstance(window, (int, np.integer)) or window < 1):
        raise ValueError(f"window must be a positive int or None; got {window!r}")
    return window


def _as_labels(y, name):
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got shape {y.shape}")
    return y


class StreamingConfusionMatrix:
    """Confusion matrix that accumulates over chunks.

    Parameters
    ----------
    labels : array_like or None, default None
        Fixed label order. When None, labels are added in the order they
        first appear (sorted within a chunk).
    window : int or None, default None
        Keep only the most recent ``window`` chunks.

    Attributes
    ----------
    labels_ : ndarray, shape (k,)
        Row/column order of the matrix.
    n_updates_ : int
        Chunks seen since the last reset.

    Complexity
    ----------
    update: O(m log m + k^2) for an m-row chunk; memory O(window * k^2).

    Examples
    --------
    >>> cm = StreamingConfusionMatrix()
    >>> cm.update([0, 1], [0, 0]).update([1, 1], [1, 1]).result()
    array([[1, 0],
           [1, 2]])
    """

    def __init__(self, labels=None, window=None):
        self.labels = labels
        self.window = _check_window(window)
        self.reset()

    def reset(self):
        """Forget all counts; return self."""
        self.labels_ = np.asarray([] if self.labels is None else self.labels)
        self._chunks = deque(maxlen=self.window)
        self.n_updates_ = 0
        return self

    def update(self, y_true, y_pred):
        """Add one chunk of labels; return self.

        Raises
        ------
        ValueError
            If the inputs are not 1-D, differ in length, or (with fixed
            ``labels``) contain a label outside ``labels``.
        """
        y_true = _as_labels(y_true, "y_true")
        y_pred = _as_labels(y_pred, "y_pred")
        check_same_length(y_true, y_pred)
        if y_true.size == 0:
            return self
        if self.labels is None:
            seen = np.unique(np.concatenate([y_true, y_pred]))
            new = seen[~np.isin(seen, self.labels_)] if self.labels_.size else seen
            if new.size:
                self.labels_ = np.concatenate([self.labels_, new]) if self.labels_.size else new
        self._chunks.append(_confusion_matrix(y_true, y_pred, labels=self.labels_))
        self.n_updates_ += 1
        return self

    def result(self):
        """Return the summed matrix, shape (k, k); rows = true, columns = predicted."""
        k = self.labels_.size
        total = np.zeros((k, k), dtype=np.int64)
        for m in self._chunks:  # older chunks may have fewer labels: pad them
            total[: m.shape[0], : m.shape[1]] += m
        return total


class _ConfusionMetric:
    """Shared base: keeps a StreamingConfusionMatrix and reads a score from it."""

    def __init__(self, window=None, labels=None):
        self.window = window
        self.labels = labels
        self._cm = StreamingConfusionMatrix(labels=labels, window=window)
        self.history_ = []

    def update(self, y_true, y_pred):
        """Add one chunk, record the new result in ``history_``; return self."""
        self._cm.update(y_true, y_pred)
        self.history_.append(self.result())
        return self

    def reset(self):
        """Forget all counts and history; return self."""
        self._cm.reset()
        self.history_ = []
        return self

    @property
    def labels_(self):
        return self._cm.labels_

    def _counts(self):
        cm = self._cm.result()
        tp = np.diag(cm).astype(np.float64)
        return cm, tp, cm.sum(axis=0) - tp, cm.sum(axis=1) - tp


def _ratio(num, den):
    """num / den with 0.0 where den is 0 (no samples to judge)."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


class StreamingAccuracy(_ConfusionMetric):
    """Fraction of correct predictions over the stream (or window).

    Examples
    --------
    >>> acc = StreamingAccuracy()
    >>> acc.update([1, 0], [1, 1]).update([0, 0], [0, 0]).result()
    0.75
    """

    def result(self):
        """Return accuracy as a float (0.0 before any data)."""
        cm, tp, _, _ = self._counts()
        return float(_ratio(tp.sum(), cm.sum()))


class _PRF(_ConfusionMetric):
    """Precision/recall/F1 with average='binary'|'macro'|'micro'."""

    _AVERAGES = ("binary", "macro", "micro")

    def __init__(self, average="binary", pos_label=1, window=None, labels=None):
        if average not in self._AVERAGES:
            raise ValueError(f"average must be one of {self._AVERAGES}; got {average!r}")
        super().__init__(window=window, labels=labels)
        self.average = average
        self.pos_label = pos_label

    def _per_class(self, tp, fp, fn):
        raise NotImplementedError

    def result(self):
        """Return the metric as a float. Undefined cases (no samples) give 0.0."""
        _, tp, fp, fn = self._counts()
        if tp.size == 0:
            return 0.0
        if self.average == "micro":
            return float(self._per_class(tp.sum(), fp.sum(), fn.sum()))
        scores = self._per_class(tp, fp, fn)
        if self.average == "macro":
            return float(np.mean(scores))
        hit = np.flatnonzero(self.labels_ == self.pos_label)
        return float(scores[hit[0]]) if hit.size else 0.0


class StreamingPrecision(_PRF):
    """Precision TP / (TP + FP), accumulated over chunks."""

    def _per_class(self, tp, fp, fn):
        return _ratio(tp, tp + fp)


class StreamingRecall(_PRF):
    """Recall TP / (TP + FN), accumulated over chunks."""

    def _per_class(self, tp, fp, fn):
        return _ratio(tp, tp + fn)


class StreamingF1(_PRF):
    """F1 = 2TP / (2TP + FP + FN), accumulated over chunks.

    Examples
    --------
    >>> f1 = StreamingF1()
    >>> round(f1.update([1, 1, 0], [1, 0, 0]).update([1, 0], [1, 1]).result(), 3)
    0.667
    """

    def _per_class(self, tp, fp, fn):
        return _ratio(2 * tp, 2 * tp + fp + fn)


class StreamingAUC:
    """ROC AUC for binary labels, accumulated over chunks.

    Parameters
    ----------
    pos_label : label, default 1
    window : int or None, default None
        Keep only the most recent ``window`` chunks of scores.

    Notes
    -----
    Exact AUC needs every score, so memory grows with the number of samples
    kept (O(n), or O(window * chunk size) with a window).

    Examples
    --------
    >>> a = StreamingAUC()
    >>> a.update([0, 1], [0.1, 0.9]).update([0, 1], [0.4, 0.35]).result()
    0.75
    """

    def __init__(self, pos_label=1, window=None):
        self.pos_label = pos_label
        self.window = _check_window(window)
        self.reset()

    def reset(self):
        """Forget stored scores and history; return self."""
        self._chunks = deque(maxlen=self.window)
        self.history_ = []
        return self

    def update(self, y_true, y_score):
        """Add one chunk of true labels and scores; return self."""
        y_true = _as_labels(y_true, "y_true")
        y_score = np.asarray(y_score, dtype=np.float64)
        check_same_length(y_true, y_score)
        if y_true.size:
            self._chunks.append((y_true, y_score))
        self.history_.append(self.result())
        return self

    def result(self):
        """Return the AUC, or NaN while only one class has been seen."""
        if not self._chunks:
            return float("nan")
        y = np.concatenate([c[0] for c in self._chunks])
        s = np.concatenate([c[1] for c in self._chunks])
        positive = y == self.pos_label
        if positive.all() or not positive.any():
            return float("nan")
        fpr, tpr, _ = _roc_curve(positive.astype(int), s, pos_label=1)
        return float(_auc(fpr, tpr))