"""StreamTrainer: train and evaluate a model chunk by chunk, with logs.

The usual pattern is test-then-train (prequential evaluation): each new chunk
is first used to score the current model, then to update it. Every chunk adds
one row to the log with the chunk accuracy, cumulative metrics, whether the
model retrained, how long that took and how much memory the model holds.
"""

import time

import numpy as np

from numcompute.pipeline import NotFittedError

from .metrics import StreamingAccuracy

__all__ = ["StreamTrainer"]


def _model_bytes(model):
    """Memory reported by the model, or the size of its NumPy attributes."""
    report = getattr(model, "memory_bytes", None)
    if callable(report):
        return int(report())
    return int(sum(v.nbytes for v in vars(model).values() if isinstance(v, np.ndarray)))


def _retrain_info(model):
    final = getattr(model, "final_step", model)
    return bool(getattr(final, "retrained_", False)), float(getattr(final, "last_fit_seconds_", 0))


class StreamTrainer:
    """Manage a model (or Pipeline), its streaming metrics and a per-chunk log.

    Parameters
    ----------
    model : object
        Anything with partial_fit(X, y) and predict(X), e.g. a
        DecisionTreeClassifier or a Pipeline ending in one.
    metrics : dict of name -> streaming metric, optional
        Metrics with update(y_true, y_pred) and result(). A cumulative
        StreamingAccuracy named "accuracy" is always included.

    Attributes
    ----------
    log_ : list of dict
        One entry per chunk: chunk, n_samples, chunk_accuracy, every metric's
        cumulative value, retrained, retrain_seconds, memory_bytes,
        fit_seconds.
    last_y_true_, last_y_pred_ : ndarray
        Labels and predictions of the most recently scored chunk.

    Complexity
    ----------
    Each step costs one predict plus one partial_fit of the model.

    Examples
    --------
    >>> import numpy as np
    >>> from numcompute_stream.tree import DecisionTreeClassifier
    >>> X = np.tile([[0.0], [1.0]], (20, 1))  # 40 rows alternating 0, 1
    >>> y = X.ravel().astype(int)
    >>> trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=10))
    >>> _ = trainer.run(zip(np.split(X, 4), np.split(y, 4)))
    >>> [round(row["accuracy"], 2) for row in trainer.log_]
    [nan, 1.0, 1.0, 1.0]
    """

    def __init__(self, model, metrics=None):
        for method in ("partial_fit", "predict"):
            if not callable(getattr(model, method, None)):
                raise TypeError(f"model must implement {method}; got {type(model).__name__}")
        self.model = model
        self.metrics = {"accuracy": StreamingAccuracy()}
        self.metrics.update(metrics or {})
        self.log_ = []
        self._chunk = 0

    def fit_chunk(self, X, y):
        """Update the model with one chunk; return (retrained, seconds)."""
        start = time.perf_counter()
        self.model.partial_fit(X, y)
        self._fit_seconds = time.perf_counter() - start
        return _retrain_info(self.model)

    def score_chunk(self, X, y):
        """Score the current model on a chunk and update the metrics.

        Returns
        -------
        chunk_accuracy : float
            Accuracy on this chunk, or NaN if the model is not trained yet
            (metrics are then left unchanged).
        """
        y = np.asarray(y)
        try:
            y_pred = self.model.predict(X)
        except NotFittedError:
            return float("nan")
        self.last_y_true_, self.last_y_pred_ = y, y_pred
        for metric in self.metrics.values():
            metric.update(y, y_pred)
        return float(np.mean(y_pred == y)) if y.size else float("nan")

    def step(self, X, y, score_first=True):
        """Test-then-train on one chunk and append a log row; return that row."""
        chunk_acc = self.score_chunk(X, y) if score_first else float("nan")
        scored = not np.isnan(chunk_acc)
        retrained, seconds = self.fit_chunk(X, y)
        row = {"chunk": self._chunk, "n_samples": int(np.asarray(y).size),
               "chunk_accuracy": chunk_acc}
        for name, metric in self.metrics.items():
            row[name] = metric.result() if scored or metric.history_ else float("nan")
        row.update(retrained=retrained, retrain_seconds=seconds if retrained else 0.0,
                   fit_seconds=self._fit_seconds, memory_bytes=_model_bytes(self.model))
        self.log_.append(row)
        self._chunk += 1
        return row

    def run(self, stream, score_first=True, verbose=False):
        """Process every (X_chunk, y_chunk) in ``stream``; return self."""
        for X, y in stream:
            row = self.step(X, y, score_first=score_first)
            if verbose:
                print(f"chunk {row['chunk']:3d} | acc {row['chunk_accuracy']:.3f} | "
                      f"cum {row['accuracy']:.3f} | retrained {row['retrained']} | "
                      f"{row['memory_bytes'] / 1024:.1f} KiB")
        return self

    def history(self, key):
        """One logged column across chunks, as a float array."""
        if self.log_ and key not in self.log_[0]:
            raise KeyError(f"no logged value {key!r}; available: {list(self.log_[0])}")
        return np.array([row[key] for row in self.log_], dtype=np.float64)