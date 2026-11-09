"""Pipeline with partial_fit for streaming.

Extends NumCompute's Pipeline. partial_fit(X_chunk, y_chunk) updates every step
in order: each transformer calls partial_fit on the chunk and passes its
transformed output on, and the final step (usually a model) gets partial_fit
on the fully transformed chunk. fit, transform and predict work as before.
"""

from numcompute import pipeline as base
from numcompute.pipeline import NotFittedError

__all__ = ["Pipeline", "NotFittedError"]


class Pipeline(base.Pipeline):
    """Chain of transformers ending in a model, trainable chunk by chunk.

    Every step must implement partial_fit; all but the last also need
    transform. The final step can be a transformer or an estimator.

    Raises
    ------
    TypeError
        If a step has no partial_fit (checked when partial_fit is first used).

    Complexity
    ----------
    partial_fit costs the sum of the steps' partial_fit and transform costs.

    Examples
    --------
    >>> import numpy as np
    >>> from numcompute_stream.preprocessing import StandardScaler
    >>> from numcompute_stream.tree import DecisionTreeClassifier
    >>> pipe = Pipeline([("scale", StandardScaler()),
    ...                  ("tree", DecisionTreeClassifier(max_depth=1, buffer_size=4))])
    >>> _ = pipe.partial_fit([[1.0], [2.0]], [0, 0]).partial_fit([[8.0], [9.0]], [1, 1])
    >>> pipe.predict([[1.5], [8.5]])
    array([0, 1])
    """

    def partial_fit(self, X, y=None):
        """Update every step with one chunk; return self.

        Parameters
        ----------
        X : array_like, shape (m, n_features)
        y : array_like, shape (m,), optional
            Passed to every step; transformers ignore it.
        """
        for name, step in self.steps:
            if not callable(getattr(step, "partial_fit", None)):
                raise TypeError(f"step {name!r} ({type(step).__name__}) has no partial_fit")
        for _, step in self.steps[:-1]:
            X = step.partial_fit(X, y).transform(X)
        self.steps[-1][1].partial_fit(X, y)
        self.fitted_ = True
        return self

    @property
    def final_step(self):
        """The last component (usually the model)."""
        return self.steps[-1][1]

    def memory_bytes(self):
        """Bytes reported by the final step, if it can report them."""
        report = getattr(self.final_step, "memory_bytes", None)
        return report() if callable(report) else 0