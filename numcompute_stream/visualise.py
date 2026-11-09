"""Reusable matplotlib plots for streaming metrics and predictions.

Every function draws on an existing Axes (``ax``) or creates a new figure,
can save it with ``save_path`` and/or show it with ``show=True``, and returns
the matplotlib Figure so scripts, notebooks and logs can all reuse it.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from numcompute.utils import check_same_length

__all__ = ["plot_metric_over_time", "compare_models", "plot_predictions_vs_ground_truth"]


def _axes(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    return ax.figure, ax


def _finish(fig, save_path, show):
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def _series(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence; got shape {values.shape}")
    return values


def plot_metric_over_time(metric_values, title="", ylabel="", xlabel="Chunk",
                          retrain_chunks=None, ax=None, save_path=None, show=False):
    """Plot one metric across chunks.

    Parameters
    ----------
    metric_values : array_like, shape (n_chunks,)
        One value per chunk; NaNs (e.g. before the first training) leave a gap.
    title, ylabel, xlabel : str
    retrain_chunks : array_like of int, optional
        Chunk indices where the model retrained; drawn as dotted vertical lines.
    ax : matplotlib Axes, optional
        Draw here instead of on a new figure.
    save_path : str or Path, optional
        Save the figure to this file (PNG, PDF, ...).
    show : bool, default False
        Call plt.show() (inline display in scripts).

    Returns
    -------
    fig : matplotlib Figure

    Raises
    ------
    ValueError
        If metric_values is empty or not 1-D.
    """
    values = _series(metric_values, "metric_values")
    fig, ax = _axes(ax, (7, 3.5))
    ax.plot(np.arange(values.size), values, marker="o", markersize=3, linewidth=1.5)
    for k, chunk in enumerate([] if retrain_chunks is None else retrain_chunks):
        ax.axvline(chunk, color="grey", linestyle=":", linewidth=1,
                   label="retrain" if k == 0 else None)
    if retrain_chunks is not None and len(retrain_chunks):
        ax.legend(loc="lower right", frameon=False)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.3)
    return _finish(fig, save_path, show)


def compare_models(metric1, metric2, labels=("Model 1", "Model 2"), title="",
                   ylabel="", xlabel="Chunk", ax=None, save_path=None, show=False):
    """Plot the same metric for two models on one chart.

    Parameters
    ----------
    metric1, metric2 : array_like, shape (n_chunks,)
        Values per chunk (lengths may differ).
    labels : (str, str)
        Legend names, e.g. ("buffer_size=200", "buffer_size=1000").

    Returns
    -------
    fig : matplotlib Figure
    """
    a, b = _series(metric1, "metric1"), _series(metric2, "metric2")
    if len(labels) != 2:
        raise ValueError(f"labels must have two names; got {labels!r}")
    fig, ax = _axes(ax, (7, 3.5))
    ax.plot(np.arange(a.size), a, linewidth=1.8, label=labels[0])
    ax.plot(np.arange(b.size), b, linewidth=1.8, linestyle="--", label=labels[1])
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    return _finish(fig, save_path, show)


def plot_predictions_vs_ground_truth(y_true, y_pred, title="Predictions vs ground truth",
                                     ax=None, save_path=None, show=False):
    """Show true and predicted labels sample by sample, marking mistakes.

    Works for numeric or string class labels. True labels are dots, predictions
    are crosses, and wrong predictions are highlighted in red.

    Parameters
    ----------
    y_true, y_pred : array_like, shape (n_samples,)

    Returns
    -------
    fig : matplotlib Figure

    Raises
    ------
    ValueError
        If the inputs are empty or have different lengths.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    check_same_length(y_true, y_pred)
    if y_true.size == 0:
        raise ValueError("y_true and y_pred must not be empty")
    classes = np.unique(np.concatenate([y_true, y_pred]))
    t = np.searchsorted(classes, y_true)
    p = np.searchsorted(classes, y_pred)
    idx = np.arange(y_true.size)
    wrong = t != p
    fig, ax = _axes(ax, (8, 3))
    ax.scatter(idx, t, s=25, label="true", zorder=2)
    ax.scatter(idx[~wrong], p[~wrong], marker="x", s=25, color="black", label="predicted")
    ax.scatter(idx[wrong], p[wrong], marker="x", s=40, color="red",
               label=f"wrong ({int(wrong.sum())}/{wrong.size})")
    ax.set_yticks(np.arange(classes.size), [str(c) for c in classes])
    ax.set_ylim(-0.5, classes.size - 0.5)
    ax.set(title=f"{title} (accuracy {np.mean(~wrong):.2f})", xlabel="Sample in chunk")
    ax.legend(loc="center right", frameon=False, fontsize=8)
    return _finish(fig, save_path, show)