"""Tests for numcompute_stream.visualise (run headless with the Agg backend)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from numcompute_stream.visualise import (compare_models, plot_metric_over_time,  # noqa: E402
                                         plot_predictions_vs_ground_truth)


def teardown_function():
    plt.close("all")


def test_metric_over_time_with_gaps_and_retrains():
    fig = plot_metric_over_time([np.nan, 0.6, 0.7, 0.8], title="acc", ylabel="accuracy",
                                retrain_chunks=[1, 3])
    ax = fig.axes[0]
    assert ax.get_title() == "acc" and ax.get_ylabel() == "accuracy"
    assert len(ax.lines) == 3  # metric + two retrain markers


def test_save_to_file(tmp_path):
    out = tmp_path / "plots" / "acc.png"
    plot_metric_over_time([0.5, 0.7], save_path=out)
    assert out.exists() and out.stat().st_size > 0


def test_compare_models_draws_two_labelled_lines():
    fig = compare_models([0.5, 0.6], [0.4, 0.7, 0.8], labels=("small", "large"))
    texts = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert texts == ["small", "large"]


def test_predictions_vs_truth_counts_mistakes_and_string_labels():
    fig = plot_predictions_vs_ground_truth(["No", "Yes", "No"], ["No", "No", "No"])
    ax = fig.axes[0]
    assert "accuracy 0.67" in ax.get_title()
    assert [t.get_text() for t in ax.get_yticklabels()] == ["No", "Yes"]


def test_existing_axes_are_reused():
    fig, axes = plt.subplots(1, 2)
    out = plot_metric_over_time([1, 2], ax=axes[1])
    assert out is fig and axes[1].lines


def test_invalid_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        plot_metric_over_time([])
    with pytest.raises(ValueError, match="two names"):
        compare_models([1], [2], labels=("a",))
    with pytest.raises(ValueError, match="same length"):
        plot_predictions_vs_ground_truth([0, 1], [0])