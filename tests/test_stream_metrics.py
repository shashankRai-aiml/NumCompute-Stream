"""Tests for numcompute_stream.metrics."""

import numpy as np
import pytest

from numcompute import metrics as batch
from numcompute_stream.metrics import (StreamingAccuracy, StreamingAUC, StreamingConfusionMatrix,
                                       StreamingF1, StreamingPrecision, StreamingRecall)

RNG = np.random.default_rng(2)
Y_TRUE = RNG.integers(0, 2, 300)
Y_PRED = np.where(RNG.random(300) < 0.8, Y_TRUE, 1 - Y_TRUE)
SCORE = Y_TRUE + RNG.normal(0, 0.8, 300)


def feed(metric, a, b, size=37):
    for i in range(0, len(a), size):
        metric.update(a[i:i + size], b[i:i + size])
    return metric


@pytest.mark.parametrize(
    "streaming, reference",
    [
        (StreamingAccuracy(), batch.accuracy),
        (StreamingPrecision(), batch.precision),
        (StreamingRecall(), batch.recall),
        (StreamingF1(), batch.f1),
    ],
)
def test_streamed_metric_equals_batch_metric(streaming, reference):
    assert feed(streaming, Y_TRUE, Y_PRED).result() == pytest.approx(reference(Y_TRUE, Y_PRED))


def test_confusion_matrix_accumulates():
    cm = feed(StreamingConfusionMatrix(), Y_TRUE, Y_PRED)
    np.testing.assert_array_equal(cm.result(), batch.confusion_matrix(Y_TRUE, Y_PRED))
    assert cm.n_updates_ == 9


def test_new_label_in_later_chunk_is_appended():
    cm = StreamingConfusionMatrix().update(["b", "a"], ["b", "a"]).update(["c"], ["a"])
    assert cm.labels_.tolist() == ["a", "b", "c"]
    np.testing.assert_array_equal(cm.result(), [[1, 0, 0], [0, 1, 0], [1, 0, 0]])


def test_rolling_window_uses_recent_chunks_only():
    acc = StreamingAccuracy(window=2)
    acc.update([1, 1], [0, 0]).update([1, 1], [1, 1]).update([0, 0], [0, 0])
    assert acc.result() == 1.0
    assert acc.history_ == [0.0, 0.5, 1.0]


def test_macro_and_micro_averages():
    y_true, y_pred = [0, 1, 2, 2], [0, 2, 2, 2]
    f1 = StreamingF1(average="macro").update(y_true, y_pred)
    assert f1.result() == pytest.approx(batch.f1(y_true, y_pred, average="macro"))
    micro = StreamingPrecision(average="micro").update(y_true, y_pred)
    assert micro.result() == pytest.approx(0.75)


def test_undefined_metrics_return_zero():
    p = StreamingPrecision().update([0, 0], [0, 0])  # positive class never seen
    assert p.result() == 0.0
    assert StreamingAccuracy().result() == 0.0


def test_reset_clears_everything():
    acc = StreamingAccuracy().update([1], [1])
    acc.reset()
    assert acc.result() == 0.0 and acc.history_ == [] and acc.labels_.size == 0


def test_string_labels_and_pos_label():
    r = StreamingRecall(pos_label="yes").update(["yes", "no", "yes"], ["yes", "no", "no"])
    assert r.result() == 0.5


def test_streaming_auc_matches_batch_auc():
    a = feed(StreamingAUC(), Y_TRUE, SCORE, size=50)
    fpr, tpr, _ = batch.roc_curve(Y_TRUE, SCORE)
    assert a.result() == pytest.approx(batch.auc(fpr, tpr))
    assert len(a.history_) == 6


def test_auc_is_nan_with_one_class():
    assert np.isnan(StreamingAUC().update([1, 1], [0.2, 0.9]).result())


def test_invalid_inputs():
    with pytest.raises(ValueError, match="window"):
        StreamingAccuracy(window=0)
    with pytest.raises(ValueError, match="average"):
        StreamingF1(average="weighted")
    with pytest.raises(ValueError, match="same length"):
        StreamingAccuracy().update([1, 0], [1])
    with pytest.raises(ValueError):
        StreamingConfusionMatrix(labels=[0, 1]).update([2], [0])