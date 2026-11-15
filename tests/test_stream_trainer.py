"""Tests for numcompute_stream.pipeline, stream and io."""

import numpy as np
import pytest

from numcompute_stream.io import iter_chunks, load_csv_chunks
from numcompute_stream.metrics import StreamingF1
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import SimpleImputer, StandardScaler
from numcompute_stream.stream import StreamTrainer
from numcompute_stream.tree import DecisionTreeClassifier

RNG = np.random.default_rng(4)
X = np.vstack([RNG.normal(0, 1, (150, 2)), RNG.normal(3, 1, (150, 2))])
Y = np.repeat([0, 1], 150)
ORDER = RNG.permutation(300)
X, Y = X[ORDER], Y[ORDER]


def make_pipe(buffer_size=60):
    return Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler()),
                     ("tree", DecisionTreeClassifier(max_depth=3, buffer_size=buffer_size))])


# pipeline
def test_pipeline_partial_fit_updates_every_step():
    pipe = make_pipe()
    for Xc, yc in iter_chunks(X, Y, 50):
        pipe.partial_fit(Xc, yc)
    assert pipe["scale"].n_samples_seen_.tolist() == [300, 300]
    assert pipe["tree"].n_retrains_ == 3
    assert (pipe.predict(X) == Y).mean() > 0.9


def test_pipeline_handles_nan_chunks():
    Xn = X.copy()
    Xn[::7, 0] = np.nan
    pipe = make_pipe(buffer_size=100)
    for Xc, yc in iter_chunks(Xn, Y, 100):
        pipe.partial_fit(Xc, yc)
    imputed = pipe["impute"].transform(Xn)
    assert not np.isnan(pipe["scale"].transform(imputed)).any()
    assert (pipe.predict(Xn) == Y).mean() > 0.9


def test_pipeline_step_without_partial_fit_raises():
    class NoPartial:
        def fit(self, X, y=None):
            return self

        def transform(self, X):
            return X

    pipe = Pipeline([("bad", NoPartial()), ("tree", DecisionTreeClassifier())])
    with pytest.raises(TypeError, match="partial_fit"):
        pipe.partial_fit(X[:5], Y[:5])


# stream trainer
def test_stream_trainer_logs_every_chunk():
    trainer = StreamTrainer(make_pipe(), metrics={"f1": StreamingF1()})
    trainer.run(iter_chunks(X, Y, 30))
    log = trainer.log_
    assert len(log) == 10 and log[0]["chunk"] == 0
    assert np.isnan(log[0]["chunk_accuracy"])  # nothing trained before chunk 0
    assert {"accuracy", "f1", "retrained", "retrain_seconds", "memory_bytes"} <= set(log[0])
    assert sum(r["retrained"] for r in log) == 5
    assert trainer.history("accuracy")[-1] > 0.85
    assert trainer.last_y_pred_.shape == trainer.last_y_true_.shape == (30,)


def test_cumulative_accuracy_matches_scored_chunks():
    trainer = StreamTrainer(DecisionTreeClassifier(max_depth=3, buffer_size=50))
    trainer.run(iter_chunks(X, Y, 50))
    chunk_acc = trainer.history("chunk_accuracy")[1:]
    assert trainer.log_[-1]["accuracy"] == pytest.approx(chunk_acc.mean())


def test_stream_trainer_rejects_bad_model_and_key():
    with pytest.raises(TypeError, match="partial_fit"):
        StreamTrainer(object())
    trainer = StreamTrainer(DecisionTreeClassifier()).run(iter_chunks(X, Y, 100))
    with pytest.raises(KeyError, match="no logged value"):
        trainer.history("loss")


# io
def test_iter_chunks_sizes_and_errors():
    sizes = [len(c) for c in iter_chunks(np.arange(10), chunk_size=4)]
    assert sizes == [4, 4, 2]
    with pytest.raises(ValueError, match="chunk_size"):
        list(iter_chunks(np.arange(3), chunk_size=0))
    with pytest.raises(ValueError, match="same length"):
        list(iter_chunks(np.arange(3), np.arange(2)))


def test_csv_chunks_feed_the_pipeline(tmp_path):
    path = tmp_path / "s.csv"
    rows = np.column_stack([X, Y])
    np.savetxt(path, rows, delimiter=",", header="a,b,y", comments="")
    pipe = make_pipe()
    for chunk in load_csv_chunks(str(path), chunk_size=75, skip_header=1):
        pipe.partial_fit(chunk[:, :2], chunk[:, 2].astype(int))
    assert pipe["tree"].n_retrains_ == 4