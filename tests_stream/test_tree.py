"""Tests for numcompute_stream.tree."""

import numpy as np
import pytest

from numcompute.pipeline import NotFittedError
from numcompute_stream.tree import (DecisionTreeClassifier, _best_split_loop,
                                    _best_split_vectorised, impurity)

RNG = np.random.default_rng(3)


def two_blobs(n=200):
    X = np.vstack([RNG.normal(0, 1, (n // 2, 3)), RNG.normal(3, 1, (n // 2, 3))])
    y = np.repeat([0, 1], n // 2)
    return X, y


# impurity and split search
def test_impurity_values():
    np.testing.assert_allclose(impurity([[5, 5], [10, 0], [0, 0]]), [0.5, 0.0, 0.0])
    np.testing.assert_allclose(impurity([[2, 2, 4]], "entropy"), [1.5])


def test_vectorised_split_equals_loop_split():
    X = RNG.normal(size=(60, 4))
    y = (X[:, 2] + 0.3 * RNG.normal(size=60) > 0).astype(int)
    fast = _best_split_vectorised(X, y, 2, "gini")
    slow = _best_split_loop(X, y, 2, "gini")
    assert fast[0] == slow[0] == 2
    assert fast[1] == pytest.approx(slow[1]) and fast[2] == pytest.approx(slow[2])


def test_split_never_separates_tied_values():
    X = np.array([[1.0], [1.0], [1.0], [2.0]])
    j, threshold, _ = _best_split_vectorised(X, np.array([0, 1, 0, 1]), 2, "gini")
    assert j == 0 and 1.0 <= threshold < 2.0


def test_constant_features_give_no_split():
    assert _best_split_vectorised(np.ones((5, 2)), np.array([0, 1, 0, 1, 0]), 2, "gini")[0] is None


# batch fit / predict
@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_fit_separates_blobs(criterion):
    X, y = two_blobs()
    tree = DecisionTreeClassifier(max_depth=3, criterion=criterion).fit(X, y)
    assert (tree.predict(X) == y).mean() > 0.95
    assert tree.depth_ <= 3


def test_unlimited_depth_fits_training_data():
    X, y = two_blobs()
    assert (DecisionTreeClassifier().fit(X, y).predict(X) == y).all()


def test_max_depth_zero_predicts_majority():
    tree = DecisionTreeClassifier(max_depth=0).fit([[1.0], [2.0], [3.0]], [1, 1, 0])
    assert tree.n_nodes_ == 1 and tree.predict([[9.0]]).tolist() == [1]


def test_min_samples_split_stops_growth():
    X, y = two_blobs(40)
    tree = DecisionTreeClassifier(min_samples_split=100).fit(X, y)
    assert tree.n_nodes_ == 1


def test_single_class_and_string_labels():
    tree = DecisionTreeClassifier().fit([[1.0], [2.0]], ["rain", "rain"])
    assert tree.n_leaves_ == 1 and tree.predict([[5.0]]).tolist() == ["rain"]


def test_predict_proba_rows_sum_to_one():
    X, y = two_blobs()
    proba = DecisionTreeClassifier(max_depth=2).fit(X, y).predict_proba(X)
    assert proba.shape == (200, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_nan_features_are_filled_with_column_mean():
    X = np.array([[0.0], [np.nan], [10.0], [10.0]])
    tree = DecisionTreeClassifier(max_depth=1).fit(X, [0, 1, 1, 1])
    assert tree.fill_values_[0] == pytest.approx(20 / 3)
    assert tree.predict([[np.nan]]).tolist() == [1]


def test_max_features_is_reproducible():
    X, y = two_blobs()
    a = DecisionTreeClassifier(max_features="sqrt", random_state=0).fit(X, y)
    b = DecisionTreeClassifier(max_features="sqrt", random_state=0).fit(X, y)
    np.testing.assert_array_equal(a.feature_, b.feature_)


def test_extreme_values_do_not_overflow_threshold():
    X = np.array([[-1.7e308], [1.7e308]])
    tree = DecisionTreeClassifier().fit(X, [0, 1])
    assert np.isfinite(tree.threshold_[0])
    assert tree.predict(X).tolist() == [0, 1]


# streaming
def test_partial_fit_buffers_until_buffer_size():
    X, y = two_blobs(100)
    tree = DecisionTreeClassifier(max_depth=3, buffer_size=50)
    tree.partial_fit(X[:30], y[:30])
    assert not tree.is_trained and tree.n_buffered_ == 30 and not tree.retrained_
    with pytest.raises(NotFittedError):
        tree.predict(X)
    tree.partial_fit(X[30:60], y[30:60])
    assert tree.is_trained and tree.retrained_ and tree.n_buffered_ == 0
    assert tree.n_retrains_ == 1


def test_predict_uses_last_tree_between_retrains():
    X, y = two_blobs(100)
    tree = DecisionTreeClassifier(buffer_size=40).partial_fit(X[::2], y[::2])
    first = tree.threshold_.copy()
    tree.partial_fit(X[1:20:2], y[1:20:2])  # 10 samples: no retrain yet
    np.testing.assert_array_equal(tree.threshold_, first)


@pytest.mark.parametrize("buffer_size, expected", [(1, 10), (25, 3), (1000, 0)])
def test_number_of_retrains(buffer_size, expected):
    # 10-row chunks: buffer_size 25 retrains at 30, 60 and 90 rows (buffer >= 25).
    X, y = two_blobs(100)
    tree = DecisionTreeClassifier(max_depth=2, buffer_size=buffer_size)
    for i in range(0, 100, 10):
        tree.partial_fit(X[i:i + 10], y[i:i + 10])
    assert tree.n_retrains_ == expected


def test_flush_trains_on_remaining_buffer():
    X, y = two_blobs(20)
    tree = DecisionTreeClassifier(buffer_size=500).partial_fit(X, y).flush()
    assert tree.is_trained and tree.n_buffered_ == 0 and tree.memory_bytes() > 0


def test_invalid_inputs_and_params():
    with pytest.raises(ValueError, match="max_depth"):
        DecisionTreeClassifier(max_depth=-1)
    with pytest.raises(ValueError, match="buffer_size"):
        DecisionTreeClassifier(buffer_size=0)
    with pytest.raises(ValueError, match="max_features"):
        DecisionTreeClassifier(max_features=0)
    with pytest.raises(ValueError, match="criterion"):
        DecisionTreeClassifier(criterion="mse")
    tree = DecisionTreeClassifier(buffer_size=100).partial_fit([[1.0, 2.0]], [0])
    with pytest.raises(ValueError, match="features"):
        tree.partial_fit([[1.0]], [0])
    with pytest.raises(ValueError, match="infinite"):
        DecisionTreeClassifier().fit([[np.inf]], [0])