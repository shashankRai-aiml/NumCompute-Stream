"""Tests for numcompute_stream.preprocessing."""

import numpy as np
import pytest

from numcompute.pipeline import NotFittedError
from numcompute_stream.preprocessing import (MinMaxScaler, OneHotEncoder, SimpleImputer,
                                             StandardScaler)

RNG = np.random.default_rng(1)
X = RNG.normal(10, 4, size=(240, 3))


def chunks(data, size):
    return [data[i:i + size] for i in range(0, len(data), size)]


@pytest.mark.parametrize("cls", [StandardScaler, MinMaxScaler])
@pytest.mark.parametrize("size", [1, 13, 240])
def test_streamed_scaler_matches_batch_fit(cls, size):
    streamed = cls()
    for c in chunks(X, size):
        streamed.partial_fit(c)
    np.testing.assert_allclose(streamed.transform(X), cls().fit(X).transform(X), atol=1e-10)


def test_standard_scaler_nan_and_constant_chunks():
    s = StandardScaler()
    s.partial_fit([[1.0, 5.0], [np.nan, 5.0]]).partial_fit([[3.0, 5.0]])
    np.testing.assert_allclose(s.mean_, [2.0, 5.0])
    assert s.scale_[1] == 1.0  # constant column never divides by zero
    out = s.transform([[np.nan, 5.0]])
    assert np.isnan(out[0, 0]) and out[0, 1] == 0.0


def test_fit_forgets_earlier_chunks():
    s = StandardScaler().partial_fit([[100.0]])
    s.fit([[1.0], [3.0]])
    np.testing.assert_allclose(s.mean_, [2.0])


def test_minmax_expands_range_over_chunks():
    s = MinMaxScaler().partial_fit([[2.0], [4.0]]).partial_fit([[0.0]])
    np.testing.assert_allclose(s.data_min_, [0.0])
    np.testing.assert_allclose(s.transform([[1.0], [4.0]]).ravel(), [0.25, 1.0])


def test_imputer_mean_updates_on_the_fly():
    imp = SimpleImputer().partial_fit([[1.0], [np.nan]])
    np.testing.assert_allclose(imp.statistics_, [1.0])
    imp.partial_fit([[5.0]])
    np.testing.assert_allclose(imp.transform([[np.nan]]), [[3.0]])


def test_imputer_column_without_data_stays_missing():
    imp = SimpleImputer().partial_fit([[1.0, np.nan]])
    out = imp.transform([[np.nan, np.nan]])
    assert out[0, 0] == 1.0 and np.isnan(out[0, 1])


def test_imputer_median_uses_window():
    imp = SimpleImputer(strategy="median", window=3)
    for c in chunks(np.arange(1.0, 7.0)[:, None], 2):
        imp.partial_fit(c)
    np.testing.assert_allclose(imp.statistics_, [5.0])  # median of 4, 5, 6


def test_imputer_most_frequent_strings_across_chunks():
    imp = SimpleImputer(strategy="most_frequent", missing_values="")
    imp.partial_fit([["N"], ["S"], [""]]).partial_fit([["S"], ["E"]])
    assert imp.statistics_.tolist() == ["S"]
    assert imp.transform([[""]]).tolist() == [["S"]]


def test_onehot_appends_new_categories_without_moving_columns():
    enc = OneHotEncoder().partial_fit([["b"], ["a"]])
    before = enc.transform([["b"]])
    enc.partial_fit([["c"]])
    after = enc.transform([["b"]])
    np.testing.assert_array_equal(after[:, :2], before)
    assert enc.get_feature_names_out(["dir"]).tolist() == ["dir_a", "dir_b", "dir_c"]


def test_onehot_fixed_categories_and_unknown():
    enc = OneHotEncoder(categories=[["a", "b"]], handle_unknown="ignore")
    enc.partial_fit([["a"]]).partial_fit([["z"]])
    assert [c.tolist() for c in enc.categories_] == [["a", "b"]]
    np.testing.assert_array_equal(enc.transform([["z"], ["b"]]), [[0, 0], [0, 1]])


@pytest.mark.parametrize("cls", [StandardScaler, MinMaxScaler, SimpleImputer, OneHotEncoder])
def test_width_change_and_not_fitted(cls):
    with pytest.raises(NotFittedError):
        cls().transform([[1.0]])
    model = cls().partial_fit([[1.0, 2.0]])
    with pytest.raises(ValueError, match="features"):
        model.partial_fit([[1.0, 2.0, 3.0]])