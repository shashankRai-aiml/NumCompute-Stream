"""Tests for numcompute_stream.stats."""

import numpy as np
import pytest

from numcompute_stream.stats import StreamingStats, merge_moments

RNG = np.random.default_rng(0)


def chunks(X, size):
    return [X[i:i + size] for i in range(0, len(X), size)]


@pytest.mark.parametrize("size", [1, 7, 50, 1000])
def test_streamed_mean_var_match_full_data(size):
    X = RNG.normal(5, 3, size=(300, 4))
    s = StreamingStats()
    for c in chunks(X, size):
        s.update_stats(c)
    np.testing.assert_allclose(s.mean_, X.mean(axis=0))
    np.testing.assert_allclose(s.var_, X.var(axis=0))
    np.testing.assert_allclose(s.min_, X.min(axis=0))
    np.testing.assert_allclose(s.max_, X.max(axis=0))
    assert s.n_seen_.tolist() == [300] * 4


def test_nan_is_ignored_per_column():
    s = StreamingStats().update_stats([[1.0, np.nan], [3.0, np.nan]]).update_stats([[np.nan, 10.0]])
    np.testing.assert_allclose(s.mean_, [2.0, 10.0])
    assert s.n_seen_.tolist() == [2, 1]


def test_column_never_seen_gives_nan():
    s = StreamingStats().update_stats([[1.0, np.nan]])
    assert np.isnan(s.mean_[1]) and np.isnan(s.var_[1])
    assert np.isnan(s.quantile(0.5)[1])


def test_zero_variance_chunks():
    s = StreamingStats()
    for _ in range(3):
        s.update_stats(np.full((5, 2), 7.0))
    np.testing.assert_array_equal(s.var_, [0.0, 0.0])


def test_large_offset_is_stable():
    X = 1e9 + RNG.normal(size=(1000, 1))
    s = StreamingStats()
    for c in chunks(X, 100):
        s.update_stats(c)
    np.testing.assert_allclose(s.var_, X.var(axis=0), rtol=1e-6)


def test_one_dimensional_chunk_and_empty_chunk():
    s = StreamingStats().update_stats([1.0, 2.0, 3.0]).update_stats(np.empty((0, 1)))
    assert s.n_features_in_ == 1 and s.n_chunks_ == 1
    np.testing.assert_allclose(s.mean_, [2.0])


def test_window_keeps_only_recent_rows():
    s = StreamingStats(window=5)
    for c in chunks(np.arange(12.0)[:, None], 4):
        s.update_stats(c)
    np.testing.assert_array_equal(s.window_data().ravel(), [7, 8, 9, 10, 11])
    np.testing.assert_allclose(s.quantile(0.5), [9.0])
    np.testing.assert_allclose(s.mean_, [5.5])  # mean still covers all 12 rows


def test_quantiles_without_window_match_numpy():
    X = RNG.normal(size=(200, 3))
    s = StreamingStats(window=None)
    for c in chunks(X, 30):
        s.update_stats(c)
    np.testing.assert_allclose(s.quantile([0.1, 0.5, 0.9]), np.quantile(X, [0.1, 0.5, 0.9], axis=0))


def test_fixed_range_histogram_is_cumulative():
    X = RNG.uniform(0, 10, size=(500, 2))
    s = StreamingStats(bins=5, hist_range=(0, 10), window=10)
    for c in chunks(X, 37):
        s.update_stats(c)
    counts, edges = s.histogram(1)
    expected, _ = np.histogram(X[:, 1], bins=5, range=(0, 10))
    np.testing.assert_array_equal(counts, expected)
    assert counts.sum() == 500 and edges[0] == 0 and edges[-1] == 10


def test_window_histogram_and_constant_column():
    s = StreamingStats(bins=4).update_stats(np.full((6, 1), 3.0))
    counts, edges = s.histogram()
    assert counts.sum() == 6 and edges[0] < 3 < edges[-1]


def test_merge_moments_matches_concatenation():
    a, b = RNG.normal(size=40), RNG.normal(3, 2, size=25)
    c, m, s = merge_moments(np.array([40]), np.array([a.mean()]), np.array([a.var() * 40]),
                            np.array([25]), np.array([b.mean()]), np.array([b.var() * 25]))
    both = np.concatenate([a, b])
    np.testing.assert_allclose([m[0], s[0] / c[0]], [both.mean(), both.var()])


def test_reset_and_aliases():
    s = StreamingStats()
    s.update([[1.0]]).partial_fit([[3.0]])
    assert s.n_chunks_ == 2
    s.reset()
    with pytest.raises(ValueError, match="no data yet"):
        _ = s.mean_


@pytest.mark.parametrize(
    "kwargs, msg",
    [({"window": 0}, "window"), ({"bins": 0}, "bins"), ({"hist_range": (5, 1)}, "hist_range")],
)
def test_invalid_constructor_arguments(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        StreamingStats(**kwargs)


def test_invalid_chunks():
    s = StreamingStats().update_stats([[1.0, 2.0]])
    with pytest.raises(ValueError, match="columns"):
        s.update_stats([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="infinite"):
        s.update_stats([[np.inf, 1.0]])
    with pytest.raises(ValueError, match="q must be"):
        s.quantile(1.5)