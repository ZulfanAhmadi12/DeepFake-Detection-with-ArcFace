"""Pairwise similarities and the 9 features (feature-spec §3), on synthetic embeddings only."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from deepfake_detector import features
from deepfake_detector.filters import MIN_VALID_FRAMES


def unit_rows(n: int, seed: int = 0, dim: int = 512) -> NDArray[np.float32]:
    """Random unit-length rows; a shared offset makes similarities positive like real videos."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)) + 3.0
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_feature_names_follow_spec_order() -> None:
    assert features.FEATURE_NAMES == (
        "mean",
        "variance",
        "skewness",
        "kurtosis",
        "p25",
        "p50",
        "p75",
        "var_mean_ratio",
        "kurt_var_ratio",
    )


def test_pairwise_count_and_dtype() -> None:
    s = features.pairwise_similarities(unit_rows(7))
    assert s.dtype == np.float64
    assert s.shape == (7 * 6 // 2,)


def test_pairwise_matches_explicit_upper_triangle_loop() -> None:
    e = unit_rows(6, seed=1)
    expected = [float(np.dot(e[i], e[j])) for i in range(6) for j in range(i + 1, 6)]
    np.testing.assert_allclose(features.pairwise_similarities(e), expected, atol=1e-6)


def test_pairwise_has_no_self_pairs() -> None:
    # Self-pairs would contribute 1.0; the identity has only zero off-diagonal entries.
    s = features.pairwise_similarities(np.eye(5, 512, dtype=np.float32))
    assert s.shape == (10,) and not s.any()


@pytest.mark.parametrize("n", [0, 1])
def test_pairwise_of_fewer_than_two_rows_is_empty(n: int) -> None:
    assert features.pairwise_similarities(unit_rows(n)).shape == (0,)


def test_pairwise_rejects_non_unit_rows() -> None:
    e = unit_rows(4)
    e[2] *= 1.01
    with pytest.raises(features.NonUnitEmbeddingError):
        features.pairwise_similarities(e)


def test_compute_features_matches_scipy_and_numpy() -> None:
    s = features.pairwise_similarities(unit_rows(40, seed=2))
    mean, var = s.mean(), s.var(ddof=0)
    kurt = stats.kurtosis(s, fisher=True, bias=True)
    expected = [
        mean,
        var,
        stats.skew(s, bias=True),
        kurt,
        np.percentile(s, 25, method="linear"),
        np.percentile(s, 50, method="linear"),
        np.percentile(s, 75, method="linear"),
        var / mean,
        kurt / var,
    ]
    result = features.compute_features(s)
    assert result.status == features.STATUS_OK
    assert result.values is not None
    assert result.values.dtype == np.float64 and result.values.shape == (9,)
    np.testing.assert_allclose(result.values, expected, rtol=1e-12)


def test_compute_features_zero_variance_is_degenerate() -> None:
    result = features.compute_features(np.full(20, 0.8))
    assert result.status == features.STATUS_DEGENERATE and result.values is None


def test_compute_features_zero_mean_is_degenerate() -> None:
    result = features.compute_features(np.array([-0.5, 0.5, -0.25, 0.25]))
    assert result.status == features.STATUS_DEGENERATE and result.values is None


def test_compute_features_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        features.compute_features(np.array([], dtype=np.float64))


def test_tiny_variance_ratio_is_kept_as_computed() -> None:
    s = 0.9 + np.random.default_rng(3).normal(scale=1e-6, size=500)
    result = features.compute_features(s)
    assert result.values is not None and np.all(np.isfinite(result.values))
    assert result.values[8] == result.values[3] / result.values[1]


def test_video_features_below_min_frames() -> None:
    result = features.video_features(unit_rows(MIN_VALID_FRAMES - 1))
    assert result.status == features.STATUS_NOT_ENOUGH_FRAMES and result.values is None


@pytest.mark.parametrize("n", [0, 1])
def test_video_features_without_pairs(n: int) -> None:
    assert features.video_features(unit_rows(n)).status == features.STATUS_NOT_ENOUGH_FRAMES


def test_video_features_identical_embeddings_are_degenerate() -> None:
    e = np.repeat(unit_rows(1), MIN_VALID_FRAMES, axis=0)
    assert features.video_features(e).status == features.STATUS_DEGENERATE


def test_video_features_ok_at_min_frames() -> None:
    e = unit_rows(MIN_VALID_FRAMES, seed=4)
    result = features.video_features(e)
    assert result.status == features.STATUS_OK
    expected = features.compute_features(features.pairwise_similarities(e)).values
    assert result.values is not None and expected is not None
    np.testing.assert_array_equal(result.values, expected)


@pytest.mark.filterwarnings("ignore:Precision loss occurred:RuntimeWarning")
def test_non_finite_moments_are_degenerate() -> None:
    # Review r1 #1: variance ~1e-32 is not 0, but scipy's skew/kurtosis return NaN for it.
    s = np.full(1000, 0.7)
    s[0] = np.nextafter(0.7, 1.0)
    result = features.compute_features(s)
    assert result.status == features.STATUS_DEGENERATE and result.values is None
