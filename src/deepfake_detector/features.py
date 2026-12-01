"""Pairwise identity similarity and the 9 distribution features (feature-spec §3, R4, R5).

Pure functions on arrays, no I/O. A video's kept embeddings E (N x 512, unit rows) give the
similarities s = strict upper triangle of E·Eᵀ; the 9 statistics of s are its feature vector.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from .cache import UNIT_TOLERANCE
from .filters import MIN_VALID_FRAMES

FEATURE_NAMES: tuple[str, ...] = (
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
"""Feature order of feature-spec §3; the feature table and the model use this order."""

STATUS_OK = "ok"
STATUS_NOT_ENOUGH_FRAMES = "not_enough_frames"
STATUS_DEGENERATE = "degenerate_distribution"
STATUS_MISSING_CACHE = "missing_cache"
STATUSES = (STATUS_OK, STATUS_NOT_ENOUGH_FRAMES, STATUS_DEGENERATE, STATUS_MISSING_CACHE)


class NonUnitEmbeddingError(ValueError):
    """An embedding row is not unit length within feature-spec §3's tolerance."""


@dataclass(frozen=True)
class FeatureResult:
    status: str
    values: NDArray[np.float64] | None  # the 9 features in FEATURE_NAMES order, only if ok


def pairwise_similarities(embeddings: NDArray[np.float32]) -> NDArray[np.float64]:
    """Strict upper triangle (k=1) of E·Eᵀ as float64: N(N-1)/2 values, no self-pairs."""
    e = np.asarray(embeddings, dtype=np.float32)
    n = e.shape[0]
    if n:
        norms = np.linalg.norm(e.astype(np.float64), axis=1)
        if not np.all(np.abs(norms - 1.0) < UNIT_TOLERANCE):
            raise NonUnitEmbeddingError("embedding rows must be unit length")
    gram = e @ e.T
    rows, cols = np.triu_indices(n, k=1)
    return gram[rows, cols].astype(np.float64)


def compute_features(similarities: NDArray[np.float64]) -> FeatureResult:
    """The 9 features of feature-spec §3, or ``degenerate_distribution`` if a ratio is undefined
    or any value is not finite."""
    s = np.asarray(similarities, dtype=np.float64)
    if s.size == 0:
        raise ValueError("no similarities: need at least two embeddings")
    mean = float(np.mean(s))
    variance = float(np.var(s, ddof=0))
    # The variance of a sample is 0 exactly when all values are equal; floating-point np.var
    # can return ~1e-33 for such a sample, so equality is tested directly. Checked before
    # scipy: skew/kurtosis of a constant sample are undefined (NaN + warning).
    if variance == 0.0 or bool(np.all(s == s[0])) or mean == 0.0:
        return FeatureResult(STATUS_DEGENERATE, None)
    kurtosis = float(stats.kurtosis(s, fisher=True, bias=True))
    p25, p50, p75 = np.percentile(s, [25, 50, 75], method="linear")
    values = np.array(
        [
            mean,
            variance,
            float(stats.skew(s, bias=True)),
            kurtosis,
            p25,
            p50,
            p75,
            variance / mean,
            kurtosis / variance,  # may be very large for tiny variances; kept as computed
        ],
        dtype=np.float64,
    )
    # feature-spec §3 (amended 2026-12-01): scipy's moments turn NaN when the variance is tiny
    # but not 0 (precision loss); such a video has no usable feature vector either.
    if not np.all(np.isfinite(values)):
        return FeatureResult(STATUS_DEGENERATE, None)
    return FeatureResult(STATUS_OK, values)


def video_features(embeddings: NDArray[np.float32]) -> FeatureResult:
    """Status rules of feature-spec §§2-3 applied to one video's kept embeddings."""
    if embeddings.shape[0] < MIN_VALID_FRAMES:
        return FeatureResult(STATUS_NOT_ENOUGH_FRAMES, None)
    return compute_features(pairwise_similarities(embeddings))
