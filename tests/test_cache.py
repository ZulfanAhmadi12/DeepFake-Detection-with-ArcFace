"""Cache format (feature-spec §4): round-trip, validation, staleness, atomic write."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from deepfake_detector import cache

SHA = "a" * 64


def unit_rows(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(n, 512))
    return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)


def record(n: int = 4, total: int = 7) -> cache.CacheRecord:
    return cache.CacheRecord(
        embeddings=unit_rows(n),
        frame_idx=np.arange(0, 2 * n, 2, dtype=np.int32)[:n],
        pose=np.zeros((n, 3), dtype=np.float32),
        det_score=np.full(n, 0.9, dtype=np.float32),
        drop_counts=np.array([total - n, 0, 0], dtype=np.int32),
        total_frames=total,
        fps=25.0,
        spec_version=1,
        model_sha256=SHA,
    )


def test_round_trip_keeps_keys_and_dtypes(tmp_path: Path) -> None:
    path = cache.cache_path(tmp_path, "original", "006")
    original = record()
    cache.write(path, original)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {
            "embeddings",
            "frame_idx",
            "pose",
            "det_score",
            "drop_counts",
            "total_frames",
            "fps",
            "spec_version",
            "model_sha256",
        }
        assert data["total_frames"].dtype == np.int32 and data["total_frames"].shape == ()
        assert data["fps"].dtype == np.float32
        assert data["spec_version"].dtype == np.int32
        assert data["model_sha256"].shape == ()
    loaded = cache.read(path)
    np.testing.assert_array_equal(loaded.embeddings, original.embeddings)
    np.testing.assert_array_equal(loaded.frame_idx, original.frame_idx)
    assert (loaded.total_frames, loaded.model_sha256, loaded.kept) == (7, SHA, 4)


def test_empty_record_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    cache.write(path, record(n=0, total=5))
    loaded = cache.read(path)
    assert loaded.embeddings.shape == (0, 512)
    assert loaded.drop_counts.tolist() == [5, 0, 0]


def test_truncated_file_is_not_fresh_and_unreadable(tmp_path: Path) -> None:
    # A cut-off .npz raises zipfile.BadZipFile, which is not an OSError (review 001-r1 finding 3).
    path = tmp_path / "t.npz"
    cache.write(path, record())
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    assert not cache.is_fresh(path, 1, SHA)
    with pytest.raises(cache.READ_ERRORS):
        cache.read(path)


def test_no_temporary_file_left(tmp_path: Path) -> None:
    path = tmp_path / "Deepfakes" / "006_002.npz"
    cache.write(path, record())
    assert [p.name for p in path.parent.iterdir()] == ["006_002.npz"]


@pytest.mark.parametrize(
    ("spec_version", "sha", "fresh"),
    [(1, SHA, True), (0, SHA, False), (1, "b" * 64, False)],
)
def test_is_fresh(tmp_path: Path, spec_version: int, sha: str, fresh: bool) -> None:
    path = tmp_path / "v.npz"
    cache.write(path, record())
    assert cache.is_fresh(path, spec_version, sha) is fresh


def test_missing_or_corrupt_file_is_not_fresh(tmp_path: Path) -> None:
    assert not cache.is_fresh(tmp_path / "missing.npz", 1, SHA)
    broken = tmp_path / "broken.npz"
    broken.write_bytes(b"not a zip")
    assert not cache.is_fresh(broken, 1, SHA)


@pytest.mark.parametrize(
    "change",
    [
        {"embeddings": unit_rows(4) * 1.01},
        {"embeddings": unit_rows(4).astype(np.float64)},
        {"frame_idx": np.array([0, 2, 2, 4], dtype=np.int32)},
        {"drop_counts": np.array([1, 0, 0], dtype=np.int32)},
        {"pose": np.zeros((4, 2), dtype=np.float32)},
    ],
)
def test_invalid_record_is_rejected(tmp_path: Path, change: dict[str, np.ndarray]) -> None:
    bad = dataclasses.replace(record(), **change)
    path = tmp_path / "bad.npz"
    with pytest.raises(cache.CacheError):
        cache.write(path, bad)
    assert not path.exists()
