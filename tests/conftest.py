"""Shared fixtures: tiny synthetic videos (no people), synthetic embedding caches and feature
tables."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from deepfake_detector import SPEC_VERSION, cache, features, featurize

MakeVideo = Callable[[str, int], Path]
Dataset = tuple[Path, Path]  # (manifest, cache dir)
SHA = "c" * 64


@pytest.fixture
def make_video(tmp_path: Path) -> MakeVideo:
    """Write a 64x48 MJPG .avi whose frame i is filled with grey level i (no faces)."""

    def _make(name: str, frames: int) -> Path:
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 25.0, (64, 48))
        assert writer.isOpened()
        for i in range(frames):
            writer.write(np.full((48, 64, 3), i * 10 % 256, dtype=np.uint8))
        writer.release()
        return path

    return _make


def unit_rows(n: int, seed: int) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, cache.EMBEDDING_DIM)) + 3.0
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def write_cache(
    cache_dir: Path, subset: str, stem: str, e: NDArray[np.float32], sha: str = SHA
) -> Path:
    n = e.shape[0]
    record = cache.CacheRecord(
        embeddings=e,
        frame_idx=np.arange(n, dtype=np.int32),
        pose=np.zeros((n, 3), dtype=np.float32),
        det_score=np.full(n, 0.9, dtype=np.float32),
        drop_counts=np.array([3, 0, 2], dtype=np.int32),
        total_frames=n + 5,
        fps=25.0,
        spec_version=SPEC_VERSION,
        model_sha256=sha,
    )
    path = cache.cache_path(cache_dir, subset, stem)
    cache.write(path, record)
    return path


def write_manifest(folder: Path, pairs: list[tuple[str, str]]) -> Path:
    """``pairs`` are (pair_id, source_id); paths follow the FF++ layout."""
    lines = ["pair_id,original_path,fake_path,fake_method,source_id"]
    for pair_id, source_id in pairs:
        lines.append(
            f"{pair_id},original/{pair_id}.mp4,Deepfakes/{pair_id}_{source_id}.mp4,"
            f"Deepfakes,{source_id}"
        )
    path = folder / "manifest.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    """Two pairs, all four caches valid."""
    emb = tmp_path / "emb"
    write_cache(emb, "original", "006", unit_rows(60, 1))
    write_cache(emb, "Deepfakes", "006_002", unit_rows(55, 2))
    write_cache(emb, "original", "025", unit_rows(70, 3))
    write_cache(emb, "Deepfakes", "025_067", unit_rows(65, 4))
    return write_manifest(tmp_path, [("006", "002"), ("025", "067")]), emb


def write_feature_table(
    path: Path,
    n_pairs: int,
    *,
    seed: int = 0,
    shift: float = 3.0,
    shuffle_labels: bool = False,
    chains: int = 0,
    sha: str = SHA,
    spec_version: int = SPEC_VERSION,
    not_ok: int = 0,
) -> Path:
    """A synthetic feature table (feature-spec §7): ``n_pairs`` originals and their fakes.

    Fake features are the real ones' distribution shifted by ``shift`` (separable for a large
    shift). Sources are outside the target set except for the first ``chains`` pairs, whose
    fake uses the next pair's target (linking the two pairs into one group). The last
    ``not_ok`` originals get status ``not_enough_frames``. ``shuffle_labels`` draws the labels
    at random, independent of the features.
    """
    rng = np.random.default_rng(seed)
    rows: list[featurize.FeatureRow] = []
    for i in range(n_pairs):
        pair = f"{i:03d}"
        source = f"{(i + 1):03d}" if i < chains else f"{500 + i:03d}"
        for subset, label, video_id, identities in (
            ("original", 0, pair, pair),
            ("Deepfakes", 1, f"{pair}_{source}", f"{pair};{source}"),
        ):
            values = rng.normal(size=len(features.FEATURE_NAMES)) + shift * label
            shown = int(rng.integers(0, 2)) if shuffle_labels else label
            excluded = subset == "original" and i >= n_pairs - not_ok
            rows.append(
                featurize.FeatureRow(
                    featurize.VideoRef(video_id, subset, pair, identities, shown),
                    features.STATUS_NOT_ENOUGH_FRAMES if excluded else features.STATUS_OK,
                    total_frames=400 + i,
                    n_valid=10 if excluded else 380 + i,
                    values=None if excluded else values.astype(np.float64),
                    spec_version=spec_version,
                    model_sha256=sha,
                )
            )
    featurize.write_table(path, rows)
    return path
