"""Shared fixtures: tiny synthetic videos (no people) and synthetic embedding caches."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from deepfake_detector import SPEC_VERSION, cache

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
