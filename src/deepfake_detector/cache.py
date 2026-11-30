"""Embedding cache, one ``.npz`` per video (feature-spec §4).

Files are written under a temporary name and then renamed, so an interrupted run never leaves a
file that looks complete.
"""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .filters import DROP_REASONS

EMBEDDING_DIM = 512
UNIT_TOLERANCE = 1e-4
TMP_SUFFIX = ".tmp"
READ_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    ValueError,
    KeyError,
    EOFError,
    zipfile.BadZipFile,
)
"""Errors that mean a cache file is unreadable or truncated (treated as stale)."""


class CacheError(ValueError):
    """A record or file does not match the cache format."""


@dataclass(frozen=True)
class CacheRecord:
    embeddings: NDArray[np.float32]  # (N, 512), unit-length rows
    frame_idx: NDArray[np.int32]  # (N,), strictly increasing
    pose: NDArray[np.float32]  # (N, 3) pitch, yaw, roll
    det_score: NDArray[np.float32]  # (N,)
    drop_counts: NDArray[np.int32]  # (3,) no_face, low_score, pose
    total_frames: int
    fps: float
    spec_version: int
    model_sha256: str

    @property
    def kept(self) -> int:
        return int(self.embeddings.shape[0])

    def validate(self) -> None:
        n = self.kept
        checks = [
            (self.embeddings.dtype == np.float32, "embeddings dtype"),
            (self.embeddings.shape == (n, EMBEDDING_DIM), "embeddings shape"),
            (self.frame_idx.dtype == np.int32 and self.frame_idx.shape == (n,), "frame_idx"),
            (self.pose.dtype == np.float32 and self.pose.shape == (n, 3), "pose"),
            (self.det_score.dtype == np.float32 and self.det_score.shape == (n,), "det_score"),
            (
                self.drop_counts.dtype == np.int32
                and self.drop_counts.shape == (len(DROP_REASONS),),
                "drop_counts",
            ),
            (n + int(self.drop_counts.sum()) == self.total_frames, "frame counts"),
            (bool(np.all(np.diff(self.frame_idx) > 0)), "frame_idx not increasing"),
        ]
        if n:
            norms = np.linalg.norm(self.embeddings.astype(np.float64), axis=1)
            checks.append((bool(np.all(np.abs(norms - 1.0) < UNIT_TOLERANCE)), "unit length"))
        failed = [name for ok, name in checks if not ok]
        if failed:
            raise CacheError(f"invalid cache record: {', '.join(failed)}")


def cache_path(cache_dir: Path, subset: str, video_stem: str) -> Path:
    return cache_dir / subset / f"{video_stem}.npz"


def write(path: Path, record: CacheRecord) -> None:
    """Validate and write atomically (temporary file, then rename)."""
    record.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + TMP_SUFFIX)
    try:
        with tmp.open("wb") as fh:
            np.savez(
                fh,
                embeddings=record.embeddings,
                frame_idx=record.frame_idx,
                pose=record.pose,
                det_score=record.det_score,
                drop_counts=record.drop_counts,
                total_frames=np.int32(record.total_frames),
                fps=np.float32(record.fps),
                spec_version=np.int32(record.spec_version),
                model_sha256=np.str_(record.model_sha256),
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read(path: Path) -> CacheRecord:
    with np.load(path, allow_pickle=False) as data:
        record = CacheRecord(
            embeddings=data["embeddings"],
            frame_idx=data["frame_idx"],
            pose=data["pose"],
            det_score=data["det_score"],
            drop_counts=data["drop_counts"],
            total_frames=int(data["total_frames"]),
            fps=float(data["fps"]),
            spec_version=int(data["spec_version"]),
            model_sha256=str(data["model_sha256"]),
        )
    record.validate()
    return record


def is_fresh(path: Path, spec_version: int, model_sha256: str) -> bool:
    """True if ``path`` is a readable cache file for this spec version and model hash."""
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                int(data["spec_version"]) == spec_version
                and str(data["model_sha256"]) == model_sha256
            )
    except READ_ERRORS:
        return False
