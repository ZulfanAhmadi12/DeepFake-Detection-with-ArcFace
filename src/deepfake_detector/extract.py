"""Batch extraction of per-frame embeddings over the FF++ manifest (R1-R3).

Usage::

    uv run python -m deepfake_detector.extract --manifest data/ff-c23/manifest.csv

Paths in the manifest are relative to the manifest's folder. Each video becomes
``<cache-dir>/<subset>/<stem>.npz`` (feature-spec §4). Videos whose cache matches the current
SPEC_VERSION and model hash are skipped, so an interrupted run resumes where it stopped.
Output names dataset video IDs only, never frames or embeddings.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import SPEC_VERSION, cache, weights
from .faces import FaceModel, FrameResult
from .filters import DROP_REASONS
from .video import Frame, Video

MANIFEST_COLUMNS = ("original_path", "fake_path")
SUBSETS = ("original", "Deepfakes")
"""Allowed video folder names; they become ``<subset>`` in the cache path (feature-spec §4)."""
DEFAULT_CACHE_DIR = Path("data/embeddings")

Analyse = Callable[[Frame], FrameResult]


@dataclass(frozen=True)
class VideoJob:
    video_id: str  # e.g. "original/006" or "Deepfakes/006_002"
    source: Path
    target: Path


@dataclass
class Summary:
    cached: int = 0
    skipped: int = 0
    failed: list[str] = field(default_factory=list)
    kept_ratios: list[float] = field(default_factory=list)


def read_manifest(manifest: Path, cache_dir: Path) -> list[VideoJob]:
    """One job per manifest cell in ``MANIFEST_COLUMNS``, in file order, without duplicates."""
    root = manifest.parent
    jobs: list[VideoJob] = []
    seen: set[str] = set()
    with manifest.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in MANIFEST_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"manifest lacks columns: {', '.join(missing)}")
        for row in reader:
            for column in MANIFEST_COLUMNS:
                rel = Path(row[column])
                # Subset is the video's folder name only and must be one of SUBSETS
                # (feature-spec §4), so cache files always stay under cache_dir.
                subset, stem = rel.parent.name, rel.stem
                if subset not in SUBSETS:
                    raise ValueError(
                        f"manifest line {reader.line_num}, {column}: folder must be one of "
                        f"{', '.join(SUBSETS)}, got {subset!r}"
                    )
                video_id = f"{subset}/{stem}"
                if video_id in seen:
                    continue
                seen.add(video_id)
                jobs.append(
                    VideoJob(video_id, root / rel, cache.cache_path(cache_dir, subset, stem))
                )
    return jobs


def extract_video(source: Path, analyse: Analyse, model_sha256: str) -> cache.CacheRecord:
    """Decode every frame, filter, and collect kept embeddings in frame order."""
    embeddings: list[np.ndarray] = []
    frame_idx: list[int] = []
    pose: list[tuple[float, float, float]] = []
    det_score: list[float] = []
    drops = dict.fromkeys(DROP_REASONS, 0)
    with Video(source) as video:
        for index, frame in video:
            result = analyse(frame)
            if result.reason is not None:
                drops[result.reason] += 1
                continue
            if result.face is None or result.embedding is None:
                raise RuntimeError("kept frame without face or embedding")
            embeddings.append(result.embedding)
            frame_idx.append(index)
            pose.append((result.face.pitch, result.face.yaw, result.face.roll))
            det_score.append(result.face.det_score)
        total, fps = video.frames_decoded, video.fps
    return cache.CacheRecord(
        embeddings=np.array(embeddings, dtype=np.float32).reshape(-1, cache.EMBEDDING_DIM),
        frame_idx=np.array(frame_idx, dtype=np.int32),
        pose=np.array(pose, dtype=np.float32).reshape(-1, 3),
        det_score=np.array(det_score, dtype=np.float32),
        drop_counts=np.array([drops[r] for r in DROP_REASONS], dtype=np.int32),
        total_frames=total,
        fps=fps,
        spec_version=SPEC_VERSION,
        model_sha256=model_sha256,
    )


def _kept_ratio(record: cache.CacheRecord) -> float:
    return record.kept / record.total_frames if record.total_frames else 0.0


def run(jobs: list[VideoJob], analyse: Analyse, model_sha256: str) -> Summary:
    summary = Summary()
    width = len(str(len(jobs)))
    for n, job in enumerate(jobs, start=1):
        prefix = f"[{n:>{width}}/{len(jobs)}] {job.video_id}:"
        if cache.is_fresh(job.target, SPEC_VERSION, model_sha256):
            summary.skipped += 1
            with contextlib.suppress(*cache.READ_ERRORS):
                summary.kept_ratios.append(_kept_ratio(cache.read(job.target)))
            print(f"{prefix} skipped (cached)", flush=True)
            continue
        start = time.perf_counter()
        try:
            record = extract_video(job.source, analyse, model_sha256)
            cache.write(job.target, record)
        except Exception as exc:
            # Any per-video failure (decoder, OpenCV, InsightFace alignment asserts, ...) is
            # recorded and the batch goes on; KeyboardInterrupt is not an Exception, so Ctrl+C
            # still stops the run. Only the type is printed: messages may hold paths or data.
            summary.failed.append(job.video_id)
            print(f"{prefix} FAILED ({type(exc).__name__})", flush=True)
            continue
        summary.cached += 1
        ratio = _kept_ratio(record)
        summary.kept_ratios.append(ratio)
        print(
            f"{prefix} kept {record.kept}/{record.total_frames} ({ratio:.0%}) "
            f"in {time.perf_counter() - start:.1f}s",
            flush=True,
        )
    return summary


def print_summary(summary: Summary) -> None:
    median = statistics.median(summary.kept_ratios) if summary.kept_ratios else float("nan")
    print(
        f"Done: cached {summary.cached}, skipped {summary.skipped}, "
        f"failed {len(summary.failed)}; median kept-frame ratio {median:.1%}"
    )
    if summary.failed:
        print("Failed: " + ", ".join(summary.failed))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m deepfake_detector.extract")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--models-dir", type=Path, default=weights.DEFAULT_MODELS_DIR)
    parser.add_argument("--cpu", action="store_true", help="do not try the CUDA provider")
    args = parser.parse_args(argv)

    try:
        jobs = read_manifest(args.manifest, args.cache_dir)
        model = FaceModel(args.models_dir, prefer_gpu=not args.cpu)
    except (weights.WeightsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if model.cuda_fallback:
        print("Notice: CUDA provider unavailable, falling back to CPU (slower).")
    print(f"Provider: {model.provider}; {len(jobs)} videos")
    summary = run(jobs, model.analyse, weights.BUFFALO_L_SHA256)
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
