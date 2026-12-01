"""Feature table over the FF++ manifest and the embedding cache (feature-spec §7, R4, R5, R7).

Usage::

    uv run python -m deepfake_detector.featurize --manifest data/ff-c23/manifest.csv

Writes one row per manifest video (original before fake, in manifest order) to
``data/features/features_v<SPEC_VERSION>.csv``. Output names dataset video IDs and counts only.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import SPEC_VERSION, cache, features, weights
from .manifest import VIDEO_COLUMNS, read_rows, video_ref

DEFAULT_CACHE_DIR = Path("data/embeddings")
DEFAULT_OUT = Path(f"data/features/features_v{SPEC_VERSION}.csv")
MANIFEST_REQUIRED = ("pair_id", "source_id", *VIDEO_COLUMNS)

COLUMNS: tuple[str, ...] = (
    "video_id",
    "subset",
    "pair_id",
    "identities",
    "label",
    "total_frames",
    "n_valid",
    "n_pairs",
    "status",
    *features.FEATURE_NAMES,
    "spec_version",
    "model_sha256",
)
"""Column order of feature-spec §7."""


@dataclass(frozen=True)
class VideoRef:
    video_id: str  # file stem, e.g. "006" or "006_002"
    subset: str  # "original" or "Deepfakes"
    pair_id: str
    identities: str  # "006" or "006;002" (target;source)
    label: int  # 0 original, 1 deepfake

    @property
    def name(self) -> str:
        """``<subset>/<stem>``, unique across the dataset; used in messages."""
        return f"{self.subset}/{self.video_id}"


@dataclass(frozen=True)
class FeatureRow:
    video: VideoRef
    status: str
    total_frames: int | None = None  # None when there is no usable cache
    n_valid: int | None = None
    values: NDArray[np.float64] | None = None  # FEATURE_NAMES order, only when status is ok
    spec_version: int = SPEC_VERSION
    model_sha256: str = ""

    @property
    def n_pairs(self) -> int | None:
        return None if self.n_valid is None else self.n_valid * (self.n_valid - 1) // 2


def read_videos(manifest: Path) -> list[VideoRef]:
    """Both videos of every manifest row, in file order; duplicates are an error."""
    videos: list[VideoRef] = []
    seen: set[str] = set()
    for line, row in read_rows(manifest, MANIFEST_REQUIRED):
        pair_id, source_id = row["pair_id"], row["source_id"]
        for column, label, identities in (
            ("original_path", 0, pair_id),
            ("fake_path", 1, f"{pair_id};{source_id}"),
        ):
            subset, stem = video_ref(row[column], line, column)
            video = VideoRef(stem, subset, pair_id, identities, label)
            if video.name in seen:
                raise ValueError(f"manifest line {line}: duplicate video {video.name}")
            seen.add(video.name)
            videos.append(video)
    return videos


def featurize_video(video: VideoRef, cache_dir: Path, model_sha256: str) -> FeatureRow:
    path = cache.cache_path(cache_dir, video.subset, video.video_id)
    if not cache.is_fresh(path, SPEC_VERSION, model_sha256):
        return FeatureRow(video, features.STATUS_MISSING_CACHE)
    try:
        record = cache.read(path)
        result = features.video_features(record.embeddings)
    except cache.READ_ERRORS as exc:
        # Includes CacheError and NonUnitEmbeddingError (both ValueError). Only the type is
        # printed: messages of OS errors may hold paths.
        print(
            f"error: {video.name}: cache unreadable or invalid ({type(exc).__name__}); "
            f"counted as {features.STATUS_MISSING_CACHE}",
            file=sys.stderr,
        )
        return FeatureRow(video, features.STATUS_MISSING_CACHE)
    return FeatureRow(
        video,
        result.status,
        total_frames=record.total_frames,
        n_valid=record.kept,
        values=result.values,
        model_sha256=record.model_sha256,
    )


def build_table(videos: Sequence[VideoRef], cache_dir: Path, model_sha256: str) -> list[FeatureRow]:
    return [featurize_video(v, cache_dir, model_sha256) for v in videos]


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float | np.floating):
        return repr(float(value))  # shortest string that round-trips: no rounding
    return str(value)


def write_table(path: Path, rows: Sequence[FeatureRow]) -> None:
    """Write the CSV atomically (temporary file, then rename) with ``\\n`` line ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(COLUMNS)
            for row in rows:
                values = [None] * len(features.FEATURE_NAMES) if row.values is None else row.values
                v = row.video
                writer.writerow(
                    _cell(x)
                    for x in (
                        v.video_id,
                        v.subset,
                        v.pair_id,
                        v.identities,
                        v.label,
                        row.total_frames,
                        row.n_valid,
                        row.n_pairs,
                        row.status,
                        *values,
                        row.spec_version,
                        row.model_sha256,
                    )
                )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _int_or_none(text: str) -> int | None:
    return int(text) if text else None


def read_table(path: Path) -> list[FeatureRow]:
    """Read a feature table written by ``write_table``."""
    rows: list[FeatureRow] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("feature table columns do not match feature-spec §7")
        for r in reader:
            ok = r["status"] == features.STATUS_OK
            rows.append(
                FeatureRow(
                    VideoRef(
                        r["video_id"], r["subset"], r["pair_id"], r["identities"], int(r["label"])
                    ),
                    r["status"],
                    total_frames=_int_or_none(r["total_frames"]),
                    n_valid=_int_or_none(r["n_valid"]),
                    values=(
                        np.array([float(r[n]) for n in features.FEATURE_NAMES], dtype=np.float64)
                        if ok
                        else None
                    ),
                    spec_version=int(r["spec_version"]),
                    model_sha256=r["model_sha256"],
                )
            )
    return rows


def _median(values: list[int]) -> str:
    return f"{statistics.median(values):g}" if values else "n/a"


def print_summary(rows: Sequence[FeatureRow]) -> None:
    counts = Counter(r.status for r in rows)
    print("Status: " + ", ".join(f"{s}: {counts[s]}" for s in features.STATUSES))
    for subset in ("original", "Deepfakes"):
        cached = [r for r in rows if r.video.subset == subset and r.n_valid is not None]
        n_valid = [r.n_valid for r in cached if r.n_valid is not None]
        total = [r.total_frames for r in cached if r.total_frames is not None]
        print(
            f"{subset}: median n_valid {_median(n_valid)}, median total_frames {_median(total)} "
            f"({len(cached)} videos with a cache)"
        )
    not_ok = [f"{r.video.name} ({r.status})" for r in rows if r.status != features.STATUS_OK]
    if not_ok:
        print("Not ok: " + ", ".join(not_ok))


def main(argv: list[str] | None = None, model_sha256: str = weights.BUFFALO_L_SHA256) -> int:
    parser = argparse.ArgumentParser(prog="python -m deepfake_detector.featurize")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    try:
        videos = read_videos(args.manifest)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    rows = build_table(videos, args.cache_dir, model_sha256)
    try:
        write_table(args.out, rows)
    except OSError as exc:
        # Only the type: the message holds the output path (e.g. a CSV open in another program).
        print(f"error: cannot write the feature table ({type(exc).__name__})", file=sys.stderr)
        return 1
    print(f"Wrote {len(rows)} rows to {args.out}")
    print_summary(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
