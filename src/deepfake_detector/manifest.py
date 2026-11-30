"""Reading the FF++ pair manifest (``data/ff-c23/manifest.csv``), shared by extract and featurize.

Each row names an original video and its paired fake by paths relative to the manifest's folder,
e.g. ``original/006.mp4`` and ``Deepfakes/006_002.mp4``.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

VIDEO_COLUMNS = ("original_path", "fake_path")
SUBSETS = ("original", "Deepfakes")
"""Allowed video folder names; they become ``<subset>`` in the cache path (feature-spec §4)."""


def read_rows(manifest: Path, required: tuple[str, ...]) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield (line number, row) in file order; raise ValueError if a required column is absent."""
    with manifest.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"manifest lacks columns: {', '.join(missing)}")
        for row in reader:
            yield reader.line_num, row


def video_ref(relative_path: str, line: int, column: str) -> tuple[str, str]:
    """(subset, stem) of a manifest video path.

    The subset is the video's folder name only and must be one of SUBSETS (feature-spec §4), so
    cache files built from it always stay under the cache dir, even for absolute paths.
    """
    rel = Path(relative_path)
    subset = rel.parent.name
    if subset not in SUBSETS:
        raise ValueError(
            f"manifest line {line}, {column}: folder must be one of {', '.join(SUBSETS)}, "
            f"got {subset!r}"
        )
    return subset, rel.stem
