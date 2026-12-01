"""Per-video analysis shared by batch extraction and the app (plan 004, R9; feature-spec §§1-3).

``scan_frames`` is the one per-frame loop: decode every frame (§1), analyse the largest face and
apply the filters (§2), and collect the kept embeddings in frame order. ``extract.extract_video``
turns its output into a cache record; :func:`analyze_video` turns it into the 9 features of one
uploaded video. Embeddings and similarities stay in memory and are not returned by
``analyze_video``: only counts, the features and the histogram counts leave this module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import features
from .faces import FrameResult
from .figures import similarity_shares
from .filters import DROP_REASONS, MIN_VALID_FRAMES
from .video import Frame, Video

Analyse = Callable[[Frame], FrameResult]

MAX_FRAMES = 6000
"""Longest video the app analyses (plan 004 criterion 3); frame 6,001 refuses the video."""
PROGRESS_EVERY = 25
"""Frames between two progress updates (plan 004 criterion 5)."""

STEP_READING = "reading"
STEP_FACES = "faces"
STEP_COMPARING = "comparing"
Progress = Callable[[str, int, int], None]
"""``on_progress(step, n, m)``: step code, frames analysed so far, frames expected."""


class TooLongError(RuntimeError):
    """The video has more decoded frames than the limit (the container's count is not trusted)."""


@dataclass
class FrameScan:
    """Kept frames in frame order and drop counts per reason (feature-spec §§2, 4)."""

    embeddings: list[NDArray[np.float32]] = field(default_factory=list)
    frame_idx: list[int] = field(default_factory=list)
    pose: list[tuple[float, float, float]] = field(default_factory=list)
    det_score: list[float] = field(default_factory=list)
    drops: dict[str, int] = field(default_factory=lambda: dict.fromkeys(DROP_REASONS, 0))
    total_frames: int = 0
    fps: float = 0.0

    @property
    def kept(self) -> int:
        return len(self.embeddings)

    def add(self, index: int, result: FrameResult) -> None:
        if result.reason is not None:
            self.drops[result.reason] += 1
            return
        if result.face is None or result.embedding is None:
            raise RuntimeError("kept frame without face or embedding")
        self.embeddings.append(result.embedding)
        self.frame_idx.append(index)
        self.pose.append((result.face.pitch, result.face.yaw, result.face.roll))
        self.det_score.append(result.face.det_score)


def scan_frames(
    source: Path,
    analyse: Analyse,
    *,
    max_frames: int | None = None,
    on_frame: Callable[[int, int], None] | None = None,
) -> FrameScan:
    """Decode every frame of ``source``, analyse it and collect the kept ones.

    With ``max_frames``, decoding stops with :class:`TooLongError` as soon as frame
    ``max_frames + 1`` is decoded, before it is analysed. ``on_frame(n, m)`` is called after
    each analysed frame with the frames done so far and the container's frame count (at least
    ``n``; the container may be wrong). Raises ``video.VideoError`` for an unreadable video.
    """
    scan = FrameScan()
    with Video(source) as video:
        for index, frame in video:
            if max_frames is not None and index >= max_frames:
                raise TooLongError(f"more than {max_frames} frames")
            scan.add(index, analyse(frame))
            if on_frame is not None:
                on_frame(index + 1, max(video.frame_count, index + 1))
        scan.total_frames, scan.fps = video.frames_decoded, video.fps
    return scan


@dataclass(frozen=True)
class AnalysisResult:
    """Everything the app shows about one video; no frames, embeddings or similarities.

    ``status`` is a feature-spec §3 status (``ok``, ``not_enough_frames`` or
    ``degenerate_distribution``); ``values`` holds the 9 features only when it is ``ok``.
    ``below_hist`` and ``hist_counts`` are the similarity histogram on ``figures.SIM_EDGES``
    (empty when there are fewer than two kept frames).
    """

    status: str
    values: NDArray[np.float64] | None
    total_frames: int
    kept: int
    drops: dict[str, int]
    fps: float
    below_hist: int
    hist_counts: NDArray[np.int64]

    @property
    def duration_s(self) -> float | None:
        """Video length from decoded frames and container fps; None when fps is unknown."""
        return self.total_frames / self.fps if self.fps > 0 else None


def analyze_video(
    path: Path,
    analyse: Analyse,
    *,
    max_frames: int = MAX_FRAMES,
    on_progress: Progress | None = None,
) -> AnalysisResult:
    """Video file → frame counts, the 9 features (feature-spec §3) and the histogram counts.

    Raises ``video.VideoError`` (unreadable) and :class:`TooLongError` (over ``max_frames``).
    Too few kept frames or a degenerate distribution are returned as the result's ``status``.
    """

    def report(step: str, n: int, m: int) -> None:
        if on_progress is not None:
            on_progress(step, n, m)

    def on_frame(n: int, m: int) -> None:
        if n % PROGRESS_EVERY == 0:
            report(STEP_FACES, n, m)

    report(STEP_READING, 0, 0)
    scan = scan_frames(path, analyse, max_frames=max_frames, on_frame=on_frame)
    report(STEP_COMPARING, scan.total_frames, scan.total_frames)
    if scan.kept < MIN_VALID_FRAMES:
        return _result(scan, features.STATUS_NOT_ENOUGH_FRAMES, None, 0, np.zeros(0, np.int64))
    similarities = features.pairwise_similarities(np.array(scan.embeddings, dtype=np.float32))
    below, counts = similarity_shares(similarities)
    result = features.compute_features(similarities)
    return _result(scan, result.status, result.values, below, counts)


def _result(
    scan: FrameScan,
    status: str,
    values: NDArray[np.float64] | None,
    below: int,
    counts: NDArray[np.int64],
) -> AnalysisResult:
    return AnalysisResult(
        status=status,
        values=values,
        total_frames=scan.total_frames,
        kept=scan.kept,
        drops=dict(scan.drops),
        fps=scan.fps,
        below_hist=below,
        hist_counts=counts,
    )
