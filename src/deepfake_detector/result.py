"""Result wording, caveats and the download payload (plan 004 R10, R12). Pure, no Streamlit.

The probability is shown as a whole percent; the plain-words lean is read from that shown
percent, so the headline and the lean can never disagree. The bands are a wording choice only;
the model's 0.5 threshold is not shown (plan 004 criterion 6).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from . import app_text
from .analyze import AnalysisResult
from .features import FEATURE_NAMES
from .filters import LOW_SCORE, NO_FACE, POSE
from .paper import PAPER_TABLE1

LEAN_REAL_BELOW = 35
"""Shown percent below this leans towards real (planner choice, plan 004 criterion 6)."""
LEAN_DEEPFAKE_ABOVE = 65
"""Shown percent above this leans towards deepfake; 35-65 inclusive is uncertain."""
SHORT_VIDEO_FRAMES = 2000
"""Fewer usable frames than this shows the short-video caveat (plan 004 criterion 7)."""

LEAN_REAL = "real"
LEAN_UNCERTAIN = "uncertain"
LEAN_DEEPFAKE = "deepfake"
LEAN_TEXT = {
    LEAN_REAL: app_text.LEAN_REAL,
    LEAN_UNCERTAIN: app_text.LEAN_UNCERTAIN,
    LEAN_DEEPFAKE: app_text.LEAN_DEEPFAKE,
}


def whole_percent(x: float) -> int:
    """A fraction as a whole percent, rounded half up. ``x * 100`` is first rounded to 9
    decimals so float noise cannot move an exact half (0.765 * 100 is 76.49999999999999)."""
    return math.floor(round(x * 100, 9) + 0.5)


def percent(p: float) -> int:
    """P(deepfake) as the whole percent shown on screen, rounded half up."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    return whole_percent(p)


def lean(p: float) -> str:
    """Lean code for the shown percent of ``p``: ``real``, ``uncertain`` or ``deepfake``."""
    shown = percent(p)
    if shown < LEAN_REAL_BELOW:
        return LEAN_REAL
    if shown > LEAN_DEEPFAKE_ABOVE:
        return LEAN_DEEPFAKE
    return LEAN_UNCERTAIN


def headline(p: float) -> str:
    return app_text.HEADLINE.format(p=percent(p))


def _one_decimal(x: float) -> str:
    return f"{x:.1f}"


def frames_line(analysis: AnalysisResult) -> str:
    duration = analysis.duration_s
    return app_text.FRAMES_LINE.format(
        kept=f"{analysis.kept:,}",
        decoded=f"{analysis.total_frames:,}",
        seconds="?" if duration is None else _one_decimal(duration),
        no_face=f"{analysis.drops[NO_FACE]:,}",
        low_score=f"{analysis.drops[LOW_SCORE]:,}",
        pose=f"{analysis.drops[POSE]:,}",
    )


def _paper_accuracy(frames: int) -> str:
    accuracy = next(acc for n, acc, _ in PAPER_TABLE1 if n == frames)
    return _one_decimal(100 * accuracy)


@dataclass(frozen=True)
class Caveats:
    """Notes shown under the result; ``short_video`` and ``dropped`` are None when they do not
    apply."""

    training: str
    largest_face: str
    short_video: str | None
    dropped: str | None


def training_numbers(meta: Mapping[str, Any]) -> tuple[int, int]:
    """(training videos, grouped-CV accuracy as a whole percent) from the model's meta file
    (feature-spec §5); shared by the training caveat and the About text (plan 005 criterion 8)."""
    n_train = sum(int(n) for n in meta["n_train"].values())
    return n_train, whole_percent(float(meta["cv_summary"]["accuracy"]["mean"]))


def about_text(meta: Mapping[str, Any]) -> str:
    n_train, cv_accuracy = training_numbers(meta)
    return app_text.ABOUT_TEXT.format(n_train=n_train, cv_accuracy=cv_accuracy)


def caveats(analysis: AnalysisResult, meta: Mapping[str, Any]) -> Caveats:
    """Caveat texts for one result; every number comes from the analysis, the model's meta file
    (feature-spec §5) or ``PAPER_TABLE1``."""
    n_train, cv_accuracy = training_numbers(meta)
    short = None
    if analysis.kept < SHORT_VIDEO_FRAMES:
        frames = [n for n, _, _ in PAPER_TABLE1]
        short = app_text.CAVEAT_SHORT.format(
            kept=f"{analysis.kept:,}",
            acc500=_paper_accuracy(min(frames)),
            acc4000=_paper_accuracy(max(frames)),
        )
    dropped_frames = analysis.total_frames - analysis.kept
    return Caveats(
        training=app_text.CAVEAT_TRAINING.format(n_train=n_train, cv_accuracy=cv_accuracy),
        largest_face=app_text.CAVEAT_LARGEST_FACE,
        short_video=short,
        dropped=app_text.WARNING_DROPPED if 2 * dropped_frames > analysis.total_frames else None,
    )


def download_payload(
    analysis: AnalysisResult, p: float, meta: Mapping[str, Any], app_version: str
) -> dict[str, Any]:
    """The results file (plan 004 criterion 11): numbers only, no file name, path, frames or
    embeddings."""
    if analysis.values is None:
        raise ValueError("no features: only a scored result can be downloaded")
    duration = analysis.duration_s
    return {
        "p_deepfake": p,
        "lean": lean(p),
        "frames": {
            "decoded": analysis.total_frames,
            "kept": analysis.kept,
            "dropped": dict(analysis.drops),
        },
        "duration_s": None if duration is None else round(duration, 3),
        "features": {
            name: float(v) for name, v in zip(FEATURE_NAMES, analysis.values, strict=True)
        },
        "model": {
            "spec_version": meta["spec_version"],
            "trained_at": meta["trained_at"],
            "model_sha256": meta["model_sha256"],
        },
        "app_version": app_version,
    }
