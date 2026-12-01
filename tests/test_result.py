"""Result wording, caveat selection and the download payload (plan 004 T2)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from deepfake_detector import analyze, app_support, app_text, result
from deepfake_detector.analyze import AnalysisResult
from deepfake_detector.features import FEATURE_NAMES, STATUS_OK
from deepfake_detector.figures import SIM_LOW
from deepfake_detector.filters import MIN_VALID_FRAMES
from deepfake_detector.paper import PAPER_TABLE1

META: dict[str, Any] = {
    "spec_version": 1,
    "trained_at": "2026-12-01T05:28:05+00:00",
    "model_sha256": "a" * 64,
    "n_train": {"original": 147, "Deepfakes": 149},
    "cv_summary": {"accuracy": {"mean": 0.7772628092733295, "std": 0.036}},
}


def analysis(
    kept: int, total: int, fps: float = 25.0, drops: tuple[int, int, int] | None = None
) -> AnalysisResult:
    drops = drops or (total - kept, 0, 0)
    assert sum(drops) == total - kept
    return AnalysisResult(
        status=STATUS_OK,
        values=np.linspace(0.1, 0.9, 9),
        total_frames=total,
        kept=kept,
        drops=dict(zip(("no_face", "low_score", "pose"), drops, strict=True)),
        fps=fps,
        below_hist=0,
        hist_counts=np.zeros(60, dtype=np.int64),
    )


@pytest.mark.parametrize(
    ("p", "shown", "lean"),
    [
        (0.0, 0, "real"),
        (0.344, 34, "real"),
        (0.349, 35, "uncertain"),  # shows 35 %, so it reads as uncertain, matching the screen
        (0.35, 35, "uncertain"),
        (0.65, 65, "uncertain"),
        (0.654, 65, "uncertain"),
        (0.655, 66, "deepfake"),
        (0.651 + 0.01, 66, "deepfake"),
        (1.0, 100, "deepfake"),
    ],
)
def test_lean_bands_follow_the_shown_percent(p: float, shown: int, lean: str) -> None:
    assert result.percent(p) == shown
    assert result.lean(p) == lean
    assert result.headline(p) == f"{shown} % estimated chance that this is a deepfake"


def test_lean_texts_never_bare_labels() -> None:
    for text in result.LEAN_TEXT.values():
        assert text.strip(".").upper() not in {"FAKE", "REAL"}


@pytest.mark.parametrize("p", [-0.01, 1.01, float("nan")])
def test_percent_rejects_non_probabilities(p: float) -> None:
    with pytest.raises(ValueError):
        result.percent(p)


def test_frames_line() -> None:
    line = result.frames_line(analysis(1200, 1500, drops=(200, 40, 60)))
    assert line == (
        "1,200 of 1,500 frames usable (60.0 s of video). Dropped: 200 without a face, "
        "40 unclear face, 60 head turned too far."
    )


def test_always_caveats_read_numbers_from_meta() -> None:
    notes = result.caveats(analysis(3000, 3000), META)
    assert "296 FaceForensics++ videos" in notes.training
    assert "right about 78 % of the time" in notes.training
    assert notes.largest_face == app_text.CAVEAT_LARGEST_FACE
    assert notes.short_video is None and notes.dropped is None


def test_short_video_caveat_below_2000_kept_frames() -> None:
    acc = {n: a for n, a, _ in PAPER_TABLE1}
    assert result.caveats(analysis(2000, 2000), META).short_video is None
    short = result.caveats(analysis(1999, 2000), META).short_video
    assert short is not None
    assert "1,999 usable frames" in short
    assert f"{100 * acc[500]:.1f} % accuracy at 500 frames" in short
    assert f"{100 * acc[4000]:.1f} % at 4,000" in short


def test_dropped_warning_above_half() -> None:
    assert result.caveats(analysis(500, 1000), META).dropped is None  # exactly half
    assert result.caveats(analysis(499, 1000), META).dropped == app_text.WARNING_DROPPED


def test_download_payload_keys_and_no_names() -> None:
    a = analysis(1200, 1500, drops=(200, 40, 60))
    payload = result.download_payload(a, 0.8, META, "0.1.0")
    assert set(payload) == {
        "p_deepfake",
        "lean",
        "frames",
        "duration_s",
        "features",
        "model",
        "app_version",
    }
    assert payload["p_deepfake"] == 0.8 and payload["lean"] == "deepfake"
    assert payload["frames"] == {
        "decoded": 1500,
        "kept": 1200,
        "dropped": {"no_face": 200, "low_score": 40, "pose": 60},
    }
    assert payload["duration_s"] == 60.0
    assert list(payload["features"]) == list(FEATURE_NAMES)
    assert payload["model"] == {
        "spec_version": 1,
        "trained_at": META["trained_at"],
        "model_sha256": META["model_sha256"],
    }
    dumped = json.dumps(payload)
    for word in ("path", "file", "name", ".mp4", "embedding", "frames_data"):
        assert word not in dumped.replace("feature", "")


def test_download_payload_unknown_fps() -> None:
    assert (
        result.download_payload(analysis(100, 100, fps=0.0), 0.5, META, "x")["duration_s"] is None
    )


# --- review r1 findings 4, 5 and 6 -------------------------------------------------------------


@pytest.mark.parametrize(
    ("p", "lean"), [(0.34, "real"), (0.35, "uncertain"), (0.65, "uncertain"), (0.66, "deepfake")]
)
def test_lean_edges_on_shown_percent(p: float, lean: str) -> None:
    assert result.lean(p) == lean  # P2: bands apply to the shown whole percent 34/35/65/66


@pytest.mark.parametrize(("x", "shown"), [(0.765, 77), (0.125, 13), (0.775, 78), (0.7649, 76)])
def test_whole_percent_rounds_exact_halves_up(x: float, shown: int) -> None:
    assert result.whole_percent(x) == shown


def test_cv_accuracy_rounds_half_up() -> None:
    meta = {**META, "cv_summary": {"accuracy": {"mean": 0.765, "std": 0.0}}}
    assert "right about 77 % of the time" in result.caveats(analysis(3000, 3000), meta).training


def test_numbers_in_fixed_copy_match_their_constants() -> None:
    frames = [n for n, _, _ in PAPER_TABLE1]
    assert f"up to {app_support.MAX_UPLOAD_MB} MB" in app_text.UPLOADER_LABEL
    assert f"more than {analyze.MAX_FRAMES:,} frames" in app_text.ERROR_TOO_LONG
    assert f"at least {MIN_VALID_FRAMES} are needed" in app_text.ERROR_TOO_FEW
    assert f"at {min(frames)} frames" in app_text.CAVEAT_SHORT
    assert f"at {max(frames):,}." in app_text.CAVEAT_SHORT
    assert f"below {SIM_LOW}" in app_text.HISTOGRAM_BELOW_NOTE
