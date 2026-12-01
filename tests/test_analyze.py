"""analyze_video on synthetic videos with stub face analysers (plan 004 T1); no real faces."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deepfake_detector import analyze, cache, extract, features
from deepfake_detector.faces import FrameResult
from deepfake_detector.figures import SIM_EDGES
from deepfake_detector.filters import FaceObservation
from deepfake_detector.video import Frame, VideoError

from .conftest import MakeVideo

FACE = FaceObservation(0.9, 1.0, 2.0, 3.0)


def level(frame: Frame) -> int:
    return round(float(frame.mean()) / 10)  # conftest videos: frame i has grey level i*10 % 256


def varied(frame: Frame) -> FrameResult:
    """Keep even grey levels with a level-seeded unit embedding; odd levels: pose or no_face."""
    lv = level(frame)
    if lv % 2:
        return FrameResult("pose" if lv % 4 == 1 else "no_face", None, None)
    e = np.random.default_rng(lv).normal(size=cache.EMBEDDING_DIM) + 3.0
    return FrameResult(None, FACE, (e / np.linalg.norm(e)).astype(np.float32))


def same_face(frame: Frame) -> FrameResult:
    e = np.zeros(cache.EMBEDDING_DIM, dtype=np.float32)
    e[0] = 1.0
    return FrameResult(None, FACE, e)


def no_face(frame: Frame) -> FrameResult:
    return FrameResult("no_face", None, None)


def test_ok_result_matches_feature_code(make_video: MakeVideo) -> None:
    path = make_video("a.avi", 130)
    result = analyze.analyze_video(path, varied)
    scan = analyze.scan_frames(path, varied)
    expected = features.video_features(np.array(scan.embeddings, dtype=np.float32))
    assert result.status == features.STATUS_OK and expected.status == features.STATUS_OK
    assert result.values is not None and expected.values is not None
    assert result.values.tolist() == expected.values.tolist()
    assert result.total_frames == 130 and result.kept == scan.kept >= 50
    assert result.kept + sum(result.drops.values()) == 130
    assert result.fps == 25.0 and result.duration_s == pytest.approx(130 / 25)
    n_pairs = result.kept * (result.kept - 1) // 2
    assert result.below_hist + int(result.hist_counts.sum()) == n_pairs
    assert len(result.hist_counts) == len(SIM_EDGES) - 1


def test_extract_and_analyze_share_the_frame_loop(make_video: MakeVideo) -> None:
    path = make_video("b.avi", 60)
    record = extract.extract_video(path, varied, "c" * 64)
    scan = analyze.scan_frames(path, varied)
    assert record.frame_idx.tolist() == scan.frame_idx
    assert record.drop_counts.tolist() == [scan.drops[r] for r in ("no_face", "low_score", "pose")]
    assert record.embeddings.tobytes() == np.array(scan.embeddings, np.float32).tobytes()


def test_too_few_frames(make_video: MakeVideo) -> None:
    result = analyze.analyze_video(make_video("c.avi", 80), no_face)
    assert result.status == features.STATUS_NOT_ENOUGH_FRAMES
    assert result.values is None and result.kept == 0 and result.drops["no_face"] == 80
    assert result.hist_counts.size == 0


def test_exactly_min_valid_frames_is_analysed(make_video: MakeVideo) -> None:
    result = analyze.analyze_video(make_video("d.avi", 100), varied)
    assert result.kept == 50  # 26 grey levels per cycle, half of them even
    assert result.status == features.STATUS_OK


def test_degenerate_distribution(make_video: MakeVideo) -> None:
    result = analyze.analyze_video(make_video("e.avi", 60), same_face)
    assert result.status == features.STATUS_DEGENERATE and result.values is None


def test_frame_limit_6000_passes_6001_refused(make_video: MakeVideo) -> None:
    ok = analyze.analyze_video(make_video("f.avi", analyze.MAX_FRAMES), no_face)
    assert ok.total_frames == 6000 and ok.status == features.STATUS_NOT_ENOUGH_FRAMES
    seen: list[int] = []

    def counting(frame: Frame) -> FrameResult:
        seen.append(1)
        return no_face(frame)

    with pytest.raises(analyze.TooLongError):
        analyze.analyze_video(make_video("g.avi", analyze.MAX_FRAMES + 1), counting)
    assert len(seen) == analyze.MAX_FRAMES  # frame 6,001 is never analysed


def test_progress_steps(make_video: MakeVideo) -> None:
    calls: list[tuple[str, int, int]] = []
    analyze.analyze_video(
        make_video("h.avi", 60), varied, on_progress=lambda s, n, m: calls.append((s, n, m))
    )
    steps = [c[0] for c in calls]
    assert steps == [analyze.STEP_READING, "faces", "faces", analyze.STEP_COMPARING]
    assert [c[1] for c in calls if c[0] == analyze.STEP_FACES] == [25, 50]
    assert all(m >= n for s, n, m in calls if s == analyze.STEP_FACES)


@pytest.mark.parametrize("content", [b"", b"this is not a video\n" * 20])
def test_unreadable_files(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "upload.mp4"
    path.write_bytes(content)
    with pytest.raises(VideoError):
        analyze.analyze_video(path, varied)
