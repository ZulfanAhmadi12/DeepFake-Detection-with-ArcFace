"""Extraction loop with a fake analyser: kept/dropped bookkeeping, resume, failures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deepfake_detector import SPEC_VERSION, cache, extract
from deepfake_detector.faces import FrameResult
from deepfake_detector.filters import FaceObservation
from deepfake_detector.video import Frame

from .conftest import MakeVideo

SHA = "c" * 64


def fake_analyse(frame: Frame) -> FrameResult:
    """Keep frames with an even grey level index, drop the rest as 'pose' or 'no_face'."""
    level = round(float(frame.mean()) / 10)
    if level % 2 == 0:
        e = np.zeros(512, dtype=np.float32)
        e[level % 512] = 1.0
        return FrameResult(None, FaceObservation(0.9, 1.0, 2.0, 3.0), e)
    return FrameResult("pose" if level % 4 == 1 else "no_face", None, None)


def no_face(frame: Frame) -> FrameResult:
    return FrameResult("no_face", None, None)


def test_extract_video_bookkeeping(make_video: MakeVideo) -> None:
    record = extract.extract_video(make_video("a.avi", 10), fake_analyse, SHA)
    assert record.total_frames == 10
    assert record.frame_idx.tolist() == [0, 2, 4, 6, 8]
    assert record.drop_counts.tolist() == [2, 0, 3]  # levels 3, 7 no_face; 1, 5, 9 pose
    assert record.spec_version == SPEC_VERSION and record.model_sha256 == SHA
    record.validate()


def test_video_without_faces_gives_empty_cache(make_video: MakeVideo, tmp_path: Path) -> None:
    record = extract.extract_video(make_video("blank.avi", 6), no_face, SHA)
    path = tmp_path / "blank.npz"
    cache.write(path, record)
    loaded = cache.read(path)
    assert loaded.kept == 0 and loaded.drop_counts.tolist() == [6, 0, 0]


def write_manifest(folder: Path, rows: list[tuple[str, str]]) -> Path:
    manifest = folder / "manifest.csv"
    lines = ["pair_id,original_path,fake_path"] + [f"{i},{o},{f}" for i, (o, f) in enumerate(rows)]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def test_read_manifest_paths(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, [("original/006.mp4", "Deepfakes/006_002.mp4")])
    jobs = extract.read_manifest(manifest, tmp_path / "emb")
    assert [j.video_id for j in jobs] == ["original/006", "Deepfakes/006_002"]
    assert jobs[0].source == tmp_path / "original" / "006.mp4"
    assert jobs[1].target == tmp_path / "emb" / "Deepfakes" / "006_002.npz"


def test_absolute_manifest_paths_stay_inside_cache_dir(tmp_path: Path) -> None:
    video = tmp_path / "elsewhere" / "original" / "006.mp4"
    manifest = write_manifest(tmp_path, [(video.as_posix(), video.as_posix())])
    (job,) = extract.read_manifest(manifest, tmp_path / "emb")
    assert job.source == video
    assert job.video_id == "original/006"
    assert job.target == tmp_path / "emb" / "original" / "006.npz"


@pytest.mark.parametrize("bad", ["../006.mp4", "006.mp4", "other/006.mp4"])
def test_manifest_rejects_unknown_subset(tmp_path: Path, bad: str) -> None:
    # "../006.mp4" would otherwise write outside --cache-dir (review 001-r1 finding 6).
    manifest = write_manifest(tmp_path, [("original/006.mp4", bad)])
    with pytest.raises(ValueError, match="folder must be one of"):
        extract.read_manifest(manifest, tmp_path / "emb")


def test_unlisted_exception_fails_one_video_and_batch_continues(
    make_video: MakeVideo, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # cv2.error / AssertionError from InsightFace are not in any narrow except list
    # (review 001-r1 finding 1).
    (tmp_path / "ds" / "original").mkdir(parents=True)
    (tmp_path / "ds" / "Deepfakes").mkdir()
    make_video("ds/original/001.avi", 4)
    make_video("ds/Deepfakes/001_002.avi", 4)
    manifest = write_manifest(tmp_path / "ds", [("original/001.avi", "Deepfakes/001_002.avi")])
    jobs = extract.read_manifest(manifest, tmp_path / "emb")
    calls = {"n": 0}

    def flaky(frame: Frame) -> FrameResult:
        calls["n"] += 1
        if calls["n"] == 1:
            raise AssertionError("secret detail /path/to/video")
        return fake_analyse(frame)

    summary = extract.run(jobs, flaky, SHA)
    assert (summary.cached, summary.failed) == (1, ["original/001"])
    out = capsys.readouterr().out
    assert "FAILED (AssertionError)" in out
    assert "secret detail" not in out


def test_unreadable_cache_is_recomputed(make_video: MakeVideo, tmp_path: Path) -> None:
    (tmp_path / "original").mkdir()
    make_video("original/v.avi", 4)
    manifest = write_manifest(tmp_path, [("original/v.avi", "original/v.avi")])
    (job,) = extract.read_manifest(manifest, tmp_path / "emb")
    job.target.parent.mkdir(parents=True)
    job.target.write_bytes(b"PK\x03\x04 truncated")
    summary = extract.run([job], fake_analyse, SHA)
    assert summary.cached == 1 and not summary.failed


def test_run_continues_past_failure_and_resumes(make_video: MakeVideo, tmp_path: Path) -> None:
    data = tmp_path / "ds"
    (data / "original").mkdir(parents=True)
    (data / "Deepfakes").mkdir()
    make_video("ds/original/001.avi", 8)
    (data / "Deepfakes" / "001_002.avi").write_bytes(b"corrupt")
    make_video("ds/original/003.avi", 4)
    make_video("ds/Deepfakes/003_004.avi", 4)
    manifest = write_manifest(
        data,
        [
            ("original/001.avi", "Deepfakes/001_002.avi"),
            ("original/003.avi", "Deepfakes/003_004.avi"),
        ],
    )
    jobs = extract.read_manifest(manifest, tmp_path / "emb")

    first = extract.run(jobs, fake_analyse, SHA)
    assert (first.cached, first.skipped, first.failed) == (3, 0, ["Deepfakes/001_002"])
    assert len(first.kept_ratios) == 3

    second = extract.run(jobs, fake_analyse, SHA)
    assert (second.cached, second.skipped, second.failed) == (0, 3, ["Deepfakes/001_002"])


def test_stale_cache_is_recomputed(make_video: MakeVideo, tmp_path: Path) -> None:
    (tmp_path / "original").mkdir()
    make_video("original/v.avi", 4)
    manifest = write_manifest(tmp_path, [("original/v.avi", "original/v.avi")])
    jobs = extract.read_manifest(manifest, tmp_path / "emb")
    assert len(jobs) == 1  # same cell twice is one job
    extract.run(jobs, fake_analyse, "old" + SHA[3:])
    summary = extract.run(jobs, fake_analyse, SHA)
    assert summary.cached == 1
    assert cache.read(jobs[0].target).model_sha256 == SHA
