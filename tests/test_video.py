"""Frame decoding (feature-spec §1) on generated videos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deepfake_detector.video import Video, VideoError

from .conftest import MakeVideo


def test_decodes_every_frame_in_order(make_video: MakeVideo) -> None:
    path = make_video("clip.avi", 12)
    with Video(path) as video:
        frames = list(video)
        assert video.frames_decoded == 12
        assert video.fps == pytest.approx(25.0)
    assert [i for i, _ in frames] == list(range(12))
    first = frames[0][1]
    assert first.dtype == np.uint8 and first.shape == (48, 64, 3)
    # Grey level increases by 10 per frame (MJPG is lossy, so compare means loosely).
    means = [float(f.mean()) for _, f in frames]
    assert means == sorted(means)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(VideoError):
        Video(tmp_path / "nope.mp4")


def test_corrupt_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200)
    with pytest.raises(VideoError), Video(path) as video:
        list(video)
