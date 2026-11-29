"""Shared fixtures: tiny synthetic videos (no people) generated in a temp dir."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

MakeVideo = Callable[[str, int], Path]


@pytest.fixture
def make_video(tmp_path: Path) -> MakeVideo:
    """Write a 64x48 MJPG .avi whose frame i is filled with grey level i (no faces)."""

    def _make(name: str, frames: int) -> Path:
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 25.0, (64, 48))
        assert writer.isOpened()
        for i in range(frames):
            writer.write(np.full((48, 64, 3), i * 10 % 256, dtype=np.uint8))
        writer.release()
        return path

    return _make
