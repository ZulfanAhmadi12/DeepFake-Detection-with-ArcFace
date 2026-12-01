"""Frame decoding (feature-spec §1): every frame in order, BGR uint8, original resolution."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np
from numpy.typing import NDArray

Frame = NDArray[np.uint8]


class VideoError(RuntimeError):
    """The video cannot be opened or yields no frames."""


class Video:
    """Context manager over ``cv2.VideoCapture``; iterate to get ``(index, frame)`` pairs.

    After iteration, ``frames_decoded`` is the number of frames actually decoded (``total_frames``
    in the cache), which can differ from the frame count stored in the container.
    """

    def __init__(self, path: Path) -> None:
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            self._capture.release()
            raise VideoError("cannot open video")
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        self.frame_count = max(int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
        """Frame count stored in the container: for progress only, it can be wrong."""
        self.frames_decoded = 0

    def __enter__(self) -> Video:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._capture.release()

    def __iter__(self) -> Iterator[tuple[int, Frame]]:
        index = 0
        while True:
            ok, frame = self._capture.read()
            if not ok or frame is None:
                break
            yield index, np.asarray(frame, dtype=np.uint8)
            index += 1
            self.frames_decoded = index
        if index == 0:
            raise VideoError("video yielded no frames")
