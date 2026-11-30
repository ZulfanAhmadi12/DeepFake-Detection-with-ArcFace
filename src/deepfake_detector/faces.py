"""InsightFace buffalo_l wrapper: provider selection, largest face, pose and embedding (ADR-001).

Detection runs on the whole frame; the 3D-landmark (pose) model and ArcFace run only on the
largest face, and ArcFace only when the frame passes the filters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import weights
from .filters import FaceObservation, drop_reason
from .video import Frame

DET_SIZE = (640, 640)
"""Detector input size (feature-spec §1); InsightFace resizes the frame internally."""
DET_THRESH = 0.5
"""Detector candidate threshold (InsightFace default). Faces below it count as ``no_face``."""
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


@dataclass(frozen=True)
class FrameResult:
    """Outcome for one frame: a reason code, or the kept face and its unit-length embedding."""

    reason: str | None
    face: FaceObservation | None
    embedding: NDArray[np.float32] | None


def largest_index(bboxes: NDArray[Any]) -> int | None:
    """Index of the box with the largest area in an ``(n, >=4)`` array of x1, y1, x2, y2."""
    if bboxes.shape[0] == 0:
        return None
    widths = bboxes[:, 2] - bboxes[:, 0]
    heights = bboxes[:, 3] - bboxes[:, 1]
    return int(np.argmax(widths * heights))


def unit(vector: NDArray[Any]) -> NDArray[np.float32]:
    """L2-normalise in float64, return float32."""
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError("zero-length embedding")
    return (v / norm).astype(np.float32)


def available_providers() -> list[str]:
    import onnxruntime

    return [str(p) for p in onnxruntime.get_available_providers()]


def preload_cuda_dlls() -> None:
    """Load the CUDA 13 / cuDNN 9 DLLs from the nvidia-* pip wheels before any session exists.

    No system CUDA install is needed (ADR-001 Amendment 1). Failures are left to onnxruntime,
    which then falls back to CPU.
    """
    import onnxruntime

    preload = getattr(onnxruntime, "preload_dlls", None)
    if callable(preload):
        preload()


def choose_providers(available: list[str], prefer_gpu: bool) -> list[str]:
    """CUDA first with CPU fallback when CUDA is offered and wanted, otherwise CPU only."""
    return [CUDA, CPU] if prefer_gpu and CUDA in available else [CPU]


def describe_providers(providers: dict[str, str]) -> str:
    """One provider name if all models agree, otherwise ``task=provider`` per model."""
    if len(set(providers.values())) == 1:
        return next(iter(providers.values()))
    return ", ".join(f"{task}={name}" for task, name in providers.items())


class FaceModel:
    """Loads the three buffalo_l models by explicit file path from a verified pack folder.

    ``models_dir`` is checked with :func:`weights.verify` here, so the hash check cannot be
    skipped. Loading files by path (not ``FaceAnalysis(name=<dir>)``) means no other ``.onnx`` in
    the folder can be picked up, and InsightFace never falls back to its model-zoo download.
    """

    def __init__(self, models_dir: Path, prefer_gpu: bool = True) -> None:
        from insightface.model_zoo import model_zoo

        pack = weights.verify(models_dir)
        requested = choose_providers(available_providers(), prefer_gpu)
        if CUDA in requested:
            preload_cuda_dlls()
        models: dict[str, Any] = {}
        for task, filename in weights.MODEL_FILES.items():
            model: Any = model_zoo.get_model(str(pack / filename), providers=requested)
            if model is None or model.taskname != task:
                raise weights.WeightsError(f"{filename} is not a {task} model")
            models[task] = model
        models["detection"].prepare(0, det_thresh=DET_THRESH, input_size=DET_SIZE)
        models["landmark_3d_68"].prepare(0)
        models["recognition"].prepare(0)
        self._det: Any = models["detection"]
        self._landmark: Any = models["landmark_3d_68"]
        self._rec: Any = models["recognition"]
        self.providers = {
            task: str(model.session.get_providers()[0]) for task, model in models.items()
        }
        """Provider each session actually uses, by task."""
        self.provider = describe_providers(self.providers)
        self.cuda_fallback = CUDA in requested and any(p != CUDA for p in self.providers.values())
        """True when CUDA was requested but at least one session could not load it."""

    def analyse(self, frame: Frame) -> FrameResult:
        from insightface.app.common import Face

        bboxes, kpss = self._det.detect(frame, max_num=0)
        idx = largest_index(np.asarray(bboxes))
        if idx is None:
            return FrameResult(drop_reason(None), None, None)
        face: Any = Face(
            bbox=bboxes[idx, 0:4],
            kps=None if kpss is None else kpss[idx],
            det_score=bboxes[idx, 4],
        )
        self._landmark.get(frame, face)
        pitch, yaw, roll = (float(x) for x in face.pose)
        observation = FaceObservation(float(face.det_score), pitch, yaw, roll)
        reason = drop_reason(observation)
        if reason is not None:
            return FrameResult(reason, observation, None)
        self._rec.get(frame, face)
        return FrameResult(None, observation, unit(face.embedding))
