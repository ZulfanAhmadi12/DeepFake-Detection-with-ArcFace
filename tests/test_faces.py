"""Pure helpers of faces.py, plus one slow test against the real model pack."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deepfake_detector import faces


def test_largest_index_picks_largest_area() -> None:
    boxes = np.array(
        [
            [0, 0, 10, 10, 0.99],  # 100
            [0, 0, 30, 5, 0.70],  # 150, widest-but-flat face wins on area
            [5, 5, 15, 15, 0.95],  # 100
        ],
        dtype=np.float32,
    )
    assert faces.largest_index(boxes) == 1


def test_largest_index_empty() -> None:
    assert faces.largest_index(np.zeros((0, 5), dtype=np.float32)) is None


def test_unit_returns_float32_unit_vector() -> None:
    v = faces.unit(np.arange(1, 513, dtype=np.float32))
    assert v.dtype == np.float32 and v.shape == (512,)
    assert abs(float(np.linalg.norm(v.astype(np.float64))) - 1.0) < 1e-4


def test_unit_rejects_zero_vector() -> None:
    with pytest.raises(ValueError):
        faces.unit(np.zeros(512))


@pytest.mark.parametrize(
    ("available", "prefer_gpu", "expected"),
    [
        (["CUDAExecutionProvider", "CPUExecutionProvider"], True, [faces.CUDA, faces.CPU]),
        (["CUDAExecutionProvider", "CPUExecutionProvider"], False, [faces.CPU]),
        (["CPUExecutionProvider"], True, [faces.CPU]),
        # macOS CPU onnxruntime (plan 006): CoreML is offered but never chosen, and since CUDA
        # is not requested, preload_cuda_dlls() is skipped.
        (["CoreMLExecutionProvider", "CPUExecutionProvider"], True, [faces.CPU]),
    ],
)
def test_choose_providers(available: list[str], prefer_gpu: bool, expected: list[str]) -> None:
    assert faces.choose_providers(available, prefer_gpu) == expected


def test_describe_providers() -> None:
    same = {"detection": faces.CUDA, "landmark_3d_68": faces.CUDA, "recognition": faces.CUDA}
    assert faces.describe_providers(same) == faces.CUDA
    mixed = {**same, "recognition": faces.CPU}
    assert faces.describe_providers(mixed) == (
        "detection=CUDAExecutionProvider, landmark_3d_68=CUDAExecutionProvider, "
        "recognition=CPUExecutionProvider"
    )


def test_face_model_refuses_unverified_folder(tmp_path: Path) -> None:
    # Without a verified pack, InsightFace must never be reached (it could download a model
    # zoo pack without a hash check; review 001-r1 finding 5).
    from deepfake_detector import weights

    with pytest.raises(weights.WeightsError):
        faces.FaceModel(tmp_path / "no-models")


@pytest.mark.slow
def test_model_loads_and_finds_no_face_in_blank_frame() -> None:
    from deepfake_detector import weights

    model = faces.FaceModel(Path("models"))
    assert set(model.providers) == set(weights.MODEL_FILES)
    result = model.analyse(np.zeros((480, 640, 3), dtype=np.uint8))
    assert result.reason == "no_face" and result.embedding is None
