"""App helpers: temporary upload, model loading, training reference, charts (plan 004 T3)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from deepfake_detector import app_support, training, weights
from deepfake_detector.faces import CPU, CUDA
from deepfake_detector.features import FEATURE_NAMES
from deepfake_detector.figures import SIM_EDGES

from .conftest import write_feature_table

# --- temporary upload ------------------------------------------------------------------------


def test_temporary_video_removed_after_success() -> None:
    with app_support.temporary_video(io.BytesIO(b"abc"), ".mp4") as path:
        assert path.read_bytes() == b"abc"
        assert path.name == "video.mp4"
        folder = path.parent
    assert not folder.exists()


def test_temporary_video_removed_after_exception() -> None:
    with (
        pytest.raises(RuntimeError, match="boom"),
        app_support.temporary_video(io.BytesIO(b"abc"), "") as path,
    ):
        folder = path.parent
        raise RuntimeError("boom")
    assert not folder.exists()


@pytest.mark.parametrize(
    ("name", "suffix"),
    [("Clip.MP4", ".mp4"), ("a.b.mkv", ".mkv"), ("x.mov", ".mov"), ("notes.txt", ""), ("x", "")],
)
def test_upload_suffix(name: str, suffix: str) -> None:
    assert app_support.upload_suffix(name) == suffix


# --- models ----------------------------------------------------------------------------------


@pytest.fixture
def trained(tmp_path: Path) -> tuple[Path, Path]:
    """(models dir, feature table) of a tiny model trained on a synthetic table whose rows
    carry the running code's face-model hash, so ``load_model`` accepts it."""
    table = write_feature_table(tmp_path / "t.csv", 20, sha=weights.BUFFALO_L_SHA256)
    data = training.load_table(table)
    cv = training.cross_validate(data)
    n = training.final_n_estimators(cv)
    model = training.train_final(data, n)
    models_dir = tmp_path / "models"
    training.save_model(model, training.build_meta(data, model, n, cv), models_dir)
    return models_dir, table


def test_load_detector_ok_and_predict(trained: tuple[Path, Path]) -> None:
    detector = app_support.load_detector(trained[0])
    assert detector.status == app_support.MODEL_OK
    assert detector.booster is not None and detector.meta is not None
    p = app_support.predict(detector.booster, np.zeros(9))
    assert 0.0 <= p <= 1.0


def test_load_detector_missing(tmp_path: Path) -> None:
    assert app_support.load_detector(tmp_path).status == app_support.MODEL_MISSING


def test_load_detector_refused(trained: tuple[Path, Path]) -> None:
    meta_path = trained[0] / training.META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["spec_version"] = 99
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert app_support.load_detector(trained[0]).status == app_support.MODEL_REFUSED


def test_load_detector_refuses_broken_booster(trained: tuple[Path, Path]) -> None:
    (trained[0] / training.MODEL_FILE).write_text("{not json", encoding="utf-8")
    assert app_support.load_detector(trained[0]).status == app_support.MODEL_REFUSED


def test_uses_gpu() -> None:
    assert app_support.uses_gpu({"detection": CUDA, "recognition": CUDA})
    assert not app_support.uses_gpu({"detection": CUDA, "recognition": CPU})
    assert not app_support.uses_gpu({})


# --- training reference ----------------------------------------------------------------------


def test_reference_needs_the_table_the_model_was_trained_on(trained: tuple[Path, Path]) -> None:
    models_dir, table = trained
    meta = app_support.load_detector(models_dir).meta
    assert meta is not None
    reference = app_support.load_reference(table, meta)
    assert reference is not None
    assert list(reference.columns) == ["subset", "feature", "value"]  # no video IDs
    assert set(reference["subset"]) == {"real", "deepfake"}
    assert len(reference) == 40 * len(FEATURE_NAMES)
    assert app_support.load_reference(table, {**meta, "feature_table_sha256": "0" * 64}) is None
    assert app_support.load_reference(table.with_name("missing.csv"), meta) is None


def test_feature_table_medians(trained: tuple[Path, Path]) -> None:
    models_dir, table = trained
    meta = app_support.load_detector(models_dir).meta
    assert meta is not None
    reference = app_support.load_reference(table, meta)
    values = np.arange(9, dtype=np.float64)
    view = app_support.feature_table(values, reference)
    assert view["feature"].tolist() == list(FEATURE_NAMES)
    assert view["this video"].tolist() == values.tolist()
    assert reference is not None
    real_mean = reference[(reference.subset == "real") & (reference.feature == "mean")]
    assert view["training median (real)"][0] == pytest.approx(real_mean["value"].median())
    assert list(app_support.feature_table(values, None).columns) == ["feature", "this video"]


# --- charts ----------------------------------------------------------------------------------


def test_histogram_shares_count_pairs_below_the_axis() -> None:
    counts = np.zeros(len(SIM_EDGES) - 1, dtype=np.int64)
    counts[-1] = 30
    frame = app_support.histogram_frame(10, counts)
    assert frame["share"].iloc[-1] == pytest.approx(75.0)
    assert frame["lo"].iloc[0] == pytest.approx(0.4) and frame["hi"].iloc[-1] == pytest.approx(1.0)
    spec = app_support.histogram_chart(10, counts).to_dict()
    assert spec["mark"]["color"] == "#6250d6"


def test_feature_chart_builds(trained: tuple[Path, Path]) -> None:
    models_dir, table = trained
    meta = app_support.load_detector(models_dir).meta
    assert meta is not None
    reference = app_support.load_reference(table, meta)
    assert reference is not None
    values = np.linspace(0.1, 0.9, 9)
    frame = app_support.feature_chart_frame(values, reference)
    video = frame[frame["kind"] == "this video"]
    assert video["value"].tolist() == values.tolist()
    spec = app_support.feature_chart(values, reference).to_dict()
    assert spec["columns"] == 3
    assert spec["resolve"]["scale"]["y"] == "independent"
    assert "video_id" not in json.dumps(spec)
