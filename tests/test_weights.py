"""Weight verification with a small synthetic archive (no network)."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pytest

from deepfake_detector import weights


def test_pinned_hash_is_a_sha256() -> None:
    assert re.fullmatch(r"[0-9a-f]{64}", weights.BUFFALO_L_SHA256)


def make_pack(models: Path) -> str:
    models.mkdir()
    archive = weights.archive_path(models)
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("det_10g.onnx", b"detector-bytes")
        zf.writestr("w600k_r50.onnx", b"arcface-bytes")
    pack = weights.pack_dir(models)
    pack.mkdir()
    (pack / "det_10g.onnx").write_bytes(b"detector-bytes")
    (pack / "w600k_r50.onnx").write_bytes(b"arcface-bytes")
    return weights.sha256_file(archive)


def test_verify_accepts_matching_pack(tmp_path: Path) -> None:
    models = tmp_path / "models"
    sha = make_pack(models)
    assert weights.verify(models, expected_sha256=sha) == weights.pack_dir(models)


def test_verify_refuses_hash_mismatch(tmp_path: Path) -> None:
    models = tmp_path / "models"
    make_pack(models)
    with pytest.raises(weights.WeightsError, match="hash mismatch"):
        weights.verify(models, expected_sha256="0" * 64)


def test_verify_refuses_archive_altered_by_one_byte(tmp_path: Path) -> None:
    models = tmp_path / "models"
    sha = make_pack(models)
    archive = weights.archive_path(models)
    data = bytearray(archive.read_bytes())
    data[-1] ^= 0x01
    archive.write_bytes(bytes(data))
    with pytest.raises(weights.WeightsError, match="hash mismatch"):
        weights.verify(models, expected_sha256=sha)


def test_verify_refuses_tampered_extracted_file(tmp_path: Path) -> None:
    models = tmp_path / "models"
    sha = make_pack(models)
    (weights.pack_dir(models) / "w600k_r50.onnx").write_bytes(b"arcface-bytez")
    with pytest.raises(weights.WeightsError, match="differs"):
        weights.verify(models, expected_sha256=sha)


def test_verify_reports_missing_archive(tmp_path: Path) -> None:
    with pytest.raises(weights.WeightsError, match="fetch"):
        weights.verify(tmp_path)


def test_cli_returns_error_code_without_weights(tmp_path: Path) -> None:
    assert weights.main(["verify", "--models-dir", str(tmp_path)]) == 1
