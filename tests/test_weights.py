"""Weight verification with a small synthetic archive (no network)."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import ClassVar

import pytest

from deepfake_detector import weights


def test_pinned_hash_is_a_sha256() -> None:
    assert re.fullmatch(r"[0-9a-f]{64}", weights.BUFFALO_L_SHA256)


PACK_FILES = {
    "det_10g.onnx": b"detector-bytes",
    "1k3d68.onnx": b"landmark-bytes",
    "w600k_r50.onnx": b"arcface-bytes",
}


def make_pack(models: Path, files: dict[str, bytes] = PACK_FILES) -> str:
    models.mkdir()
    archive = weights.archive_path(models)
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    pack = weights.pack_dir(models)
    pack.mkdir()
    for name, data in files.items():
        (pack / name).write_bytes(data)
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


def test_verify_rejects_extra_onnx_in_pack(tmp_path: Path) -> None:
    # An extra model that sorts before det_10g.onnx could be picked up by InsightFace
    # folder loading (review 001-r1 finding 2).
    models = tmp_path / "models"
    sha = make_pack(models)
    (weights.pack_dir(models) / "a_other_detector.onnx").write_bytes(b"other")
    with pytest.raises(weights.WeightsError, match="not in the archive"):
        weights.verify(models, expected_sha256=sha)


def test_verify_rejects_package_manifest(tmp_path: Path) -> None:
    models = tmp_path / "models"
    sha = make_pack(models)
    (weights.pack_dir(models) / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(weights.WeightsError, match="manifest"):
        weights.verify(models, expected_sha256=sha)


def test_verify_requires_the_three_models(tmp_path: Path) -> None:
    models = tmp_path / "models"
    files = {k: v for k, v in PACK_FILES.items() if k != "1k3d68.onnx"}
    sha = make_pack(models, files)
    with pytest.raises(weights.WeightsError, match=r"1k3d68\.onnx"):
        weights.verify(models, expected_sha256=sha)


def test_failed_download_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(io.BytesIO):
        headers: ClassVar[dict[str, str]] = {"Content-Length": "100"}

        def read(self, size: int | None = -1) -> bytes:
            raise OSError("connection reset")

    monkeypatch.setattr(weights.urllib.request, "urlopen", lambda *a, **k: Broken())
    dest = tmp_path / "buffalo_l.zip"
    with pytest.raises(OSError):
        weights._download("https://example.invalid/x.zip", dest)
    assert list(tmp_path.iterdir()) == []


def test_verify_reports_missing_archive(tmp_path: Path) -> None:
    with pytest.raises(weights.WeightsError, match="fetch"):
        weights.verify(tmp_path)


def test_cli_returns_error_code_without_weights(tmp_path: Path) -> None:
    assert weights.main(["verify", "--models-dir", str(tmp_path)]) == 1
