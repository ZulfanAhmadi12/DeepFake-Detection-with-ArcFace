"""Download and verify the InsightFace buffalo_l model pack (feature-spec §6, ADR-001).

Usage: ``uv run python -m deepfake_detector.weights fetch [--models-dir models]``.
The only network call in the project is the download in :func:`fetch`.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path

BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
BUFFALO_L_SIZE = 288_621_354
BUFFALO_L_SHA256 = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
"""SHA-256 of buffalo_l.zip; must equal feature-spec §6."""

DEFAULT_MODELS_DIR = Path("models")
ARCHIVE_NAME = "buffalo_l.zip"
PACK_NAME = "buffalo_l"
MODEL_FILES = {
    "detection": "det_10g.onnx",
    "landmark_3d_68": "1k3d68.onnx",
    "recognition": "w600k_r50.onnx",
}
"""The three buffalo_l models this project loads, by InsightFace task name (ADR-001)."""
FORBIDDEN_IN_PACK = ("manifest.json",)
"""Files that would make InsightFace route loading through a package manifest."""
_CHUNK = 1 << 20


class WeightsError(RuntimeError):
    """The model pack is missing, incomplete or does not match the pinned hash."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def archive_path(models_dir: Path) -> Path:
    return models_dir / ARCHIVE_NAME


def pack_dir(models_dir: Path) -> Path:
    return models_dir / PACK_NAME


def _crc32_file(path: Path) -> int:
    crc = 0
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            crc = zlib.crc32(chunk, crc)
    return crc


def _onnx_members(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    return [info for info in zf.infolist() if info.filename.endswith(".onnx")]


def verify(models_dir: Path = DEFAULT_MODELS_DIR, expected_sha256: str | None = None) -> Path:
    """Check the archive hash and the extracted files; return the pack directory.

    Raises :class:`WeightsError` if the archive is missing, its SHA-256 differs from the pinned
    value, an extracted ``.onnx`` file differs from the archive (size or CRC-32), the pack folder
    holds an ``.onnx`` file that is not in the archive, or it holds a package manifest.
    """
    expected = expected_sha256 if expected_sha256 is not None else BUFFALO_L_SHA256
    archive = archive_path(models_dir)
    target = pack_dir(models_dir)
    if not archive.is_file():
        raise WeightsError(
            f"{archive} not found. Run: uv run python -m deepfake_detector.weights fetch"
        )
    actual = sha256_file(archive)
    if actual != expected:
        raise WeightsError(
            f"hash mismatch for {archive}: expected {expected}, got {actual}. "
            "Delete the file and fetch again."
        )
    with zipfile.ZipFile(archive) as zf:
        members = _onnx_members(zf)
        if not members:
            raise WeightsError(f"{archive} contains no .onnx files")
        for info in members:
            extracted = target / Path(info.filename).name
            if not extracted.is_file():
                raise WeightsError(f"{extracted} missing. Run fetch again to re-extract.")
            if extracted.stat().st_size != info.file_size or _crc32_file(extracted) != info.CRC:
                raise WeightsError(f"{extracted} differs from the archive. Run fetch again.")
        expected_names = {Path(info.filename).name for info in members}
    extra = sorted(p.name for p in target.glob("*.onnx") if p.name not in expected_names)
    if extra:
        raise WeightsError(f"{target} holds .onnx files not in the archive: {', '.join(extra)}")
    for name in FORBIDDEN_IN_PACK:
        if (target / name).exists():
            raise WeightsError(f"{target / name} must not exist (InsightFace package manifest)")
    missing = sorted(set(MODEL_FILES.values()) - expected_names)
    if missing:
        raise WeightsError(f"{archive} lacks required models: {', '.join(missing)}")
    return target


def _download(url: str, dest: Path) -> None:
    partial = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            next_report = 0.1
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                done += len(chunk)
                if total and done / total >= next_report:
                    print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
                    next_report += 0.1
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)


def _extract(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for info in _onnx_members(zf):
            # Flatten: write by base name only, never trust paths inside the archive.
            with zf.open(info) as src, (target / Path(info.filename).name).open("wb") as dst:
                while chunk := src.read(_CHUNK):
                    dst.write(chunk)


def fetch(models_dir: Path = DEFAULT_MODELS_DIR) -> Path:
    """Download (if needed), verify and extract buffalo_l; return the pack directory."""
    models_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_path(models_dir)
    if not archive.is_file():
        print(f"Downloading {BUFFALO_L_URL}")
        _download(BUFFALO_L_URL, archive)
    actual = sha256_file(archive)
    print(f"SHA-256 {ARCHIVE_NAME}: {actual} ({archive.stat().st_size} bytes)")
    if actual != BUFFALO_L_SHA256:
        raise WeightsError(
            f"hash mismatch: expected {BUFFALO_L_SHA256}, got {actual}. "
            f"Not extracting. Delete {archive} and fetch again."
        )
    _extract(archive, pack_dir(models_dir))
    return verify(models_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m deepfake_detector.weights")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    args = parser.parse_args(argv)
    try:
        target = fetch(args.models_dir) if args.command == "fetch" else verify(args.models_dir)
    except WeightsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"OK: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
