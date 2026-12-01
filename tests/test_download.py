"""Shared download helper (plan 006): temp-file cleanup and the size cap. No network."""

from __future__ import annotations

import io
from pathlib import Path
from typing import ClassVar

import pytest

from deepfake_detector import download


class Served(io.BytesIO):
    headers: ClassVar[dict[str, str]] = {}


def test_download_writes_file_and_no_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: Served(b"abc"))
    dest = tmp_path / "x.bin"
    download.download("https://example.invalid/x.bin", dest)
    assert dest.read_bytes() == b"abc"
    assert list(tmp_path.iterdir()) == [dest]


def test_failed_download_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(io.BytesIO):
        headers: ClassVar[dict[str, str]] = {"Content-Length": "100"}

        def read(self, size: int | None = -1) -> bytes:
            raise OSError("connection reset")

    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: Broken())
    dest = tmp_path / "buffalo_l.zip"
    with pytest.raises(OSError):
        download.download("https://example.invalid/x.zip", dest)
    assert list(tmp_path.iterdir()) == []


def test_download_stops_past_max_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: Served(b"x" * 10))
    dest = tmp_path / "x.bin"
    with pytest.raises(download.DownloadTooLargeError):
        download.download("https://example.invalid/x.bin", dest, max_bytes=9)
    assert list(tmp_path.iterdir()) == []


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert download.sha256_file(path) == expected
