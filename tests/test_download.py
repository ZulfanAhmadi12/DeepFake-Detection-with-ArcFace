"""Shared download helper (plan 006): temp-file cleanup, the size cap and redirect rules.
No outside network: fakes, or a server on 127.0.0.1."""

from __future__ import annotations

import io
import threading
import urllib.request
from collections.abc import Iterator
from http.client import HTTPMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from deepfake_detector import download


class Served(io.BytesIO):
    headers: ClassVar[dict[str, str]] = {}


def test_download_writes_file_and_no_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(download, "open_url", lambda *a, **k: Served(b"abc"))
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

    monkeypatch.setattr(download, "open_url", lambda *a, **k: Broken())
    dest = tmp_path / "buffalo_l.zip"
    with pytest.raises(OSError):
        download.download("https://example.invalid/x.zip", dest)
    assert list(tmp_path.iterdir()) == []


def test_download_stops_past_max_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download, "open_url", lambda *a, **k: Served(b"x" * 10))
    dest = tmp_path / "x.bin"
    with pytest.raises(download.DownloadTooLargeError):
        download.download("https://example.invalid/x.bin", dest, max_bytes=9)
    assert list(tmp_path.iterdir()) == []


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert download.sha256_file(path) == expected


# --- redirects (review 006-r1 #1) ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("github.com", True),
        ("GitHub.com.", True),
        ("release-assets.githubusercontent.com", True),
        ("objects.githubusercontent.com", True),
        ("githubusercontent.com", False),  # only subdomains of the dotted entry
        ("evilgithub.com", False),
        ("github.com.evil.example", False),
        ("evilgithubusercontent.com", False),
    ],
)
def test_host_allowed_for_github(host: str, allowed: bool) -> None:
    assert download.host_allowed(host, download.GITHUB_HOSTS) is allowed


def _redirect(handler: download.GuardedRedirectHandler, old: str, new: str) -> object:
    request = urllib.request.Request(old)
    return handler.redirect_request(request, io.BytesIO(), 302, "Found", HTTPMessage(), new)


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ("https://github.com/x", "http://objects.githubusercontent.com/x", "https to http"),
        ("https://github.com/x", "ftp://objects.githubusercontent.com/x", "ftp"),
        ("http://127.0.0.1/x", "file:///etc/passwd", "file"),
        ("https://github.com/x", "https://evil.example/x", "evil.example"),
    ],
)
def test_redirect_refused(old: str, new: str, match: str) -> None:
    handler = download.GuardedRedirectHandler(download.GITHUB_HOSTS)
    with pytest.raises(download.RedirectRefusedError, match=match):
        _redirect(handler, old, new)


def test_redirect_to_github_assets_is_followed() -> None:
    handler = download.GuardedRedirectHandler(download.GITHUB_HOSTS)
    new = "https://release-assets.githubusercontent.com/x"
    followed = _redirect(handler, "https://github.com/x", new)
    assert isinstance(followed, urllib.request.Request)
    assert followed.full_url == new


def test_redirect_to_any_https_host_without_allow_list() -> None:
    handler = download.GuardedRedirectHandler(None)
    followed = _redirect(handler, "https://mirror.example/x", "https://cdn.example/x")
    assert isinstance(followed, urllib.request.Request)


@pytest.fixture
def redirecting_server() -> Iterator[str]:
    """Local server: ``/file`` serves bytes; ``/hop`` redirects to ``/file`` on ``localhost``."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            port = self.server.server_address[1]
            if self.path == "/hop":
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{port}/file")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Length", "5")
                self.end_headers()
                self.wfile.write(b"hello")

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_download_refuses_redirect_to_other_host(redirecting_server: str, tmp_path: Path) -> None:
    dest = tmp_path / "x.bin"
    with pytest.raises(download.RedirectRefusedError, match="localhost"):
        download.download(f"{redirecting_server}/hop", dest, allowed_hosts=("127.0.0.1",))
    assert list(tmp_path.iterdir()) == []


def test_download_follows_redirect_without_allow_list(
    redirecting_server: str, tmp_path: Path
) -> None:
    dest = tmp_path / "x.bin"
    download.download(f"{redirecting_server}/hop", dest)
    assert dest.read_bytes() == b"hello"
