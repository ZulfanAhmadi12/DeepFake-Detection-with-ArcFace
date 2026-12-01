"""Shared download and hash helpers for ``weights fetch`` and ``detector fetch`` (plan 006).

These two commands are the project's only network access. Nothing here sends user data: a
download is a plain GET of a pinned public URL.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

CHUNK = 1 << 20


class DownloadTooLargeError(OSError):
    """The server sent more bytes than the caller allowed (wrong file served)."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, max_bytes: int | None = None) -> None:
    """Stream ``url`` to ``dest`` through ``dest.part``; on any error no file is left behind.

    ``max_bytes`` stops a download that grows past it (raises :class:`DownloadTooLargeError`).
    """
    partial = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            next_report = 0.1
            while chunk := response.read(CHUNK):
                done += len(chunk)
                if max_bytes is not None and done > max_bytes:
                    raise DownloadTooLargeError(f"more than {max_bytes} bytes received")
                out.write(chunk)
                if total > 10 * CHUNK and done / total >= next_report:
                    print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
                    next_report += 0.1
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
