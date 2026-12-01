"""Shared download and hash helpers for ``weights fetch`` and ``detector fetch`` (plan 006).

These two commands are the project's only network access. Nothing here sends user data: a
download is a plain GET of a pinned public URL. Integrity rests on the caller's pinned size and
SHA-256, not on the host; redirects are still guarded as defence in depth (review 006-r1 #1):
every redirect must stay on http(s), an https download never continues over plain http, and
with ``allowed_hosts`` the redirect target must be one of those hosts.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Mapping
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

CHUNK = 1 << 20

GITHUB_HOSTS = ("github.com", ".githubusercontent.com")
"""GitHub release downloads: ``github.com`` redirects to ``*.githubusercontent.com``."""


class DownloadTooLargeError(OSError):
    """The server sent more bytes than the caller allowed (wrong file served)."""


class RedirectRefusedError(OSError):
    """The server redirected to a target this download does not follow."""


def host_allowed(host: str, allowed_hosts: tuple[str, ...]) -> bool:
    """``host`` equals an entry, or ends with an entry that starts with a dot (a subdomain)."""
    host = host.lower().rstrip(".")
    return any(
        host.endswith(entry) if entry.startswith(".") else host == entry for entry in allowed_hosts
    )


class GuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to http(s), never from https down to http, and only to
    ``allowed_hosts`` when given."""

    def __init__(self, allowed_hosts: tuple[str, ...] | None = None) -> None:
        super().__init__()
        self.allowed_hosts = allowed_hosts

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        old = urlsplit(req.full_url)
        new = urlsplit(newurl)
        if new.scheme not in ("http", "https"):
            raise RedirectRefusedError(f"redirect to a {new.scheme or 'relative'} URL refused")
        if old.scheme == "https" and new.scheme != "https":
            raise RedirectRefusedError(f"redirect from https to {new.scheme} refused")
        if self.allowed_hosts is not None and not host_allowed(
            new.hostname or "", self.allowed_hosts
        ):
            raise RedirectRefusedError(f"redirect to host {new.hostname!r} refused")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_url(url: str, allowed_hosts: tuple[str, ...] | None = None, timeout: float = 60) -> Any:
    """Open ``url`` with the guarded redirect handler; return the response."""
    opener = urllib.request.build_opener(GuardedRedirectHandler(allowed_hosts))
    return opener.open(url, timeout=timeout)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(
    url: str,
    dest: Path,
    max_bytes: int | None = None,
    allowed_hosts: tuple[str, ...] | None = None,
) -> None:
    """Stream ``url`` to ``dest`` through ``dest.part``; on any error no file is left behind.

    ``max_bytes`` stops a download that grows past it (raises :class:`DownloadTooLargeError`);
    ``allowed_hosts`` limits where redirects may lead (raises :class:`RedirectRefusedError`).
    """
    partial = dest.with_suffix(dest.suffix + ".part")
    try:
        with open_url(url, allowed_hosts) as response, partial.open("wb") as out:
            headers: Mapping[str, str] = response.headers
            total = int(headers.get("Content-Length") or 0)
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
