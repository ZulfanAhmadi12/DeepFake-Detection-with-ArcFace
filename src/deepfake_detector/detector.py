"""Download, verify and package the pretrained detector release (feature-spec §6.1, plan 006).

Usage::

    uv run python -m deepfake_detector.detector fetch     # download + check the 3 files
    uv run python -m deepfake_detector.detector verify    # re-check files already present
    uv run python -m deepfake_detector.detector package   # copy local files to dist/ for a release

``fetch`` is, with ``weights fetch``, the project's only network access; it sends no user data.
Every file is written through a temporary name and moved into place only after its size and
SHA-256 equal the values pinned here, which must equal feature-spec §6.1. ``package`` never
uploads anything: it prepares the files and prints the steps for the user to publish the release.
"""

from __future__ import annotations

import argparse
import http.client
import shutil
import sys
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .download import (
    GITHUB_HOSTS,
    DownloadTooLargeError,
    RedirectRefusedError,
    download,
    sha256_file,
)

REPOSITORY = "ZulfanAhmadi12/DeepFake-Detection-with-ArcFace"
RELEASE_TAG = "detector-v1"
RELEASE_PAGE = f"https://github.com/{REPOSITORY}/releases/tag/{RELEASE_TAG}"
BASE_URL = f"https://github.com/{REPOSITORY}/releases/download/{RELEASE_TAG}"
NEW_RELEASE_PAGE = f"https://github.com/{REPOSITORY}/releases/new"
PACKAGE_DIR = Path("dist") / RELEASE_TAG
TEMP_SUFFIX = ".download"
NETWORK_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException)
"""Errors that mean the network or server failed; other ``OSError`` s are local (disk, folder)."""


@dataclass(frozen=True)
class Asset:
    """One release file: where it goes (relative to the project root), its size and hash."""

    name: str
    folder: Path
    size: int
    sha256: str

    def path(self, root: Path) -> Path:
        return root / self.folder / self.name


ASSETS: tuple[Asset, ...] = (
    Asset(
        "detector_v1.json",
        Path("models/detector"),
        45_191,
        "7e6275e25a2257c65a1b060c8b10aa333114d0032e5f5a1dde122d7e3e6459dd",
    ),
    Asset(
        "detector_v1.meta.json",
        Path("models/detector"),
        1_420,
        "b96187bc188aef539243792254527daefd3cdcd295b8ed38b00fc2128d1f7eac",
    ),
    Asset(
        "features_v1.csv",
        Path("data/features"),
        86_091,
        "13d33a983ff0bdee57c70e38ab958247cc6a3a1a5c8a4e9cf12762dd3bc49281",
    ),
)
"""The ``detector-v1`` release files; must equal feature-spec §6.1."""

LICENCE = (
    "Derived from FaceForensics++ (non-commercial research only) and InsightFace buffalo_l "
    "embeddings (non-commercial research only). Do not use commercially."
)


class DetectorError(RuntimeError):
    """A release file is missing, differs from the pinned hash, or could not be downloaded."""


def _mismatch(path: Path, asset: Asset) -> str | None:
    """Why ``path`` is not ``asset`` (size first, so a wrong file is not hashed), or None."""
    size = path.stat().st_size
    if size != asset.size:
        return f"size {size} bytes, expected {asset.size}"
    actual = sha256_file(path)
    if actual != asset.sha256:
        return f"SHA-256 {actual}, expected {asset.sha256}"
    return None


def _check_base_url(base_url: str) -> str:
    if urlsplit(base_url).scheme not in ("http", "https"):
        raise DetectorError(f"--base-url must start with http:// or https://, got {base_url!r}")
    return base_url.rstrip("/")


def fetch_asset(asset: Asset, root: Path, base_url: str = BASE_URL, force: bool = False) -> str:
    """Download one file unless it is already correct; return what happened, for printing.

    A file that exists but differs is refused unless ``force`` is set, so a local model is
    never replaced silently. The download goes to ``<name>.download`` and is moved into place
    only after the size and SHA-256 check; on any failure that temporary file is removed.
    """
    target = asset.path(root)
    if target.is_file():
        problem = _mismatch(target, asset)
        if problem is None:
            return f"{asset.name}: already present, verified"
        if not force:
            raise DetectorError(
                f"{target} exists but differs from the release ({problem}). It was not "
                "replaced. Move it away, or rerun with --force to download the release file."
            )
    temp = target.with_name(target.name + TEMP_SUFFIX)
    base = _check_base_url(base_url)
    url = f"{base}/{asset.name}"
    # The default release URL may only redirect to GitHub's hosts; a --base-url is the user's
    # own choice of server (review 006-r1 #1). The pinned hash protects integrity either way.
    allowed_hosts = GITHUB_HOSTS if base == BASE_URL else None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            download(url, temp, max_bytes=asset.size, allowed_hosts=allowed_hosts)
        except DownloadTooLargeError as exc:
            raise DetectorError(
                f"{asset.name}: the server sent a different file ({exc}). Nothing was saved."
            ) from exc
        except RedirectRefusedError as exc:
            raise DetectorError(
                f"{asset.name}: the server redirected somewhere this command does not follow "
                f"({exc}). Nothing was saved."
            ) from exc
        except NETWORK_ERRORS as exc:  # incl. HTTPError (e.g. 404), timeouts, resets
            raise DetectorError(
                f"could not download {asset.name} ({exc}). Check your internet connection and "
                f"that the release exists: {RELEASE_PAGE} . Rerun the command to try again."
            ) from exc
        problem = _mismatch(temp, asset)
        if problem is not None:
            raise DetectorError(
                f"{asset.name}: downloaded file does not match feature-spec section 6.1 "
                f"({problem}). Nothing was saved."
            )
        temp.replace(target)
    except OSError as exc:  # local: permission denied, disk full, folder cannot be created
        raise DetectorError(
            f"could not write {target.parent} ({exc}). Check that the folder is writable and the "
            "disk has free space, then rerun the command."
        ) from exc
    finally:
        temp.unlink(missing_ok=True)
    return f"{asset.name}: downloaded, verified"


def fetch(root: Path = Path(), base_url: str = BASE_URL, force: bool = False) -> list[str]:
    """Fetch every release file into its folder under ``root``; return one line per file."""
    return [fetch_asset(asset, root, base_url, force) for asset in ASSETS]


def verify(root: Path = Path()) -> list[str]:
    """Check every release file under ``root``; raise listing all problems at once."""
    problems: list[str] = []
    for asset in ASSETS:
        path = asset.path(root)
        if not path.is_file():
            problems.append(f"{path} missing")
        elif (problem := _mismatch(path, asset)) is not None:
            problems.append(f"{path}: {problem}")
    if problems:
        raise DetectorError(
            "; ".join(problems) + ". Run: uv run python -m deepfake_detector.detector fetch"
        )
    return [f"{asset.name}: verified" for asset in ASSETS]


def package(root: Path = Path()) -> Path:
    """Copy the verified local files to ``dist/detector-v1/`` under ``root``; return that folder.

    Refuses (and copies nothing) unless every local file equals the pinned hash, so the release
    can only ever carry the model that feature-spec §6.1 describes.
    """
    verify(root)
    out = root / PACKAGE_DIR
    out.mkdir(parents=True, exist_ok=True)
    for asset in ASSETS:
        copy = out / asset.name
        shutil.copyfile(asset.path(root), copy)
        if (problem := _mismatch(copy, asset)) is not None:
            copy.unlink(missing_ok=True)
            raise DetectorError(f"copy of {asset.name} differs ({problem})")
    return out


def release_notes() -> str:
    """Release notes text for the GitHub release, with the files, hashes and licence (§6.1)."""
    rows = "\n".join(
        f"| `{a.name}` | `{a.folder.as_posix()}/` | {a.size:,} | `{a.sha256}` |" for a in ASSETS
    )
    return (
        "Pretrained detector for Deepfake Detection with ArcFace (Norman & Farid, WACV 2026 "
        "method): XGBoost on 9 ArcFace similarity statistics, trained on FaceForensics++ C23 "
        "(150 original + 150 Deepfakes videos), grouped 5-fold CV accuracy 77.7 %.\n\n"
        "Install with `uv run python -m deepfake_detector.detector fetch`; it checks every file "
        "against these SHA-256 values (docs/engineering/feature-spec.md, section 6.1).\n\n"
        "| File | Saved to | Size (bytes) | SHA-256 |\n|---|---|---|---|\n"
        f"{rows}\n\n"
        f"Licence: {LICENCE}\n"
    )


def release_steps(out: Path) -> str:
    """The steps the user follows in the GitHub web UI; this tool never publishes anything."""
    return (
        f"The three files are ready in {out} (sizes and SHA-256 checked).\n"
        "This command does not upload anything. To publish the release yourself:\n"
        f"  1. Open {NEW_RELEASE_PAGE} (signed in as the repository owner).\n"
        f"  2. 'Choose a tag': type {RELEASE_TAG} and pick 'Create new tag: {RELEASE_TAG} on "
        "publish'. Target: main.\n"
        f"  3. Release title: Detector v1 ({RELEASE_TAG}).\n"
        "  4. Paste the release notes below into the description.\n"
        f"  5. Drag the three files from {out} into 'Attach binaries'. Keep their names.\n"
        "  6. Click 'Publish release'.\n"
        "  7. Check it in a fresh folder: uv run python -m deepfake_detector.detector fetch\n"
        "\n----- release notes -----\n"
        f"{release_notes()}"
        "----- end of release notes -----"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m deepfake_detector.detector")
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_cmd = sub.add_parser("fetch", help="download and check the release files")
    fetch_cmd.add_argument("--force", action="store_true", help="replace files that differ")
    fetch_cmd.add_argument(
        "--base-url",
        default=BASE_URL,
        help="download from a mirror or test server instead (hashes are still checked)",
    )
    sub.add_parser("verify", help="check the files already present")
    sub.add_parser("package", help="copy the local files to dist/ for a GitHub release")
    for cmd in sub.choices.values():
        cmd.add_argument("--root", type=Path, default=Path(), help="project folder (default: .)")
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            lines = fetch(args.root, args.base_url, args.force)
        elif args.command == "verify":
            lines = verify(args.root)
        else:
            print(release_steps(package(args.root)))
            return 0
    except DetectorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    print("OK: the detector is ready. Start the app with: uv run streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
