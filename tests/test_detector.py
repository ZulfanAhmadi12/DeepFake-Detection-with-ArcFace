"""Detector release download, verify and package (plan 006, feature-spec §6.1). No network:
``urlopen`` is replaced by a fake server, and synthetic files stand in for the release."""

from __future__ import annotations

import hashlib
import http.client
import io
import re
import urllib.error
from pathlib import Path
from typing import ClassVar

import pytest

from deepfake_detector import detector, download, featurize, training

SPEC = Path(__file__).resolve().parents[1] / "docs" / "engineering" / "feature-spec.md"

FILES = {
    "detector_v1.json": (Path("models/detector"), b'{"learner": "synthetic"}'),
    "detector_v1.meta.json": (Path("models/detector"), b'{"spec_version": 1}'),
    "features_v1.csv": (Path("data/features"), b"video_id,label\n001,0\n"),
}
BASE = "https://example.invalid/release"


def _asset(name: str, folder: Path, data: bytes) -> detector.Asset:
    return detector.Asset(name, folder, len(data), hashlib.sha256(data).hexdigest())


@pytest.fixture
def assets(monkeypatch: pytest.MonkeyPatch) -> tuple[detector.Asset, ...]:
    synthetic = tuple(_asset(name, folder, data) for name, (folder, data) in FILES.items())
    monkeypatch.setattr(detector, "ASSETS", synthetic)
    return synthetic


class _Response(io.BytesIO):
    headers: ClassVar[dict[str, str]] = {}


def serve(monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes] | None = None) -> list[str]:
    """Fake release server: ``files`` maps file name to bytes; others give HTTP 404."""
    served = {name: data for name, (_, data) in FILES.items()} if files is None else files
    requested: list[str] = []

    def urlopen(url: str, allowed_hosts: object = None, timeout: float = 0) -> _Response:
        requested.append(url)
        name = url.rsplit("/", 1)[-1]
        if name not in served:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return _Response(served[name])

    monkeypatch.setattr(download, "open_url", urlopen)
    return requested


def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(url: str, allowed_hosts: object = None, timeout: float = 0) -> _Response:
        raise urllib.error.URLError("network is unreachable")

    monkeypatch.setattr(download, "open_url", urlopen)


def all_files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


# --- the pinned values -------------------------------------------------------------------------


def test_pinned_assets_equal_feature_spec_6_1() -> None:
    text = SPEC.read_text(encoding="utf-8")
    section = text[text.index("### 6.1") : text.index("## 7.")]
    rows = re.findall(r"\| `([^`]+)` \| `([^`]+)/` \| ([\d,]+) \| `([0-9a-f]{64})`", section)
    spec = [(name, folder, int(size.replace(",", "")), sha) for name, folder, size, sha in rows]
    pinned = [(a.name, a.folder.as_posix(), a.size, a.sha256) for a in detector.ASSETS]
    assert pinned == spec
    assert f"releases/download/{detector.RELEASE_TAG}/" in section
    assert detector.REPOSITORY in section


def test_assets_land_where_the_app_reads_them() -> None:
    by_name = {a.name: a.path(Path()) for a in detector.ASSETS}
    assert by_name[training.MODEL_FILE] == training.DEFAULT_MODELS_DIR / training.MODEL_FILE
    assert by_name[training.META_FILE] == training.DEFAULT_MODELS_DIR / training.META_FILE
    assert by_name[featurize.DEFAULT_OUT.name] == featurize.DEFAULT_OUT


# --- fetch ---------------------------------------------------------------------------------------


def test_fetch_downloads_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    requested = serve(monkeypatch)
    lines = detector.fetch(tmp_path, BASE)
    assert all("downloaded, verified" in line for line in lines)
    assert requested == [f"{BASE}/{a.name}" for a in assets]
    for name, (folder, data) in FILES.items():
        assert (tmp_path / folder / name).read_bytes() == data
    assert all_files(tmp_path) == sorted(f"{f.as_posix()}/{n}" for n, (f, _) in FILES.items())
    assert detector.verify(tmp_path)


def test_fetch_skips_files_already_correct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    serve(monkeypatch)
    detector.fetch(tmp_path, BASE)
    requested = serve(monkeypatch)
    lines = detector.fetch(tmp_path, BASE)
    assert requested == []
    assert all("already present, verified" in line for line in lines)


def test_fetch_refuses_wrong_file_and_removes_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    files = {name: data for name, (_, data) in FILES.items()}
    data = bytearray(files["detector_v1.json"])
    data[0] ^= 0x01  # same size, different content: only the hash can catch it
    files["detector_v1.json"] = bytes(data)
    serve(monkeypatch, files)
    with pytest.raises(detector.DetectorError, match="does not match"):
        detector.fetch(tmp_path, BASE)
    assert all_files(tmp_path) == []


def test_fetch_refuses_oversized_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    serve(monkeypatch, {"detector_v1.json": b"x" * 10_000})
    with pytest.raises(detector.DetectorError, match="different file"):
        detector.fetch(tmp_path, BASE)
    assert all_files(tmp_path) == []


def test_fetch_offline_names_release_page_and_rerun_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    offline(monkeypatch)
    with pytest.raises(detector.DetectorError) as info:
        detector.fetch(tmp_path, BASE)
    assert detector.RELEASE_PAGE in str(info.value)
    assert all_files(tmp_path) == []
    serve(monkeypatch)
    assert len(detector.fetch(tmp_path, BASE)) == len(assets)


def test_fetch_release_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    serve(monkeypatch, {})
    with pytest.raises(detector.DetectorError, match="404") as info:
        detector.fetch(tmp_path, BASE)
    assert detector.RELEASE_PAGE in str(info.value)


def test_fetch_failure_midway_keeps_verified_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    first = assets[0]
    serve(monkeypatch, {first.name: FILES[first.name][1]})
    with pytest.raises(detector.DetectorError):
        detector.fetch(tmp_path, BASE)
    assert all_files(tmp_path) == [f"{first.folder.as_posix()}/{first.name}"]


def test_fetch_refuses_to_overwrite_a_different_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    local = assets[0].path(tmp_path)
    local.parent.mkdir(parents=True)
    local.write_bytes(b"my own retrained model")
    requested = serve(monkeypatch)
    with pytest.raises(detector.DetectorError, match="--force"):
        detector.fetch(tmp_path, BASE)
    assert local.read_bytes() == b"my own retrained model"
    assert requested == []


def test_fetch_force_replaces_a_different_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    local = assets[0].path(tmp_path)
    local.parent.mkdir(parents=True)
    local.write_bytes(b"my own retrained model")
    serve(monkeypatch)
    detector.fetch(tmp_path, BASE, force=True)
    assert local.read_bytes() == FILES[assets[0].name][1]


def test_fetch_force_keeps_local_file_when_download_is_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    local = assets[0].path(tmp_path)
    local.parent.mkdir(parents=True)
    local.write_bytes(b"my own retrained model")
    serve(monkeypatch, {assets[0].name: b"{}"})
    with pytest.raises(detector.DetectorError):
        detector.fetch(tmp_path, BASE, force=True)
    assert local.read_bytes() == b"my own retrained model"
    assert all_files(tmp_path) == [f"{assets[0].folder.as_posix()}/{assets[0].name}"]


def test_fetch_works_in_a_path_with_spaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    root = tmp_path / "Deepfakes App copy"
    serve(monkeypatch)
    detector.fetch(root, BASE)
    assert detector.verify(root)


@pytest.mark.parametrize("url", ["file:///etc", "ftp://example.invalid/x", "example.invalid"])
def test_fetch_accepts_only_http_base_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...], url: str
) -> None:
    requested = serve(monkeypatch)
    with pytest.raises(detector.DetectorError, match="http"):
        detector.fetch(tmp_path, url)
    assert requested == []


# --- verify --------------------------------------------------------------------------------------


def test_verify_lists_every_problem(tmp_path: Path, assets: tuple[detector.Asset, ...]) -> None:
    bad = assets[1].path(tmp_path)
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"x")
    with pytest.raises(detector.DetectorError) as info:
        detector.verify(tmp_path)
    message = str(info.value)
    assert f"{assets[0].name} missing" in message
    assert "size 1 bytes" in message
    assert f"{assets[2].name} missing" in message
    assert "detector fetch" in message


# --- package -------------------------------------------------------------------------------------


def _install(root: Path) -> None:
    for name, (folder, data) in FILES.items():
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / name).write_bytes(data)


def test_package_copies_verified_files(tmp_path: Path, assets: tuple[detector.Asset, ...]) -> None:
    _install(tmp_path)
    out = detector.package(tmp_path)
    assert out == tmp_path / "dist" / "detector-v1"
    assert sorted(p.name for p in out.iterdir()) == sorted(FILES)
    for asset in assets:
        assert (out / asset.name).read_bytes() == FILES[asset.name][1]


def test_package_refuses_a_file_with_the_wrong_hash(
    tmp_path: Path, assets: tuple[detector.Asset, ...]
) -> None:
    _install(tmp_path)
    path = assets[2].path(tmp_path)
    data = bytearray(path.read_bytes())
    data[-2] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(detector.DetectorError, match="SHA-256"):
        detector.package(tmp_path)
    assert not (tmp_path / "dist").exists()


def test_release_steps_match_feature_spec(tmp_path: Path) -> None:
    steps = detector.release_steps(tmp_path / "dist" / "detector-v1")
    assert "does not upload anything" in steps
    assert detector.RELEASE_TAG in steps
    assert "non-commercial research only" in steps
    for asset in detector.ASSETS:
        assert asset.name in steps
        assert asset.sha256 in steps
        assert f"{asset.size:,}" in steps


# --- command line --------------------------------------------------------------------------------


def test_cli_fetch_then_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    assets: tuple[detector.Asset, ...],
) -> None:
    serve(monkeypatch)
    root = ["--root", str(tmp_path)]
    assert detector.main(["fetch", "--base-url", BASE, *root]) == 0
    assert detector.main(["verify", *root]) == 0
    assert "OK" in capsys.readouterr().out


def test_cli_reports_errors_with_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    assets: tuple[detector.Asset, ...],
) -> None:
    offline(monkeypatch)
    assert detector.main(["fetch", "--base-url", BASE, "--root", str(tmp_path)]) == 1
    assert detector.main(["verify", "--root", str(tmp_path)]) == 1
    assert detector.main(["package", "--root", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert err.count("error:") == 3
    assert "Traceback" not in err


def test_cli_package_prints_the_steps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], assets: tuple[detector.Asset, ...]
) -> None:
    _install(tmp_path)
    assert detector.main(["package", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Publish release" in out
    assert "release notes" in out


# --- review 006-r1 #1 (redirect hosts) and #2 (local vs network errors) ---------------------------


def _fake_download(
    monkeypatch: pytest.MonkeyPatch, error: BaseException | None = None
) -> list[object]:
    """Replace the download in detector.py; record ``allowed_hosts``; raise ``error`` if given."""
    seen: list[object] = []

    def fake(
        url: str, dest: Path, max_bytes: int | None = None, allowed_hosts: object = None
    ) -> None:
        seen.append(allowed_hosts)
        if error is not None:
            raise error
        dest.write_bytes(FILES[url.rsplit("/", 1)[-1]][1])

    monkeypatch.setattr(detector, "download", fake)
    return seen


def test_default_release_url_only_follows_github_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    seen = _fake_download(monkeypatch)
    detector.fetch(tmp_path)
    assert seen == [download.GITHUB_HOSTS] * len(assets)


def test_custom_base_url_follows_any_https_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    seen = _fake_download(monkeypatch)
    detector.fetch(tmp_path, BASE)
    assert seen == [None] * len(assets)


def test_refused_redirect_is_reported_and_nothing_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    _fake_download(monkeypatch, download.RedirectRefusedError("redirect to host 'x' refused"))
    with pytest.raises(detector.DetectorError, match="redirected"):
        detector.fetch(tmp_path)
    assert all_files(tmp_path) == []


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(13, "Permission denied"),
        OSError(28, "No space left on device"),
    ],
)
def test_local_write_error_is_not_called_a_network_problem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    assets: tuple[detector.Asset, ...],
    error: OSError,
) -> None:
    _fake_download(monkeypatch, error)
    with pytest.raises(detector.DetectorError) as info:
        detector.fetch(tmp_path, BASE)
    message = str(info.value)
    assert message.startswith("could not write")
    assert "internet" not in message
    assert all_files(tmp_path) == []


def test_target_folder_that_cannot_be_created_is_a_local_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: tuple[detector.Asset, ...]
) -> None:
    (tmp_path / "models").write_bytes(b"a file where the folder should be")
    seen = _fake_download(monkeypatch)
    with pytest.raises(detector.DetectorError, match="could not write"):
        detector.fetch(tmp_path, BASE)
    assert seen == []


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("network is unreachable"),
        TimeoutError("timed out"),
        ConnectionResetError(10054, "connection reset"),
        http.client.IncompleteRead(b"partial", 100),  # not an OSError, used to escape uncaught
    ],
)
def test_network_errors_name_the_release_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    assets: tuple[detector.Asset, ...],
    error: BaseException,
) -> None:
    _fake_download(monkeypatch, error)
    with pytest.raises(detector.DetectorError) as info:
        detector.fetch(tmp_path, BASE)
    assert str(info.value).startswith("could not download")
    assert detector.RELEASE_PAGE in str(info.value)
