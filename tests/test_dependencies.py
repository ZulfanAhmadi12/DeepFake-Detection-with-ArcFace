"""Platform split of the face-model runtime in pyproject.toml (plan 006, R15).

Windows/Linux get the GPU build, macOS the CPU build of the same series; the CPU package must
never resolve next to the GPU one, because both install the import name ``onnxruntime``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from packaging.markers import Marker
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

WINDOWS = {"sys_platform": "win32", "platform_machine": "AMD64"}
LINUX = {"sys_platform": "linux", "platform_machine": "x86_64"}
MAC_ARM = {"sys_platform": "darwin", "platform_machine": "arm64"}


def _config() -> dict[str, Any]:
    with PYPROJECT.open("rb") as fh:
        return tomllib.load(fh)


def _requirements(entries: list[str], name: str) -> list[Requirement]:
    reqs = [Requirement(entry) for entry in entries]
    return [r for r in reqs if r.name == name]


def _applies(req: Requirement, env: dict[str, str]) -> bool:
    return req.marker is None or req.marker.evaluate(env)


def _installed_on(entries: list[str], name: str, env: dict[str, str]) -> list[Requirement]:
    return [r for r in _requirements(entries, name) if _applies(r, env)]


def test_gpu_runtime_everywhere_except_macos() -> None:
    deps = _config()["project"]["dependencies"]
    for env in (WINDOWS, LINUX):
        gpu = _installed_on(deps, "onnxruntime-gpu", env)
        assert len(gpu) == 1
        assert gpu[0].extras == {"cuda", "cudnn"}
        assert _installed_on(deps, "onnxruntime", env) == []
    assert _installed_on(deps, "onnxruntime-gpu", MAC_ARM) == []


def test_cpu_runtime_on_macos_in_the_same_series() -> None:
    deps = _config()["project"]["dependencies"]
    (cpu,) = _installed_on(deps, "onnxruntime", MAC_ARM)
    (gpu,) = _requirements(deps, "onnxruntime-gpu")
    assert cpu.specifier == gpu.specifier
    assert cpu.specifier.contains("1.32.0")
    assert not cpu.specifier.contains("1.33.0")


def test_override_keeps_cpu_runtime_off_windows_and_linux() -> None:
    overrides = _config()["tool"]["uv"]["override-dependencies"]
    for env in (WINDOWS, LINUX):
        assert _installed_on(overrides, "onnxruntime", env) == []
        assert _installed_on(overrides, "opencv-python", env) == []
    (cpu,) = _installed_on(overrides, "onnxruntime", MAC_ARM)
    assert cpu.specifier.contains("1.32.0")
    assert _installed_on(overrides, "opencv-python", MAC_ARM) == []


def test_required_environments_are_windows_and_apple_silicon() -> None:
    envs = [Marker(m) for m in _config()["tool"]["uv"]["required-environments"]]
    assert any(m.evaluate(WINDOWS) for m in envs)
    assert any(m.evaluate(MAC_ARM) for m in envs)
    intel_mac = {"sys_platform": "darwin", "platform_machine": "x86_64"}
    assert not any(m.evaluate(intel_mac) for m in envs)
