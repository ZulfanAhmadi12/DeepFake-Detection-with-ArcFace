"""The presentation notebook (plan 007, R17): committed clean, and runs end to end headless.

The headless runs use a synthetic feature table and a model trained on it with the project's own
functions, in a temporary folder laid out like the project. The release hashes pinned in
``detector.ASSETS`` are swapped for the synthetic files' hashes by one cell put in front of the
in-memory copy; the committed notebook itself has no test switch.
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

from deepfake_detector import detector, training, weights

from .conftest import write_feature_table

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "deepfake_detection_walkthrough.ipynb"
TIMEOUT_S = 600
ABSOLUTE_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|(?<![\w.:/])/(Users|home|mnt|tmp)/")


def _code(nb: nbformat.NotebookNode) -> list[nbformat.NotebookNode]:
    return [c for c in nb.cells if c.cell_type == "code"]


# --- committed file (criterion 7) ------------------------------------------------------------


def test_committed_notebook_has_no_outputs_or_execution_counts() -> None:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    for cell in _code(nb):
        assert cell.outputs == [], cell.source[:60]
        assert cell.execution_count is None, cell.source[:60]


def test_committed_notebook_has_no_absolute_paths() -> None:
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert not ABSOLUTE_PATH.search(text)


def test_notebook_defaults_keep_the_optional_parts_off() -> None:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    source = "\n".join(c.source for c in _code(nb))
    assert re.search(r"^RUN_SUBSET_STUDY = False\b", source, re.M)
    assert re.search(r'^VIDEO_PATH = ""', source, re.M)


def test_notebook_never_displays_images_from_files() -> None:
    """No frame or face image (rule 5): no image readers or image display calls."""
    nb = nbformat.read(NOTEBOOK, as_version=4)
    source = "\n".join(c.source for c in _code(nb))
    for forbidden in ("imshow", "imread", "IPython.display.Image", "PIL", "VideoCapture"):
        assert forbidden not in source


# --- headless execution (criteria 2-4, edge cases) -------------------------------------------


def _fake_project(root: Path) -> list[detector.Asset]:
    """A folder the notebook recognises as the project, with a synthetic table and model.

    Returns release assets pinned to the synthetic files (same names and folders as §6.1).
    """
    (root / "src" / "deepfake_detector").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "deepfake-detector"\n', "utf-8")
    (root / "notebooks").mkdir()
    table = write_feature_table(
        root / "data" / "features" / "features_v1.csv",
        30,
        shift=0.8,
        chains=4,
        not_ok=2,
        sha=weights.BUFFALO_L_SHA256,
    )
    data = training.load_table(table)
    cv = training.cross_validate(data)
    n_estimators = training.final_n_estimators(cv)
    model = training.train_final(data, n_estimators)
    meta = training.build_meta(data, model, n_estimators, cv)
    training.save_model(model, meta, root / "models" / "detector")
    assets = []
    for asset in detector.ASSETS:
        path = asset.path(root)
        assets.append(
            detector.Asset(
                asset.name, asset.folder, path.stat().st_size, detector.sha256_file(path)
            )
        )
    return assets


def _run(root: Path, assets: list[detector.Asset] | None, extra: str = "") -> nbformat.NotebookNode:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    lines = ["import deepfake_detector.detector as _d", "from pathlib import Path"]
    if assets is not None:
        pinned = ", ".join(
            f"_d.Asset({a.name!r}, Path({a.folder.as_posix()!r}), {a.size}, {a.sha256!r})"
            for a in assets
        )
        lines.append(f"_d.ASSETS = ({pinned},)")
    nb.cells.insert(0, nbformat.v4.new_code_cell("\n".join(lines)))
    if extra:
        params = next(
            i for i, c in enumerate(nb.cells) if "parameters" in c.metadata.get("tags", [])
        )
        nb.cells.insert(params + 1, nbformat.v4.new_code_cell(extra))
    # The kernel starts in notebooks/, as JupyterLab and nbconvert do; the notebook finds the root.
    client = NotebookClient(
        nb,
        timeout=TIMEOUT_S,
        kernel_name="python3",
        resources={"metadata": {"path": str(root / "notebooks")}},
    )
    client.execute()
    return nb


def _text(nb: nbformat.NotebookNode) -> str:
    parts: list[str] = []
    for cell in _code(nb):
        for out in cell.outputs:
            if out.output_type == "stream":
                parts.append(out.text)
            elif "data" in out and "text/plain" in out.data:
                parts.append(out.data["text/plain"])
            if "data" in out and "text/markdown" in out.data:
                parts.append(out.data["text/markdown"])
    return "\n".join(parts)


def test_notebook_runs_end_to_end_on_synthetic_data(tmp_path: Path) -> None:
    assets = _fake_project(tmp_path)
    nb = _run(tmp_path, assets)
    text = _text(nb)
    assert "reproduced live" in text  # CV and final-model assertions passed
    assert "Part B skipped" in text
    images = [o for c in _code(nb) for o in c.outputs if "data" in o and "image/png" in o.data]
    assert len(images) >= 4  # frames per video, features, learning curve, importance
    assert str(tmp_path) not in text and tmp_path.as_posix() not in text  # no absolute paths


def test_part_b_with_a_missing_video_gives_a_message_and_continues(tmp_path: Path) -> None:
    assets = _fake_project(tmp_path)
    nb = _run(tmp_path, assets, 'VIDEO_PATH = "no-such-video.mp4"')
    text = _text(nb)
    assert "No video file was found" in text
    assert "no-such-video" not in text  # the presenter's path is never printed (rule 5)
    assert "Part C" in "\n".join(c.source for c in nb.cells)


def test_setup_cell_stops_with_the_fetch_command_when_files_are_missing(tmp_path: Path) -> None:
    (tmp_path / "src" / "deepfake_detector").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "deepfake-detector"\n', "utf-8")
    (tmp_path / "notebooks").mkdir()
    with pytest.raises(CellExecutionError, match=r"deepfake_detector\.detector fetch"):
        _run(tmp_path, None)
