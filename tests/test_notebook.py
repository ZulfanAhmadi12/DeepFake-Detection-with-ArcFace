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

from deepfake_detector import app_text, detector, training, weights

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


def _run(
    root: Path,
    assets: list[detector.Asset] | None,
    extra: str = "",
    only: list[str] | None = None,
) -> nbformat.NotebookNode:
    """Execute the notebook in a fresh kernel. ``only`` keeps just these entries, in this order:
    a committed cell's id, or code to run as a new cell (as after a kernel restart)."""
    nb = nbformat.read(NOTEBOOK, as_version=4)
    if only is not None:
        by_id = {c.id: c for c in nb.cells}
        nb.cells = [by_id.get(e) or nbformat.v4.new_code_cell(e) for e in only]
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


SYNTHETIC_ANALYSIS = """
import numpy as np
ANALYSIS = analyze.AnalysisResult(
    status="ok", values=np.linspace(0.1, 0.9, 9), total_frames=120, kept=100,
    drops={"no_face": 10, "low_score": 5, "pose": 5}, fps=25.0, below_hist=3,
    hist_counts=np.arange(len(style.SIM_EDGES) - 1, dtype=np.int64),
)
"""


def test_each_part_runs_right_after_setup_in_a_fresh_kernel(tmp_path: Path) -> None:
    """Kernel restarted mid-talk (plan edge case; review 007-r1 #1): Settings, Setup, then the
    first cell of Part A, and Part B's result and chart cells, with nothing else run before."""
    assets = _fake_project(tmp_path)
    only = ["settings", "setup", "a1", SYNTHETIC_ANALYSIS, "b-result", "b-charts"]
    nb = _run(tmp_path, assets, only=only)
    images = [o for c in _code(nb) for o in c.outputs if "data" in o and "image/png" in o.data]
    assert len(images) == 3  # A1 frames per video; Part B histogram and feature strips
    assert "estimated chance that this is a deepfake" in _text(nb)


LIBRARY_CHATTER = """
import warnings
from deepfake_detector import analyze as _analyze, faces as _faces


class _NoisyFaceModel:  # stands in for onnxruntime's CUDA fallback print (hostname inside)
    providers = {"recognition": _faces.CPU}

    def __init__(self, models_dir):
        print("EP Error CUDA failure 100 ; hostname=SECRET-HOST")

    def analyse(self, frame):
        raise AssertionError("not called")


def _noisy_analyze(path, analyse, on_progress=None):  # insightface's FutureWarning (a path)
    warnings.warn("C:/Users/someone/site-packages/insightface/face_align.py", FutureWarning)
    return ANALYSIS


_faces.FaceModel = _NoisyFaceModel
_analyze.analyze_video = _noisy_analyze
VIDEO_PATH = "video.mp4"
"""


def test_part_b_output_holds_no_library_messages(tmp_path: Path) -> None:
    """QA 007 finding 1: library prints and warnings carried the hostname and the user's
    install path into Part B's output (rule 5, criterion 7)."""
    assets = _fake_project(tmp_path)
    (tmp_path / "video.mp4").write_bytes(b"stand-in; analyze_video is replaced")
    only = ["settings", "setup", SYNTHETIC_ANALYSIS, LIBRARY_CHATTER, "b-run", "b-result"]
    nb = _run(tmp_path, assets, only=only)
    outputs = _text(nb)
    assert "estimated chance that this is a deepfake" in outputs  # Part B really ran
    assert app_text.NOTICE_CPU in outputs
    for leaked in ("SECRET-HOST", "EP Error", "someone", "FutureWarning"):
        assert leaked not in outputs


def test_part_b_with_a_missing_video_gives_a_message_and_continues(tmp_path: Path) -> None:
    assets = _fake_project(tmp_path)
    nb = _run(tmp_path, assets, 'VIDEO_PATH = "no-such-video.mp4"')
    text = _text(nb)
    assert "No video file was found" in text
    assert "no-such-video" not in text  # the presenter's path is never printed (rule 5)
    assert "Part C" in "\n".join(c.source for c in nb.cells)


# --- committed results copy (criterion 12, amendment P1) -------------------------------------

RESULTS = ROOT / "notebooks" / "deepfake_detection_walkthrough_results.ipynb"


def _between(nb: nbformat.NotebookNode, first: str, last: str) -> list[nbformat.NotebookNode]:
    ids = [c.id for c in nb.cells]
    return [c for c in nb.cells[ids.index(first) : ids.index(last)] if c.cell_type == "code"]


def _results_cells(nb: nbformat.NotebookNode) -> list[tuple[str, str, str]]:
    return [(c.id, c.cell_type, c.source) for c in nb.cells if c.id != "results-note"]


def test_results_copy_has_the_clean_notebooks_code_and_every_cell_ran() -> None:
    """Regenerate with `uv run python notebooks/build_results.py` after changing the notebook."""
    results = nbformat.read(RESULTS, as_version=4)
    nbformat.validate(results)
    clean = nbformat.read(NOTEBOOK, as_version=4)
    assert [c.source for c in _code(results)] == [c.source for c in _code(clean)]
    # Markdown too, so the published text and links never go stale (review 007-r3 #2).
    assert _results_cells(results) == _results_cells(clean)
    for cell in _code(results):
        assert cell.execution_count is not None, cell.id
        for out in cell.outputs:
            assert out.output_type != "error", cell.id
            assert out.get("name") != "stderr", cell.id
        assert "execution" not in cell.metadata, cell.id  # no execution timestamps


def test_results_copy_shows_part_a_results_and_part_b_only_skipped() -> None:
    results = nbformat.read(RESULTS, as_version=4)
    a4 = next(c for c in results.cells if c.id == "a4")
    assert "reproduced live" in _text(nbformat.v4.new_notebook(cells=[a4]))
    subsets = next(c for c in results.cells if c.id == "a6-subsets")
    assert "511 of 511 combinations" in _text(nbformat.v4.new_notebook(cells=[subsets]))
    part_b = _between(results, "part-b", "part-c")
    for cell in part_b:
        for out in cell.outputs:
            assert out.output_type == "stream" and out.name == "stdout", cell.id
    text = "".join(o.text for c in part_b for o in c.outputs)
    assert "Part B skipped" in text
    assert "Nothing to show" in text


def test_results_copy_holds_nothing_about_the_machine() -> None:
    import getpass
    import socket

    raw = RESULTS.read_text(encoding="utf-8")
    assert RESULTS.stat().st_size < 3_000_000
    assert not ABSOLUTE_PATH.search(raw)
    outputs = _text(nbformat.read(RESULTS, as_version=4))
    for value in (getpass.getuser(), socket.gethostname(), str(Path.home())):
        if len(value) >= 3:
            assert value.lower() not in outputs.lower()


def test_setup_cell_stops_with_the_fetch_command_when_files_are_missing(tmp_path: Path) -> None:
    (tmp_path / "src" / "deepfake_detector").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "deepfake-detector"\n', "utf-8")
    (tmp_path / "notebooks").mkdir()
    with pytest.raises(CellExecutionError, match=r"deepfake_detector\.detector fetch"):
        _run(tmp_path, None)
