"""Build the results copy of the presentation notebook (plan 007, criterion 12).

    uv run python notebooks/build_results.py

Runs ``deepfake_detection_walkthrough.ipynb`` on the CPU against the released ``detector-v1``
files (``detector fetch``), with the feature-combination study on and Part B off, and writes
``deepfake_detection_walkthrough_results.ipynb`` next to it, for reading on GitHub. The clean
notebook is not changed. The run stops without writing if a cell fails (including Part A's
"reproduced live" checks) or if an output would show something about this computer.
"""

from __future__ import annotations

import copy
import getpass
import os
import re
import socket
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = Path(__file__).resolve().parent
CLEAN = HERE / "deepfake_detection_walkthrough.ipynb"
RESULTS = HERE / "deepfake_detection_walkthrough_results.ipynb"
SETTINGS_FOR_THE_RUN = 'RUN_SUBSET_STUDY = True\nVIDEO_PATH = ""'
MAX_BYTES = 3_000_000
ABSOLUTE_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|(?<![\w.:/])/(Users|home|mnt|tmp)/")

NOTE = """\
**This is the results copy.** It shows Part A as it ran on the released model and feature table
(`detector-v1`), on the processor, with the feature-combination study switched on
(`RUN_SUBSET_STUDY = True`) and no video (`VIDEO_PATH = ""`, so Part B is skipped). Those two
settings were set only for this run; the Settings cell below shows the notebook's defaults.
Setup's line about a GPU for Part B describes the computer that generated this copy. It was
generated with `uv run python notebooks/build_results.py`, not edited by hand. To run the
notebook yourself, open `deepfake_detection_walkthrough.ipynb` (see the README)."""


class BuildError(RuntimeError):
    pass


def _output_text(nb: nbformat.NotebookNode) -> str:
    parts: list[str] = []
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            parts.append(out.get("text", ""))
            parts.extend(v for k, v in out.get("data", {}).items() if k.startswith("text/"))
            parts.extend(out.get("traceback", []))
    return "\n".join(parts)


def _cells(nb: nbformat.NotebookNode) -> list[tuple[str, str, str]]:
    """Every cell's id, type and source, without the results copy's own note."""
    return [(c.id, c.cell_type, c.source) for c in nb.cells if c.id != "results-note"]


def execute(clean: nbformat.NotebookNode) -> nbformat.NotebookNode:
    nb = copy.deepcopy(clean)
    params = next(i for i, c in enumerate(nb.cells) if "parameters" in c.metadata.get("tags", []))
    nb.cells.insert(params + 1, nbformat.v4.new_code_cell(SETTINGS_FOR_THE_RUN, id="run-settings"))
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # the kernel inherits it: everything on the CPU
    client = NotebookClient(
        nb,
        timeout=3600,
        kernel_name="python3",
        record_timing=False,  # no execution timestamps in cell metadata
        resources={"metadata": {"path": str(HERE)}},
    )
    try:
        client.execute()
    except CellExecutionError as exc:
        raise BuildError(f"A cell failed, nothing written.\n{exc}") from None
    nb.cells = [c for c in nb.cells if c.get("id") != "run-settings"]
    return nb


def tidy(nb: nbformat.NotebookNode) -> None:
    """Number the cells 1..n as in one top-to-bottom run, and put the note in front."""
    count = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        cell.execution_count = count
        cell.metadata.pop("execution", None)
        for out in cell.outputs:
            if out.output_type == "execute_result":
                out.execution_count = count
    nb.cells.insert(0, nbformat.v4.new_markdown_cell(NOTE, id="results-note"))


def check(nb: nbformat.NotebookNode, clean: nbformat.NotebookNode) -> None:
    """Refuse to write anything a reader on GitHub should not see. Messages name cells only,
    never the offending text (it may be a path or a name)."""
    code = [c for c in nb.cells if c.cell_type == "code"]
    if _cells(nb) != _cells(clean):  # code and Markdown, in order (review 007-r3 #2)
        raise BuildError("The cells differ from the clean notebook.")
    for cell in code:
        for out in cell.outputs:
            if out.output_type == "error" or out.get("name") == "stderr":
                raise BuildError(f"Cell {cell.id!r} wrote an error or a stderr message.")
    text = _output_text(nb)
    if ABSOLUTE_PATH.search(text):
        raise BuildError("An output holds an absolute path.")
    for what, value in (
        ("the user name", getpass.getuser()),
        ("the computer name", socket.gethostname()),
        ("the home folder", str(Path.home())),
        ("the project folder", str(HERE.parent)),
    ):
        if len(value) >= 3 and value.lower() in text.lower():
            raise BuildError(f"An output holds {what}.")
    if "reproduced live" not in text:
        raise BuildError("Part A's reproduced-live check did not print its result.")


def main() -> int:
    clean = nbformat.read(CLEAN, as_version=4)
    try:
        nb = execute(clean)
        tidy(nb)
        check(nb, clean)
        nbformat.validate(nb)
        data = nbformat.writes(nb) + "\n"
        if len(data.encode("utf-8")) >= MAX_BYTES:
            raise BuildError(f"The results copy would be {len(data) // 1000} kB (limit 3 MB).")
    except BuildError as exc:
        print(f"build_results: {exc}", file=sys.stderr)
        return 1
    RESULTS.write_text(data, encoding="utf-8", newline="\n")
    print(f"Wrote {RESULTS.relative_to(HERE.parent).as_posix()} ({len(data) // 1000} kB).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
