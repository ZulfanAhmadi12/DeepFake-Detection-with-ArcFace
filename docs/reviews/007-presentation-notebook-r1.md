# Review 007-r1: Presentation notebook for the development process

| Field | Value |
|---|---|
| **Plan** | [`007-presentation-notebook`](../plans/007-presentation-notebook.md) |
| **Commits reviewed** | `ec47142..caf8c13` (`claude/plan-007-presentation-notebook`; `4750aa7` T1-T3, `caf8c13` T4) |
| **Date** | 2026-12-02 |
| **Role** | Reviewer. Independent: this session was started for review only. It did not write this plan's code (the implementer session did) and did not write the plan (the lead/planner did). |
| **Risk tier** | A (adds the `jupyterlab` dev dependency; Part B handles a user-supplied face video) |
| **Verdict** | **Go to QA**. Medium finding 1 and Low finding 2 may be carried; finding 1 is best fixed before QA Q12, because a presenter will meet it. |

## Summary

The notebook meets criteria 1-11. It calls the project's own functions and re-implements no formulas. The committed file has no outputs, no execution counts and no absolute paths. Part A asserts that the live CV equals the released meta's `cv_summary`, and that the retrained final model gives the same predictions as the released model, both to 1e-9. Part B never displays a frame or a face and never prints the video path. The `jupyterlab` dependency is in the `dev` group only, and runtime pins are unchanged.

Two gaps remain, both about how the notebook behaves when used in JupyterLab:

- After a kernel restart, the documented "Setup, then that part" fails, because the chart helpers live in a separate cell.
- JupyterLab's `.ipynb_checkpoints/` copies, which contain outputs, are not gitignored.

`security-review` and `code-review` were not run as skills, because no user approval was given in this session. I did the same checks by hand: the dependency and lock diff, data leaving the machine, temp files, paths and exceptions in output, image display, the assertions, and the test design.

## Findings

| # | Severity | File:line | Problem | Rule / requirement | Suggested fix | Status |
|---|---|---|---|---|---|---|
| 1 | Medium | `notebooks/deepfake_detection_walkthrough.ipynb:191` (helper cell defining `legend_below` and `feature_strips`); instructions at `:16` and in the Part B Markdown ("run Setup and this part"); comment at `:917` | The intro tells the presenter to re-run any part by running the **Setup** cell first and then that part. The Part B text says the same. But `legend_below` and `feature_strips` are defined in their own cell after Setup. After a kernel restart, Setup + Part A therefore stops in A1. I reproduced this with nbclient on the synthetic project: Settings, Setup, then the A1 cell raised `NameError: name 'legend_below' is not defined`. Part B fails the same way in its chart cell (`feature_strips`), although the comment at `:917` says "Part B needs only the Setup cell". A presenter who restarts the kernel during the talk gets an error. | Plan edge case "kernel restarted mid-way (each part re-runs from the setup cell)"; criterion 1 (written for a presenter who did not build the project) | Move the two helpers into the Setup cell, and drop the "only defines two chart helpers" Markdown cell. Or change the instructions to "run every cell from Settings down to that part". Add a headless test that runs Settings + Setup + the first Part A cell, so the edge case stays covered. | Fixed in the `fix(007): review r1` commit on `claude/plan-007-presentation-notebook` (hash recorded in the plan at QA): helpers moved into Setup, helper Markdown cell dropped, Part B comment corrected; new test `test_each_part_runs_right_after_setup_in_a_fresh_kernel` (failed with `NameError: legend_below` before the fix) |
| 2 | Low | `.gitignore` (no `.ipynb_checkpoints/` entry); `README.md:458` | JupyterLab autosaves an open notebook (every 2 minutes by default). It writes the executed notebook, with outputs, into the tracked file. It also writes a copy into `notebooks/.ipynb_checkpoints/`, which `git check-ignore` reports as **not** ignored. So after a Run All in JupyterLab: the tracked `.ipynb` shows as modified with outputs (the test would catch that at the next gate), and an untracked executed copy appears that `git add notebooks/` would commit. The outputs hold no frames, faces or video paths, only charts, feature-table numbers and Part B per-video numbers. But this works against criterion 7's design, under which executed copies live only in gitignored `reports/notebooks/`. The README says "If you save the notebook…", which hides the fact that saving happens automatically. | Criterion 7; QA Q10 ("nothing … tracked"); Non-negotiable rule 2 (spirit: no derived video data in git) | Add `.ipynb_checkpoints/` to `.gitignore`. Change the README line to: "JupyterLab saves the notebook automatically, with its results; before committing, choose **Edit → Clear Outputs of All Cells** and save, or run `git restore notebooks/deepfake_detection_walkthrough.ipynb`." | Fixed in the `fix(007): review r1` commit on `claude/plan-007-presentation-notebook` (hash recorded in the plan at QA): `.ipynb_checkpoints/` in `.gitignore` (`git check-ignore` confirms), README autosave line as suggested |

No Critical or High findings.

Checks that passed (evidence):

- **Clean committed file (criterion 7).** Every code cell has `outputs == []` and `execution_count is None`; `nbformat.validate` passes. The absolute-path regex finds nothing, and the only full URLs are the public GitHub links in Part C. The defaults are `RUN_SUBSET_STUDY = False` and `VIDEO_PATH = ""`. `reports/notebooks/` is ignored through `reports/` (`.gitignore:10`).
- **No absolute paths at run time.** The Setup cell does `os.chdir` to the project root, found by walking up to `pyproject.toml` + `src/deepfake_detector/`. Every path after that is relative (`featurize.DEFAULT_OUT`, `training.DEFAULT_MODELS_DIR`, `detector.verify(Path())`). `verify` builds its messages from those relative paths, so the `SetupError` text holds no absolute path. `%xmode Minimal` keeps tracebacks to type and message. The headless test also checks that the temp root never appears in the outputs.
- **Live CV equals the released meta.** In A4, the mean and std of all 5 metrics are compared with `META["cv_summary"]` and must agree to `<= 1e-9`; the "reproduced live" line prints only after that. A5 asserts `final_n_estimators(CV) == META["n_estimators"]` and that live predictions equal the released booster's on all rows to `<= 1e-9`. The test checks the "reproduced live" text on synthetic data. The implementer reports a difference of 0.0 on the real release files (claim; this is QA Q2).
- **Part B, no images and no path (criterion 4; rules 1, 5).** The notebook has no `imshow`, `imread`, `PIL`, `IPython.display.Image` or `VideoCapture`, and a test checks this. `AnalysisResult` (`analyze.py:99`) holds no frames, embeddings or similarities. The video is read in place, so no temp copy is made, and nothing leaves the machine. Every failure path prints an `app_text` message without the path: missing file, missing weights, face model failure, too long, unreadable, too few frames, degenerate. The test checks that a missing path is not echoed. `FaceModel` loads weights from the relative `models/` path, and InsightFace's `model_zoo` prints nothing.
- **App wording (rule 4).** Part B uses `result.headline`, `LEAN_TEXT`, `UNDER_LEAN`, `frames_line` and all four `Caveats` fields (`training`, `largest_face`, `short_video`, `dropped`), the same building blocks as `app.py:149-172`.
- **Fair evaluation (A3).** `identity_groups()` is asserted equal to the table's groups, and the cell asserts that each group sits in exactly one fold.
- **Charts (criterion 6).** Colours come from `figures.STYLE` / `SUBSET_STYLE` / `VIOLET`. Violet is used only for single-series charts (learning curve, importance, Part B histogram), never next to blue. Titles state the finding, and axes have units.
- **Dependency (criterion 9).** `jupyterlab>=4.6.6` is in `[dependency-groups].dev` only. The `uv.lock` diff adds 75 packages and changes the version of none. `uv export --no-dev --no-emit-project --frozen --no-hashes` gives identical output at `ec47142` and at `caf8c13` (213 lines, empty diff). The commit message names the dependency and its reason.
- **README (criteria 10, 11).** It has the "Presentation notebook" section with install link, `detector fetch`, `uv run jupyter lab` for both shells, run time, the subset-study and Part B switches, the no-face-images note and the `nbconvert` command. The "Study later" line is present.
- **Tests.** `tests/test_notebook.py`: 4 static tests and 3 headless runs (end to end, missing video, missing release files → `detector fetch` text). No skipped tests and no edited fixtures. One cell that pins `detector.ASSETS` to the synthetic files is added to the in-memory copy only. The committed notebook has no test switch.

## Notes for QA

- **Focused tests run by the reviewer** (worktree, detached at `caf8c13`): `uv run pytest tests/test_notebook.py -q`: 7 passed in 48 s. `ruff check`, `ruff format --check` and `mypy src` pass. Full suite: the implementer reports 343 passed, 1 deselected (claim, not re-run).
- **Q1 / Q12:** restart the kernel once during the walkthrough and follow the notebook's own re-run instruction (finding 1).
- **Q10:** after running in JupyterLab, check `git status` for `notebooks/.ipynb_checkpoints/` and for a modified tracked notebook (finding 2). Restore or clear before finishing.
- **Q5, Q11:** with a real video, confirm the executed copy holds no image output except the matplotlib charts, and no part of the video's path. Also check stderr output (onnxruntime and InsightFace messages) for paths.
- **Q6 and criterion 2:** the Setup cell took 7.7-8.2 s on the development PC, close to the 10 s limit. Time it on a laptop and on CPU.
- **Kernel choice:** the notebook asks for kernel `python3`. On a machine where someone once ran `ipykernel install --user` under that name, Jupyter prefers that user kernelspec over the project's `.venv`, and `import deepfake_detector` fails. If a classmate hits this, choose the kernel from the project's `.venv` in JupyterLab. Worth one line in the README if QA sees it.
- **macOS** was not run by the implementer (no Mac). It stays on the Needs manual verification list.
