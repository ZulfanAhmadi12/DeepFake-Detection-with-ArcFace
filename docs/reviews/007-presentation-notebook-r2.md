# Review 007-r2: Presentation notebook for the development process

| Field | Value |
|---|---|
| **Plan** | [`007-presentation-notebook`](../plans/007-presentation-notebook.md) |
| **Commits reviewed** | `503b184..af60bab` (`claude/plan-007-presentation-notebook`, tip `a8ad75a` adds QA docs only): `4cc8da5` (QA fix: Part B silences library output), `af60bab` (presenter copy). Also `503b184` itself, to verify the r1 findings. |
| **Date** | 2026-12-02 |
| **Role** | Reviewer (same session as r1). Independent: this session was started for review only. It did not write this plan's code or its QA fixes (the implementer session did) and did not write the plan (the lead/planner did). |
| **Risk tier** | A (user-supplied face video; output that could leak paths, Non-negotiable rule 5) |
| **Verdict** | **Go to QA**. Low finding 1 may be carried; it belongs to the macOS check on the Needs manual verification list. |

## Summary

`4cc8da5` fixes QA finding 1 for everything that goes through Python. While the face model loads, `sys.stdout` is redirected and warnings are ignored. While the analysis runs, warnings are ignored. The silencing covers every Part B path, hides no `app_text` message, and is undone after the cell. The new regression test fails without either half of the fix.

What remains is output that native libraries (onnxruntime, OpenCV/FFmpeg) write straight to the process's stdout/stderr, bypassing Python's `sys.stdout`. The fix cannot catch that. On Windows it never reaches the notebook (verified). On macOS and Linux, ipykernel forwards it into the cell output (finding 1).

`af60bab` is Markdown only and reads well. The restart instruction now matches the code.

## Findings

| # | Severity | File:line | Problem | Rule / requirement | Suggested fix | Status |
|---|---|---|---|---|---|---|
| 1 | Low | `notebooks/deepfake_detection_walkthrough.ipynb:807`, `:827` (Part B `b-run` cell) | `contextlib.redirect_stdout` and `warnings.catch_warnings` only act on Python-level output. Native code (onnxruntime's C++ logger, OpenCV/FFmpeg) writes straight to the process's stdout/stderr (file descriptors 1/2). ipykernel 7.4 forwards those writes into the cell output **only on Linux and macOS** (`.venv/Lib/site-packages/ipykernel/iostream.py:562`). Verified on Windows with nbclient: `os.write(2, …)`, inside and outside the redirect, and FFmpeg's "moov atom not found" for a damaged file went to the kernel's console, not to the notebook. On a Mac presenter's machine, any native log line during model load or decoding lands in the notebook. Today that is the plan's main presenting platform after Windows (criterion 8). I found no native message that carries a path or hostname: the CUDA fallback that leaked on Windows is a Python `print`, and macOS has no CUDA. So this is a residual risk, not an observed leak. | Non-negotiable rule 5; criteria 4, 8 | Lower the native loggers before the face model loads: `onnxruntime.set_default_logger_severity(3)` and `cv2.setLogLevel(0)` (or `OPENCV_LOG_LEVEL=OFF`), restoring both afterwards. Or redirect fd 1/2 around the two calls (`os.dup`/`os.dup2` to `os.devnull`). Either way, read the Part B output during the macOS manual check (Notes for QA). | Carried: plan 007 QA finding 4; checked in the macOS manual verification (current-status) |

No Critical, High or Medium findings.

Checks on what the lead asked (evidence):

- **Coverage of every Part B path.** In `part_b()` the empty-path and missing-file branches return before any library code runs, and they print only `app_text`-style text without the path. The face-model load (`FaceModel.__init__`: `weights.verify`, `preload_cuda_dlls`, the three `model_zoo.get_model` sessions, where onnxruntime's CUDA-fallback `print` happens) runs entirely inside `redirect_stdout` + `catch_warnings`. `analyze_video` runs inside `catch_warnings` (the insightface `FutureWarning` came from `face_align` during the analysis). The other Part B cells (`b-result`, `b-charts`) call only project code, XGBoost prediction and matplotlib. None of these printed a path in QA, and none leaked in the r1 checks.
- **No `app_text` message hidden.** The `with` blocks sit *inside* the `try`. An exception leaves the block first, which restores `sys.stdout` and the warning filters, and only then is `ERROR_WEIGHTS_MISSING`, `ERROR_FACE_MODEL`, `ERROR_TOO_LONG`, `ERROR_UNREADABLE`, `ERROR_TOO_FEW` or `ERROR_DEGENERATE` printed. `NOTICE_CPU` / the GPU line and the `STEP_FACES` progress lines are printed outside the redirect, since the analysis redirects warnings only and not stdout. Nothing the presenter needs reaches them as a Python warning. The test asserts that `NOTICE_CPU` and the result headline are present.
- **Restored, no global side effects.** Both are context managers: `redirect_stdout` puts ipykernel's `OutStream` back, and `catch_warnings` restores `warnings.filters`. An `"ignore"` action returns before the per-module `__warningregistry__` is written, so warnings ignored here can still show later. The only names left behind are the module imports `contextlib`, `io` and `warnings`.
- **The test fails without the fix.** With `notebooks/…ipynb` from `503b184` (before the fix) and the new test file, `test_part_b_output_holds_no_library_messages` failed with `'SECRET-HOST' not in …`. With only the `catch_warnings` around `analyze_video` removed (the redirect around the load kept), it failed with `'someone' not in …`. So each half is covered on its own. The fakes match the real mechanisms (a `print` in the model constructor; a `FutureWarning` during the analysis). The committed file was restored after both runs (`git status` clean).
- **`af60bab` (Markdown only).** The intro now says to run Settings and Setup after a restart, then the part from its first cell. That matches the fresh-kernel test (`settings`, `setup`, `a1`, `b-result`, `b-charts`) and the helpers' place in Setup. The new explanations are short and correct: variance, skewness, kurtosis, percentiles (p25/p50/p75), the five scores with deepfake as the positive class, and gain. The Part C privacy line now says correctly that the *app* deletes its copy of an upload and the notebook reads the file in place. No code cell changed. The committed notebook still has no outputs and no execution counts.

## Previous round findings

| r1 # | Severity | Status after verification |
|---|---|---|
| 1 | Medium | **Closed.** In `503b184`, `legend_below` and `feature_strips` are defined in the Setup cell and the helper-only cell is gone. `test_each_part_runs_right_after_setup_in_a_fresh_kernel` runs Settings, Setup, `a1`, `b-result` and `b-charts` in a fresh kernel and passes. |
| 2 | Low | **Closed.** `.gitignore:37` has `.ipynb_checkpoints/` (`git check-ignore` confirms for `notebooks/.ipynb_checkpoints/…`). The README now says JupyterLab saves automatically and gives the clear-outputs or `git restore` step. |

## Notes for QA

- **Focused tests run by the reviewer** (detached at `af60bab`): `uv run pytest tests/test_notebook.py -q`: 9 passed in 56 s. `ruff check`, `ruff format --check` and `mypy src` pass. The two mutation runs described above both failed as expected. Full suite: implementer's claim, not re-run.
- **macOS (Needs manual verification), finding 1:** on the Mac run of Part B, read the whole cell output of `b-run` for any native log line, e.g. `[W:onnxruntime…]`, `[ WARN:…] global …` or FFmpeg `[mov,mp4…]`. Check for a path, user name or hostname. Do this for a real video and for a damaged file.
- **Q11 on Windows:** already re-run by QA after `4cc8da5`. No further action from this review.
