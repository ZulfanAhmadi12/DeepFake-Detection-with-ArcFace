# Plan 007: Presentation notebook for the development process

## Status

| Field | Value |
|---|---|
| **Status** | QA passed (2026-12-02; GitHub/nbviewer rendering after the push, laptop timing and macOS: Needs manual verification) |
| **References** | requirement R17 (new), R6–R8, R10, R13, R15, R16; contracts `docs/engineering/feature-spec.md` §§3, 5, 6.1, 7; Non-negotiable rules 1, 2, 5 |
| **Prerequisites** | plan 006 at QA passed **and merged** (macOS install, `detector fetch` of the model and feature table, README install guide); the `detector-v1` GitHub Release published by the user |
| **Implementation commits** | `e84d127..HEAD` of `claude/plan-007-presentation-notebook` (rebased onto develop `e84d127`): `8e5f82a` feat(007) and `4d8f6a1` docs(007) (reviewed as `4750aa7`/`caf8c13` in r1), `503b184` fix(007) review r1, `4cc8da5` and `af60bab` fix(007) QA findings 1-2, then QA docs commits; after the rebase onto `6f8a799`: `f168c35` feat(007) criterion 12 (amendment P1) |
| **Review** | [r1](../reviews/007-presentation-notebook-r1.md): Go to QA; Medium #1 and Low #2 fixed in `503b184`. [r2](../reviews/007-presentation-notebook-r2.md) (`503b184..af60bab`): Go to QA; QA fix `4cc8da5` verified; Low r2 #1 carried (native fd-level logs reach the notebook on macOS/Linux) |
| **E2E slot** | Held by plan 007 QA since 2026-12-02 |

## Summary

A Jupyter notebook that a classmate can open on their own Windows or macOS computer after following the README install guide, and use to show a professor how the detector works and how it was trained and evaluated. It runs end to end without the FaceForensics++ dataset, using the released feature table and model; an optional part runs the face pipeline live on one video the presenter supplies.

## Concepts (for the user)

The notebook calls the project's own functions instead of copying their code, so what the professor sees is exactly what the app and the report use. Because the dataset and the face embeddings cannot be shared, the notebook starts from the 9 features per video (shared through the release), which is enough to redo the whole training and evaluation live in about two minutes.

## Scope

- In: `notebooks/deepfake_detection_walkthrough.ipynb`; `jupyterlab` in the dev dependency group; a "Presentation notebook" README section; a test that executes the notebook headless on synthetic data and checks it has no stored outputs; study-later line.
- Out: distributing the dataset, embeddings or face images; changing the pipeline, model or app; slides; a hosted notebook service (Colab, Binder: they would send data off the machine).

## Requirements and acceptance criteria

User decisions 2026-12-01: JupyterLab in the browser; the notebook is for a classmate presenting to the professor, on the classmate's computer.

1. **Audience and tone (R17).** Markdown cells written for a presenter who did not build the project: each section starts with one plain sentence of what it shows and why, ends with what to point out to the professor; English, short sentences, no jargon without a one-line explanation. The 7-step map (frames → faces → ArcFace → similarity → 9 statistics → XGBoost → evaluation) is shown once at the top as a numbered list and each section names its step.
2. **Setup cell.** Checks, with clear messages and the exact fix command, that the model and feature table exist and verify against feature-spec §6.1 (reuse `detector verify`); reports GPU or CPU. Runs in under 10 seconds.
3. **Part A, always runnable without the dataset (R6–R8, R16).**
   1. The data: from the feature table, counts per class, excluded videos and why, frames per video histogram (rebuilds F3's content from `n_valid`).
   2. The 9 features: real versus deepfake strip plots per feature (rebuilds F2 from the table) and one sentence on skewness.
   3. Fair evaluation: identity groups (`identity_groups()`), how many groups, and a check that no identity is in two folds.
   4. Training live: `cross_validate()` with the paper's settings; per-fold and mean ± std accuracy, precision, recall, F1, ROC AUC; pooled confusion matrix. Results must equal `cv_summary` in the released meta to 1e-9 (deterministic), and the notebook asserts this so the presenter can say "reproduced live".
   5. Final model: train with the meta's `n_estimators`; its predictions equal the released model's on all rows (asserted).
   6. Comparison with the paper (values from `paper.py`), learning curve (`learning_curve()`), and feature importance; the 511-subset study is behind a flag `RUN_SUBSET_STUDY = False` by default (about a minute; the presenter can switch it on).
   Total Part A runtime under 3 minutes on a laptop CPU (measured in QA and stated in the notebook).
4. **Part B, optional live demo on one video (R10).** A cell where the presenter sets `VIDEO_PATH` to a video they are allowed to use (their own recording, or an FF++ file if they have the dataset). It runs `analyze_video()` and shows: frames kept and dropped per reason, the similarity histogram, the 9 features next to the training distribution, the probability with the same lean wording and caveats as the app. If `VIDEO_PATH` is empty the part is skipped with a message. **No frame or face image is ever displayed or saved**; only numbers and charts (Non-negotiable rule 5 and FF++ terms).
5. **Part C, how it was built.** A short Markdown section: the plan → implement → review → QA workflow, the six plans and what each delivered (links to `docs/plans/` on GitHub), and the main evidence (tests, reviews, determinism), linking the coursework report if the user provides its link. No code.
6. **Charts.** Matplotlib with the project's style constants (real `#2a78d6`, deepfake `#eb6834`, single series violet `#6250d6`, never violet next to blue), titles that state the finding, axis labels with units.
7. **Clean committed file (rules 2, 5).** The committed `.ipynb` has no outputs and no execution counts (checked by a test); executed copies go to `reports/notebooks/` (gitignored) via a documented `jupyter nbconvert --execute` command. The one exception is the published results copy of criterion 12. No absolute paths in the notebook; paths are relative to the repo root (the notebook sets the working directory itself).
8. **Runs on Windows and macOS (R15).** `uv run jupyter lab` from the repo root opens it; the same cells run on both (macOS on CPU). Commands in the README for both shells.
9. **Dependency.** `jupyterlab` added to the `dev` dependency group only (named with its reason in the commit message); Windows package versions of runtime dependencies unchanged.
10. **README.** A "Presentation notebook" section: install (link to the install guide), `uv run python -m deepfake_detector.detector fetch`, `uv run jupyter lab`, which notebook to open, expected run time, how to switch on the subset study and Part B, and a note that no face images are shown.
11. **Study later (R13):** the notebook is added to the README "Study later" list as the guided tour of the code.
12. **Results viewable on GitHub (R17; amendment 2026-12-02, user decision P1).** An executed copy, `notebooks/deepfake_detection_walkthrough_results.ipynb`, is committed so anyone can open it on github.com and see every Part A result without installing anything.
    1. **Generated, not hand-edited.** One documented command (README, both shells) produces it from the clean notebook and the released `detector-v1` files, with `VIDEO_PATH = ""` and `RUN_SUBSET_STUDY = True` set at generation time (the clean notebook keeps its defaults), on the CPU. All Part A assertions must pass during generation.
    2. **Only Part A results.** Part B cells hold only their "skipped" messages. No frame, face, embedding or per-frame value of any video; only the aggregate tables and charts that Part A computes from the released feature table.
    3. **Nothing about the machine.** The outputs have no absolute path, user name, hostname, environment variable value or stderr library noise. Execution timestamps in cell metadata are removed. The "Part A took N s" line may stay.
    4. **In sync.** A test checks that the results copy's code-cell sources equal the clean notebook's, that every code cell ran without an error output, that Part B outputs are only the skip messages, that no output matches an absolute-path or user-name pattern, that the file is under 3 MB, and that the A4 output contains "reproduced live". Changing the clean notebook without regenerating the copy fails the gates.
    5. **README and notebook link it.** The README's "Presentation notebook" section and the clean notebook's first cell link to the results copy on GitHub (`main` branch URL), plus the nbviewer URL as a fallback in case GitHub's renderer fails. They say that it shows Part A only and was generated by the command above.

**Edge cases:** model or feature table missing or wrong checksum (setup cell stops with the fix command) · no GPU (CPU message) · `VIDEO_PATH` empty, missing or unreadable (Part B skipped or the app's error text) · video with too few usable frames (app's message) · kernel restarted mid-way (each part re-runs from the setup cell) · running from a different working directory (notebook resolves the repo root). Draft/inactive items and access revocation: not applicable.

## Contract changes

- Requirement R17 added (presentation notebook for a classmate, runs without the dataset).
- None to feature-spec: the notebook reads §§5, 6.1, 7 as written.

## Design and affected files

- `notebooks/deepfake_detection_walkthrough.ipynb` (new): imports `deepfake_detector` functions; no re-implemented formulas.
- `pyproject.toml`, `uv.lock`: `jupyterlab` in the dev group.
- `.gitignore`: `reports/notebooks/` (covered by `reports/` already: verify).
- `tests/test_notebook.py` (new): (a) the committed notebook has no outputs or execution counts; (b) it executes headless (nbclient, which ships with jupyterlab) against a small synthetic feature table and model in a temp dir, with Part B skipped; marked `slow` if it takes more than 30 seconds.
- `README.md`: criteria 10, 11, 12.5.
- `notebooks/deepfake_detection_walkthrough_results.ipynb` (new, generated; criterion 12) and the command or small script that generates it (for example `nbconvert --execute` with parameters injected into an in-memory copy, then stripping metadata). No new dependency: nbconvert, nbclient and nbformat come with jupyterlab.
- `tests/test_notebook.py`: criterion 12.4 checks.

## Risks

- A classmate's machine may lack the release files: the setup cell must fail clearly, not mid-way.
- A presenter might display a frame by adding a cell: the README and the Part B text say why not (licence, biometric data).
- The live CV must match the released meta exactly; any nondeterminism (thread count, library version) is caught by the assertion and documented as a known difference rather than hidden.
- The committed results copy publishes outputs on a public repository: only Part A aggregates from the already-public release files are allowed (criterion 12.2-12.3); a stale copy is caught by the sync test (12.4).

**Risk tier:** A — adds a dependency, listed in `.claude/workflow.md` § Risk tier A, and Part B handles a user-supplied face video.

## Tasks

- [x] T1 dev dependency + notebook Parts A and C
- [x] T2 Part B (optional live demo) without images
- [x] T3 tests (clean file, headless execution)
- [x] T4 README section and study-later line
- Implementation notes (2026-12-02, Windows PC, for QA):
  - Real release files (`detector verify` OK): live CV equals the meta's `cv_summary` and the
    retrained final model equals the released one, largest difference 0.0; accuracy
    77.7 ± 3.6 %. Part A took 6-7 s; the Setup cell 7.7-8.2 s (criterion 2 limit 10 s: time
    it on a laptop in QA).
  - `RUN_SUBSET_STUDY = True`: all 511 subsets equal plan 003's `feature_subsets.csv` (rank,
    features, accuracy); the study adds about 2¼ minutes here, more than the plan's "about a
    minute", so the notebook and README say "about 2-5 minutes".
  - Part B with the real face model: a synthetic no-face video gives the app's "Not enough
    usable frames" text, a damaged file the "couldn't read" text; the path is never printed.
    A real talking-head video is QA Q5.
  - The headless tests take about 20 s each, under the plan's 30 s threshold, so they are not
    marked `slow` and run in the default `uv run pytest` (343 passed).
  - dataviz validator (light mode): real/deepfake pair `#2a78d6,#eb6834` all checks PASS (CVD
    ΔE 24.7, normal 33.6); violet `#6250d6` PASS.
  - Not done: the coursework report link in Part C (not provided); macOS run (no Mac).
- [x] T6 (amendment P1) criterion 12: results copy on GitHub
  - `notebooks/build_results.py` (a script next to the notebook, not in `src/`: it imports
    nbclient, which is dev-only). It inserts `RUN_SUBSET_STUDY = True` / `VIDEO_PATH = ""` after
    Settings for the run only and removes that cell afterwards, so the code cells equal the clean
    notebook; sets `CUDA_VISIBLE_DEVICES=-1`; `record_timing=False` (no timestamps); renumbers the
    code cells 1..14; puts a Markdown note first saying how the copy was made and that the
    Settings cell shows the defaults. It refuses to write on a failed cell, any stderr output, an
    absolute path, the user name, computer name, home or project folder in any output, a missing
    "reproduced live", or 3 MB or more; messages name the cell, never the text.
  - Generated on this PC: 521 kB, 76 s (Part A with the study 71 s); 0 stderr outputs; Part B
    holds only "Part B skipped …" and "Nothing to show …"; numbers equal Q2 (77.7 ± 3.6, matrix
    110/37/29/120) and the 511-subset table.
  - Tests (`tests/test_notebook.py`, red before the file existed): code sources equal, every cell
    ran, no error/stderr, no `execution` metadata; A4 "reproduced live", study ran (511 of 511),
    Part B stdout skip text only; under 3 MB, no absolute path, no user/computer name or home
    folder. Changing one code cell of the clean notebook makes the sync test fail (checked).
  - Links: the clean notebook's intro and the README (`main` URL, nbviewer fallback; build
    command for PowerShell and macOS). They work once the branch reaches `main` on GitHub.
  - Note for review: Setup prints "a GPU (CUDA) is offered" in the copy, because
    `onnxruntime.get_available_providers()` lists CUDA from the installed package even with
    `CUDA_VISIBLE_DEVICES=-1`; Part A runs on the CPU either way. No value about the machine.
  - Gates at `f168c35`: ruff, format, mypy pass; pytest 348 passed, 1 deselected.
  - Lead add-on: presenter's guide (`docs/guides/presentation-notebook-guide.md`, develop 68028ed) linked
    from the README and the notebook's first cell (`main` URL); results copy regenerated (`f42ec37`); gates
    as above (348 passed).
- [ ] T5 QA in JupyterLab (browser pane) on Windows; CPU run timing

## QA scenarios

| ID | Group | Role / starting data | Steps | Expected result |
|---|---|---|---|---|
| Q1 | Normal | fresh clone + README install + `detector fetch` (local test server) | `uv run jupyter lab`, open the notebook, Run All | Part A completes; Part B skipped with its message; no errors |
| Q2 | Normal | Q1 | compare live CV and final-model predictions with the released meta and model | assertions pass; numbers equal the report (77.7 ± 3.6 % etc.) |
| Q3 | Normal | Q1 | read every Markdown cell as a presenter | each section says what it shows and what to point out; terms explained |
| Q4 | Variant | `RUN_SUBSET_STUDY = True` | Run All | top/bottom subsets equal `feature_subsets.csv` from plan 003 |
| Q5 | Variant | `VIDEO_PATH` = an FF++ dataset video | run Part B | probability equals the app's for that file; only numbers and charts shown |
| Q6 | Variant | GPU hidden (`CUDA_VISIBLE_DEVICES=-1`) | Run All | CPU message; Part A time measured and stated; under 3 minutes |
| Q7 | Edge case | rename `models/detector/` | run setup cell | stops with the `detector fetch` command; nothing else runs |
| Q8 | Edge case | `VIDEO_PATH` to a missing or unreadable file | run Part B | clear message, notebook continues |
| Q9 | Edge case | start JupyterLab from `notebooks/` instead of the repo root | Run All | still finds files (repo root resolved) |
| Q10 | Negative & security | after Q1–Q8 | `git status`, inspect committed `.ipynb` | no outputs, no execution counts, no absolute paths; nothing under `reports/`, `models/`, `data/` tracked |
| Q11 | Negative & security | executed copy from Q5 | search outputs | no image of a face or frame; no file path of the presenter's video |
| Q12 🔑 | Normal | Q1 | user (and ideally the classmate) walks through the notebook as if presenting | user confirms a classmate can present it to the professor |
| Q13 | Negative & security | results copy generated by the documented command (criterion 12) | sync test; search outputs for paths, user name, hostname, image outputs outside Part A charts; open it in GitHub's renderer on the pushed branch (or a local nbconvert to HTML if not pushed) | sources equal the clean notebook; Part B only skip messages; nothing about the machine; renders with all charts; numbers equal Q2 |

## Open questions

| # | Question (implementer) | Answer (planner with the user) |
|---|---|---|
| P1 | (user request 2026-12-02, during QA) Make the notebook accessible on GitHub. | User decisions: view results on GitHub through a committed executed copy of Part A (not a hosted runner such as Colab: Part B would send a face video off the machine); added to this plan, not a new one. Criterion 12 and Q13 added; review re-checks the change. |

## QA results

**Commit tested:** `af60bab` (fresh clone of the branch in a scratch folder; release files from `detector fetch` of the published `detector-v1`; face model copied from the main checkout and checked with `weights verify`). Q1-Q3 and Q7 ran on `503b184`/`4cc8da5` first and were re-run headless on `af60bab`.
**Rebase:** onto develop `6f8a799` (review r2, amendment P1) after QA; code unchanged. Hashes in this plan and the reviews are from before the rebase: `503b184` = `54fe7bb`, `4cc8da5` = `5276404`, `af60bab` = `e39e670`.
**Automated gates:** lint ✔ · type-check ✔ · test ✔ (345 passed, 1 deselected) · build n.a.
**Criterion 12 (Q13), commit tested:** `564a568` on develop `27a26e8` (after review r3); gates: lint ✔ · format ✔ · type-check ✔ · test ✔ (348 passed, 1 deselected).
**dataviz validator** (implementation, 2026-12-02): real/deepfake `#2a78d6,#eb6834` all PASS; violet PASS.

| ID | Result | Short evidence |
|---|---|---|
| Q1 | Passed | JupyterLab in the browser pane (fresh clone, kernel `Python 3 (ipykernel)` from the clone's `.venv`, no other kernelspec): Restart + Run All, 14 code cells, 0 errors, 4 charts, Part B skipped with its message; repeated headless on `af60bab`. Review note: after a kernel restart, Settings, Setup, then Part B (3 cells), then A1 and A2 ran without error (execution order [1]-[7]). |
| Q2 | Passed | Live CV 77.7 ± 3.6 / 77.2 ± 5.4 / 80.5 ± 12.1 / 78.1 ± 4.9 / 85.2 ± 2.3 and confusion matrix 110/37/29/120 equal `reports/results/report.md`; both "reproduced live" assertions, largest difference 0.0. |
| Q3 | Passed after fix | ux-copy pass: re-run instruction named only Setup (QA finding 2), terms explained, privacy line scoped; fixed in `af60bab`. |
| Q4 | Passed | `RUN_SUBSET_STUDY = True`: all 511 subsets equal plan 003 `feature_subsets.csv` (rank, features, accuracy); Part A then took 103 s. |
| Q5 | Passed | FF++ `Deepfakes/006_002` on GPU: 50 % (Uncertain), `original/006`: 23 % (Leans real); recomputed features equal the feature-table rows exactly, so the probability equals the released model's on that video, i.e. what the app computes. App page (user upload, GPU, 2026-12-02): "50 % estimated chance that this is a deepfake", Uncertain, 310 of 310 frames usable, short-video note; equal to the notebook. |
| Q6 | Passed | `CUDA_VISIBLE_DEVICES=-1`: CPU notice in Part B, Part A 5-7 s, Part B 71 s total run. Desktop CPU, not a laptop (laptop timing is a user step). Same video gives 43 % on CPU vs 50 % on GPU (QA finding 3). |
| Q7 | Passed | `models/detector/` renamed: Setup stops with `SetupError: The detector files are not ready. models\detector\detector_v1.json missing; … Run: uv run python -m deepfake_detector.detector fetch`; nothing after Setup ran. |
| Q8 | Passed | Missing file: "No video file was found at VIDEO_PATH …"; damaged file with the real face model: the app's "We couldn't read this video …"; no path printed, notebook continues, 0 errors. |
| Q9 | Passed | `nbconvert` started in `notebooks/`: project folder found, 0 errors, Part A 7 s. |
| Q10 | Passed | Committed `.ipynb`: no outputs, execution counts or absolute paths (tests). JupyterLab autosave wrote outputs into the clone's tracked notebook; its checkpoint is ignored (`.gitignore:37`); `git restore` cleaned it. Nothing under `reports/`, `models/`, `data/` tracked. |
| Q11 | Passed after fix | Part B outputs held the PC's hostname (onnxruntime GPU-fallback print) and the `.venv` path with the user name (insightface FutureWarning) (QA finding 1). After `4cc8da5`: GPU and CPU runs hold no path, user name, hostname or warning; only `image/png` (6 charts), text and Markdown outputs; kernel console stderr holds no video path. |
| Q12 🔑 | Passed (user, 2026-12-02) | User ran the notebook in JupyterLab as a presenter (14 code cells executed; no cell source changed) and confirmed it is fine to present; the presenter will learn the content part by part. |
| Q13 | Passed (local render); GitHub and nbviewer rendering Needs manual verification | Copy rebuilt with `build_results.py` after the r3 fixes (522 kB, CPU). Sync tests pass (code and Markdown); a Markdown or code edit to the clean notebook makes them fail (checked). Outputs: 15 stdout, 9 HTML tables, 4 PNG, 3 Markdown; no stderr, error, timestamps or cell `execution` metadata; user name, hostname, home, COMPUTERNAME, project folder, drive paths, `site-packages`/`.venv`, warnings, localhost: none. Part B: only the two skip messages. Numbers equal Q2 (77.7 ± 3.6 … 85.2 ± 2.3, matrix 110/37/29/120), \"reproduced live\", 511 of 511. `nbconvert --to html` opened in the browser pane: results note on top, all 4 charts load. GitHub/nbviewer can only be checked after the user pushes to `main`. |
| Setup time (criterion 2) | Passed here; laptop Needs manual verification | 3.4-3.9 s warm, 7.7-8.2 s on a cold start (limit 10 s). |
| macOS (criterion 8) | Needs manual verification | No Mac available; includes reading Part B's output for native log lines (finding 4). |
| App upload comparison (Q5) | Passed (user, 2026-12-02) | App showed 50 % (Uncertain), 310 of 310 frames, 0 dropped; same as the notebook's Part B on the GPU. |

QA findings:

| # | Kind | Scenario | Symptom | Action | Re-review |
|---|---|---|---|---|---|
| 1 | Implementation bug (privacy, rule 5 / criterion 7) | Q11 | Part B output showed the computer's hostname (onnxruntime CUDA-fallback print) and the absolute `.venv` path incl. the user name (insightface FutureWarning) on every real-face run | Fixed in `4cc8da5`: model load with stdout captured and warnings ignored, analysis with warnings ignored; regression test `test_part_b_output_holds_no_library_messages` (failed before) | Yes: done in r2, Go to QA; r2 Low #1 carried |
| 2 | Implementation bug (criterion 1) | Q3 | Restart instruction said "Setup, then the part"; Settings defines `RUN_SUBSET_STUDY` and `VIDEO_PATH`, so A6 or Part B would raise NameError; some terms unexplained | Fixed in `af60bab` (Markdown only) | No |
| 3 | Outside this plan's scope (pipeline, for the planner) | Q6 | Same video: 43 % on CPU vs 50 % on GPU; ArcFace CPU/GPU float differences move the 9 features by at most 0.13 % relative, enough to cross tree splits for a borderline video. Affects the app and every Mac (CPU only) | Not fixed here; for a backlog item (e.g. a caveat or a documented tolerance) | Follows the new plan |
| 4 | Carried review r2 Low #1 (macOS/Linux only) | criterion 8 | On macOS and Linux ipykernel forwards native stdout/stderr (onnxruntime C++ logger, OpenCV/FFmpeg) into the cell output; the Python-level silencing in `4cc8da5` does not cover it. No native message with a path or hostname is known; on Windows these lines go to the kernel console (verified) | Carried; read Part B's output during the macOS manual check | Follows r2 |
| 5 | Review r3 Low #1 | Q13 | Setup's \"a GPU (CUDA) is offered\" line in the results copy describes the generating computer (onnxruntime lists providers from the installed package) | Fixed in `564a568`: the results note says so (r3 option c, one line; the clean notebook and presenter's guide unchanged) | No (Low, one line) |
| 6 | Review r3 Low #2 | Q13 | The sync check compared only code cells; Markdown could go stale | Fixed in `564a568`: test and build compare every cell's id, type and source | No (Low, one line each) |
