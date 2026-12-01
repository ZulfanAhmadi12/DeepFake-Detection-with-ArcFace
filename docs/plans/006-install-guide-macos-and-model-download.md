# Plan 006: Install guide for Windows and macOS, macOS support, pretrained detector download

## Status

| Field | Value |
|---|---|
| **Status** | QA passed |
| **References** | requirements R15, R16, R12; contract `docs/engineering/feature-spec.md` §§5, 6, 6.1; ADR-001 Amendment 1 (GPU stack); Non-negotiable rules 1, 2 |
| **Prerequisites** | plan 005 merged (develop `3083c24` or later) |
| **Implementation commits** | Implementer: Claude Code (Opus) on `claude/plan-006-install-guide-macos-and-model-download`, base develop `5d4a784` (rebased from `f3f781b`, then `720e515`); range `5d4a784..HEAD` of that branch: T1 `b9dacce`, T2 `d406697`, T3 `14de9c6`, review r1 fixes `a5d2704`, Open question 1 app texts = the last commit. Windows versions unchanged (`uv export` before/after differs in markers only). macOS verified by lock resolution only (no Mac): arm64 resolves from wheels with macOS ≥ 15 (opencv-python-headless 5.1 ships `macosx_15_0` only), 67 packages, CPU onnxruntime, no NVIDIA; Intel Macs not added (no onnxruntime 1.32 x86_64 wheel); xgboost needs `brew install libomp` (its wheel links `@rpath/libomp.dylib`, not bundled; xgboost's own load error names the fix, README covers it, no app code change). |
| **Review** | [r1](../reviews/006-install-guide-macos-and-model-download-r1.md): Go to QA; user chose to fix Low 1-3 first (2026-12-01): fixed in `a5d2704` |
| **E2E slot** | Held by plan 006 QA on 2026-12-01 (QA apps on localhost:8504/8505; 8501 not touched); released at QA passed |

## Summary

Make the app usable by someone who clones the repository: it installs on Windows (GPU optional) and macOS (CPU), a command downloads the pretrained detector and feature table from a GitHub Release with checksum checks, and the README gives step-by-step instructions for both systems. Today `uv sync` fails on macOS (no `onnxruntime-gpu` wheel there, CPU `onnxruntime` is excluded) and a fresh clone has no model.

## Concepts (for the user)

A lock file pins exact package versions per operating system. The GPU build of the face-model runtime exists only for Windows and Linux, so a Mac needs the ordinary CPU build: same model, same numbers within rounding, just slower. The trained detector is a small file; publishing it as a release download with a fixed SHA-256 lets anyone check they got exactly the model this report describes.

## Scope

- In: platform-conditional dependencies and lock file; `detector` download command with SHA-256 checks; release-asset helper for the user; README "Install and run" guide for Windows and macOS (plus "Retrain from the dataset" pointer); tests; status docs.
- Out: Apple CoreML/Metal acceleration, Linux-specific guide beyond a note, a packaged installer or Docker image, retraining, any change to features, model or app behaviour.

## Requirements and acceptance criteria

User decisions 2026-12-01: add macOS support through a plan; distribute the trained detector as a GitHub Release download.

1. **Dependencies (R15).** `pyproject.toml`: `onnxruntime-gpu[cuda,cudnn]` only where `sys_platform != 'darwin'`; on `sys_platform == 'darwin'` the CPU `onnxruntime` in the same 1.32 series. The `override-dependencies` entry for `onnxruntime` is changed so the CPU package resolves on macOS only and stays excluded elsewhere (it would shadow the GPU package). `required-environments` adds macOS on Apple silicon (`sys_platform == 'darwin' and platform_machine == 'arm64'`); Intel Macs are added only if every dependency publishes a cp311 wheel for them (implementer checks; the README states the result). `uv.lock` regenerated; Windows resolution unchanged except the lock metadata (verify package versions with a diff).
2. **Runtime (R15).** On macOS the face model runs on `CPUExecutionProvider` with the existing CPU notice; `preload_dlls` and CUDA code paths are skipped cleanly. No other code change in the pipeline.
3. **Detector download (R16; feature-spec §6.1).** `uv run python -m deepfake_detector.detector fetch` downloads the three §6.1 files from the `detector-v1` release to their target folders, writes each via a temp file, checks size and SHA-256 against constants equal to §6.1, and refuses (deleting the temp file) on mismatch; `detector verify` re-checks existing files. Network access only in this command and `weights fetch` (rule 1 unaffected: no user data is sent). Existing correct files are not re-downloaded.
4. **Release helper.** `uv run python -m deepfake_detector.detector package` copies the three local files into `dist/detector-v1/` (gitignored) after verifying their SHA-256, and prints the exact steps for the user to create the release in the GitHub web UI (tag `detector-v1`, the three files, release notes text with the licence statement from §6.1). The implementer never creates or publishes the release; the user does.
5. **README "Install and run" (R15).** A section near the top, for someone who has never used Python, with separate Windows and macOS steps: prerequisites (Git or ZIP download, uv install command per OS, macOS extras if needed such as `brew install libomp` for XGBoost — verify), `git clone`, `uv sync`, `weights fetch`, `detector fetch`, `uv run streamlit run app.py`, opening `http://localhost:8501`; expected first-run times and disk space (about 3 GB on Windows with the GPU packages, measured; macOS measured if possible, else estimated and labelled); GPU notes (NVIDIA driver needed for GPU, otherwise automatic CPU fallback); troubleshooting (port in use → `--server.port 8502`, `model missing`, checksum mismatch, slow PyPI); licences (FF++, buffalo_l: non-commercial research). Commands in fenced blocks per shell (PowerShell, zsh).
6. **Retrain path.** One short README subsection linking the existing "Setup and extraction", "Features and figures" and "Training and results" sections, stating the dataset must be obtained by the user under its own terms.
7. **No secrets, no data in git (rules 1, 2).** `dist/` is gitignored; nothing under `models/`, `data/`, `dist/` is committed.
8. **Study later (R13):** the download-and-verify function is added to the README's "Study later" list.

**Edge cases:** release not published yet (clear message naming the release page) · network down mid-download (temp file removed, rerun works) · wrong file served (checksum refusal) · files already present and correct (skipped) · present but different (refused with a message, not overwritten silently; `--force` re-downloads) · macOS without Homebrew libomp if XGBoost needs it (README step + clear import error message) · Windows without NVIDIA GPU (CPU fallback) · path with spaces. Draft/inactive items and access revocation: not applicable.

## Contract changes

- feature-spec §6.1 "Detector release assets" added with this plan (2026-12-01): tag, URL pattern, three files with sizes and SHA-256.
- Requirements R15, R16 added.

## Design and affected files

- `pyproject.toml`, `uv.lock`: criterion 1. Named in the commit message with reasons (dependency change, tier A).
- `src/deepfake_detector/detector.py` (new): `fetch`, `verify`, `package` subcommands; reuse the download/verify helpers of `weights.py` (move shared code to one helper, no copy).
- `src/deepfake_detector/faces.py`: only if needed for criterion 2.
- `.gitignore`: `dist/`.
- `README.md`: criteria 5, 6, 8.
- Tests: checksum pass/refuse, temp-file cleanup on failure, skip when present, refuse when different, `--force`, package refuses a local file with a wrong hash; network mocked. Platform markers: a test that parses `pyproject.toml` and asserts the darwin/non-darwin split.

## Risks

- No Mac is available here: macOS install is verified by lock resolution (`uv lock`, and `uv pip compile --python-platform aarch64-apple-darwin` or `uv sync --dry-run` equivalent) and by code review, not by running the app on a Mac. The plan records this under "Needs manual verification" until someone runs it on a Mac.
- Distributing a model derived from FaceForensics++ data: research-only terms are stated in the release notes and README (user decision).
- Changing the lock file could shift Windows package versions: criterion 1 requires a version diff.

**Risk tier:** A — changes dependencies and the GPU stack and adds a model download, listed in `.claude/workflow.md` § Risk tier A.

## Tasks

- [x] T1 platform-conditional dependencies + lock + tests
- [x] T2 `detector.py` fetch/verify/package + tests
- [x] T3 README install guide (Windows, macOS), retrain pointer, licences, study later
- [x] T4 QA: fresh-clone install on Windows; macOS resolution check (Q1-Q13 passed; real-Mac run stays under Needs manual verification)

## QA scenarios

| ID | Group | Role / starting data | Steps | Expected result |
|---|---|---|---|---|
| Q1 | Normal | fresh clone of the branch into a new folder (Windows) | follow the README Windows steps up to `detector fetch` with the release replaced by a local test server serving the three files | install succeeds; files land in place; checksums verified |
| Q2 | Normal | Q1 | `uv run streamlit run app.py`, analyse `original/006.mp4` | same probability as on develop (23 %) |
| Q3 | Normal | develop checkout | `uv lock --check` / version diff of Windows packages | Windows package versions unchanged |
| Q4 | Variant | lock file | resolve for macOS arm64 (`uv pip compile` / dry run with `--python-platform`) | resolves with CPU `onnxruntime`, no `onnxruntime-gpu`, no CUDA wheels |
| Q5 | Variant | `CUDA_VISIBLE_DEVICES=-1` on Windows | analyse a video | CPU notice, same probability (stands in for the macOS CPU path) |
| Q6 | Edge case | test server serves a corrupted file | `detector fetch` | refused, temp file removed, nothing left in target folder |
| Q7 | Edge case | files already present and correct | `detector fetch` | skipped, message says verified |
| Q8 | Edge case | server down | `detector fetch` | clear message with the release page URL; rerun works later |
| Q9 | Edge case | `detector package` with local model | run | `dist/detector-v1/` with 3 files; printed steps match §6.1 |
| Q10 | Negative & security | after QA | `git status`, `git ls-files` | nothing under `models/`, `data/`, `dist/` tracked |
| Q11 | Negative & security | code read + network log during Q2 | check | network only during `weights fetch` / `detector fetch`; none while analysing |
| Q12 🔑 | Normal | README rendered on the branch | user reads the Windows and macOS steps | user confirms they are clear enough for a classmate to follow |
| Q13 🔑 | Normal | user publishes the `detector-v1` release with the packaged files | `detector fetch` against the real GitHub URL in a fresh folder | downloads and verifies; app runs |

## Open questions

| # | Question (implementer) | Answer (planner with the user) |
|---|---|---|
| 1 | The app's "model missing" message (`app_text.py`, plan 004 copy) tells the user to run `train`, which needs the dataset; for someone following the new README, `detector fetch` is the right step. App copy is out of scope here (no app behaviour change), so the README troubleshooting explains it. Should a later plan change that message to name `detector fetch` first? Not blocking. | User 2026-12-01: yes, in plan 006; texts as given by the lead (model missing, model refused). |

## QA results

**Commit tested:** `9dce742` (branch rebased on develop `5d4a784`); later commits change QA docs only. Gates re-run on the final commit before QA passed.
**Automated gates:** lint ✔ (`ruff check`, `ruff format --check`) · type-check ✔ (`mypy src`) · test ✔ (336 passed, 1 deselected; `-m slow` 1 passed) · build n.a.
**Environment:** fresh `git clone --branch` of this branch into a scratch folder whose path has a space (`…/qa006/fresh clone`), outside the repository. The release was replaced by `python -m http.server` on 127.0.0.1:8765 serving the `detector package` output (good), 8766 (one byte flipped, same size) and 8767 (oversized file). QA apps ran from the clone on localhost:8504 (GPU) and 8505 (`CUDA_VISIBLE_DEVICES=-1`). Uploads went through Streamlit's own uploader from a QA-only read-only server on 127.0.0.1:8600 that served one whitelisted file (`original/006.mp4`) and logged nothing. All QA servers were stopped afterwards; no `deepfake-check-*` temp folder was left. Proposed skills (`superpowers:verification-before-completion`, `design:ux-copy`) were not approved in this session; the same checks were done by hand.

| ID | Result | Short evidence |
|---|---|---|
| Q1 | Passed | Fresh clone: `uv sync` 7 s from the warm uv cache (first-time download not measured), installs `onnxruntime-gpu` 1.32.0 with CUDA; `weights fetch` verified and extracted (archive copied in beforehand to avoid a second 289 MB download; hash still checked); `detector fetch --base-url http://127.0.0.1:8765` made 3 GETs, all "downloaded, verified", files in `models/detector/` and `data/features/`, no `*.download*` left. |
| Q2 | Passed | App from the clone (GPU): `original/006.mp4` → 23 %, "Leans towards real", 296 of 310 frames, same as develop; no CPU notice; training comparison shown, so the fetched `features_v1.csv` matched the model. |
| Q3 | Passed | `uv export` name==version of develop's lock vs the branch's: 80 = 80, identical; Windows `uv pip compile --only-binary :all:` sets identical (76 packages); `uv lock --check` passes. |
| Q4 | Passed | `MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile --python-platform aarch64-apple-darwin --only-binary :all:` on the locked set: 67 packages, `onnxruntime==1.32.0`, no `onnxruntime-gpu`, `nvidia-*` or CUDA. |
| Q5 | Passed | `CUDA_VISIBLE_DEVICES=-1` (8505): CPU notice shown, same 23 % and 296/310 frames; about 65 s for 310 frames. |
| Q6 | Passed | Same-size file with one byte flipped: "does not match feature-spec section 6.1 (SHA-256 …)", exit 1, no file left in the target folders (only the empty `models/detector/`); oversized file: "the server sent a different file", exit 1, nothing left. |
| Q7 | Passed | Rerun in the clone: three "already present, verified", no new request on the server log. |
| Q8 | Passed | Server down (127.0.0.1:8799): "could not download … check your internet connection … release page URL", exit 1, no files; rerun against a running server downloaded and verified all three. Default URL against real GitHub before the release exists: HTTP 404 with the same message and the release page. |
| Q9 | Passed | `detector package` in the clone: `dist/detector-v1/` with 3 files whose sizes and SHA-256 equal §6.1; printed steps say it uploads nothing; the release-notes table equals §6.1 and states the non-commercial licence. |
| Q10 | Passed | Clone and worktree: `git ls-files models data dist` empty; `git check-ignore` matches `dist/`, `models/`, `data/`; clone `git status` clean. |
| Q11 | Passed | Browser log during Q2: only localhost:8504 and the QA upload server; the app process had only loopback connections mid-analysis; in code only `download.py` opens URLs (used by `weights fetch` / `detector fetch`); app logs hold no video name or path. |
| Q12 🔑 | Passed | User-confirmed 2026-12-01: "Yes the README's install and run is clear enough" (relayed by the lead) and "Q12 confirmed" (typed in the QA session). |
| Q13 🔑 | Passed | The user published release `detector-v1` (user: "done", relayed by the lead 2026-12-01; target `3083c24`). In a new fresh clone, `detector fetch` with the default URL followed GitHub's real redirect through the host allow-list (review r1 #1) and verified all three files (SHA-256 equal §6.1, no temp files); the app from that clone gave 23 %, 296 of 310 frames, training comparison shown. |
| Extra (Open question 1) | Passed | With `models/detector` moved aside and a fresh server, analysing shows the new text: `detector fetch` first, `train` as the alternative, both as code. Restored afterwards. |

QA findings: none. Notes (not findings): the README's Windows first-run time (10-30 min) and download sizes stay estimates, because `uv sync` ran from a warm uv cache here; the real-Mac run stays on the shared Needs manual verification list.

| # | Kind | Scenario | Symptom | Action | Re-review |
|---|---|---|---|---|---|
