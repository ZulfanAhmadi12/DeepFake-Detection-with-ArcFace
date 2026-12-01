# Plan 004: Streamlit detector app

## Status

| Field | Value |
|---|---|
| **Status** | QA passed (2026-12-01). Implementer Claude Opus 5.5, branch `claude/plan-004-streamlit-detector-app`, base develop `27789e1` |
| **References** | requirements R9, R10, R11, R12, R13; contract `docs/engineering/feature-spec.md` §§1–3, 5; ADR-001; Non-negotiable rules 1–5 (`.claude/workflow.md`) |
| **Prerequisites** | plan 003 at QA passed and merged into develop (done 2026-12-01); `models/detector/detector_v1.json` + `.meta.json` and `data/features/features_v1.csv` exist in the main checkout (rebuilt 2026-12-01, model byte-identical to plan 003 QA) |
| **Implementation commits** | `27789e1..` this branch's `docs(004): QA passed` commit: implementation `5261fe1` (feat(004)); review r1 fixes `0224dc8`; QA fixes `b63ea40` (reviewed in r3 as `3c4f56b` before rebase); QA pause `6f1f21e`; QA passed (r3 #9 test, bookkeeping) in the last commit |
| **Review** | [r1](../reviews/004-streamlit-detector-app-r1.md) Fix first (all fixed); [r2](../reviews/004-streamlit-detector-app-r2.md) Go to QA; [r3](../reviews/004-streamlit-detector-app-r3.md) Go to QA (QA finding 1 verified) |
| **E2E slot** | Released by plan 004 QA (2026-12-01) |

## Summary

A local Streamlit page where the user uploads one video and gets the deepfake probability from the plan 003 model, with honest caveats, an explanation (similarity histogram and the 9 feature values next to the training data), and an optional download of the numbers. The video is analysed on this machine and deleted as soon as the analysis ends.

## Concepts (for the user)

The app runs the same pipeline as training (frames → faces → ArcFace → pairwise similarity → 9 features) on one new video, then asks the saved XGBoost model for a probability. It never trains anything. Because the model learned from one face-swap method at one compression, the result is an estimate with known weak spots, and the page says so.

## Scope

- In: `app.py`; a reusable analysis function (video path → result) shared with extraction; result text and caveats; histogram and feature chart; results download; Streamlit config (local only, no telemetry, light theme, 200 MB upload); tests; README section "Using the app"; study-later list.
- Out: batch upload, saving videos/frames/embeddings (user decision 2026-12-01: results file only), retraining or changing the model, other generators, deployment beyond localhost, audio.

## Requirements and acceptance criteria

User decisions 2026-12-01: limit 200 MB and 6,000 decoded frames (longer videos refused); result shown as probability plus plain words; save = results file only; supporting skills `design:ux-copy`, `dataviz` (planner) and `developing-with-streamlit` (implementer) approved.

1. **Upload (R9).** One file, types `mp4`, `mov`, `avi`, `mkv`; upload limit 200 MB (`server.maxUploadSize = 200`). An "Analyse video" button starts the analysis; nothing runs on upload alone.
2. **Pipeline (R9; feature-spec §§1–3).** The upload is written to a file inside a `tempfile.TemporaryDirectory()`, decoded with `video.Video`, each frame goes through the same face model, `drop_reason()` and embedding code as extraction (one shared function, no copy), then `pairwise_similarities` and `compute_features`. Embeddings stay in memory; nothing is written to `data/` or the embedding cache.
3. **Frame limit.** Decoding stops and the video is refused as soon as frame 6,001 is decoded (`MAX_FRAMES = 6000`); the container's frame count is not trusted.
4. **Model (feature-spec §5).** The model is loaded once per server with `training.load_model()` (refusal paths unchanged) and cached with `st.cache_resource`, as is the face model (GPU when available, CPU fallback with the notice from `faces.describe_providers`). Probability = `predict_booster` on the 9 features.
5. **Progress (R9).** A progress bar and step text: "Reading video…", "Finding faces (frame N of M)…", "Comparing frames…", "Scoring…". Updates at most every 25 frames.
6. **Result (R10; rule 4).** Shown exactly as in § Copy: the probability as a whole percent, a plain-words lean from fixed bands (below 35 % "leans towards real", 35–65 % "uncertain", above 65 % "leans towards deepfake"; planner choice, constants in code), never the words FAKE or REAL alone. The bands apply to the shown whole percent (so a shown "35 %" is "uncertain"; P2). The bands are for wording only; the model's 0.5 threshold is not shown.
7. **Caveats (R10).** Always: the frame breakdown (decoded, kept, dropped per reason `no_face` / `low_score` / `pose`), video length in seconds, the training-data caveat with the training video count (sum of the meta's `n_train`) and the CV accuracy from its `cv_summary`, and "only the largest face per frame is analysed". When kept frames < 2,000: the short-video caveat with the paper's 500- and 4000-frame accuracies read from `train.PAPER_TABLE1` (move the constant to a shared module if needed, no copy). When more than half of the decoded frames are dropped: the dropped-frames warning. No number in caveats is typed by hand.
8. **Explanation (R11).** (a) Histogram of this video's pairwise similarities, (b) the 9 feature values next to the training distribution, (c) a table view of (b). Specs in § Charts.
9. **Errors.** Each case shows the § Copy error text and no result: unreadable file (`VideoError`), too long (criterion 3), fewer than 50 kept frames, `degenerate_distribution`, model or weights missing or refused. After any error the app is usable for the next upload.
10. **Temporary data (R12; rules 1, 5).** The temp directory is removed in a `finally` path after success, error and Stop, with the `VideoCapture` released first (Windows file lock). After the result is shown, the uploader is reset (new widget key) so Streamlit drops its in-memory copy. Frames, embeddings and similarities are not kept in `st.session_state`; only the result numbers and the histogram counts are.
11. **Download (R12).** A "Download results" button gives `deepfake-analysis.json` with: `p_deepfake`, `lean`, `frames` (decoded, kept, dropped per reason), `duration_s`, the 9 features by name, `model` (`spec_version`, `trained_at`, `model_sha256`), `app_version`. No file name, path, frames or embeddings. Nothing is written server-side.
12. **Local only (rules 1, 5).** `.streamlit/config.toml`: `server.address = "localhost"`, `server.headless = true`, `browser.gatherUsageStats = false`, `server.maxUploadSize = 200`, `theme.base = "light"`. The app makes no network requests at runtime; logs and error messages hold no file names, paths, frames or embeddings (exceptions are caught and shown with § Copy text; tracebacks are not shown in the UI: `client.showErrorDetails = "none"`, P1).
13. **Study later (R13):** the shared per-video analysis function and the result/lean function are named in the README's "Study later" list.

**Edge cases:** file with a wrong extension or not a video (unreadable error) · zero-byte file · video with no face at all · face only in profile (pose drops → too few frames) · exactly 50 kept frames (analysed) · exactly 6,000 frames (analysed) and 6,001 (refused) · two people on screen (largest face; caveat) · still image saved as video (degenerate) · Stop or browser closed mid-analysis (temp removed) · GPU unavailable (CPU fallback notice) · model or feature table missing (error / reference hidden). Draft/inactive items and access revocation: not applicable (single local user, no accounts).

## Copy

Written with `design:ux-copy`. Terms used consistently: "video", "frames", "usable frames" (kept), "estimate". Placeholders in braces are filled from code.

| Element | Text |
|---|---|
| Page title | Deepfake check |
| Intro | Upload a short video of one person talking. The app estimates how likely it is that the face was swapped, using the method of Norman & Farid (WACV 2026). |
| Privacy note (under uploader) | Your video stays on this computer. It's analysed here and deleted as soon as the analysis finishes. |
| Uploader label | Video file (MP4, MOV, AVI or MKV, up to 200 MB) |
| Button | Analyse video |
| Progress steps | Reading video… · Finding faces (frame {n} of {m})… · Comparing frames… · Scoring… |
| Result headline | {p} % estimated chance that this is a deepfake |
| Lean, < 35 % | Leans towards real. |
| Lean, 35–65 % | Uncertain. The video doesn't clearly match either real or deepfake videos the model learned from. |
| Lean, > 65 % | Leans towards deepfake. |
| Under the lean | This is an estimate, not a verdict. Read the notes below before relying on it. |
| Frames line | {kept} of {decoded} frames usable ({seconds} s of video). Dropped: {no_face} without a face, {low_score} unclear face, {pose} head turned too far. |
| Training caveat (always) | The model learned from {n_train} FaceForensics++ videos made with one face-swap method and one compression level. In testing it was right about {cv_accuracy} % of the time. Other face-swap tools, heavy compression or filters can make the estimate less reliable. |
| Largest-face caveat (always) | Only the largest face in each frame is analysed. |
| Short-video caveat (< 2,000 usable frames) | Short video: {kept} usable frames. The method is more reliable on longer videos; the paper reports {acc500} % accuracy at 500 frames and {acc4000} % at 4,000. |
| Dropped-frames warning (> 50 % dropped) | More than half of the frames couldn't be used, so the estimate rests on fewer frames than usual. |
| Explanation heading | Why this estimate |
| Histogram caption | How similar the face is to itself across every pair of usable frames. Real videos usually form one tight peak near the top; face swaps often add a lower tail or a second bump. |
| Feature chart caption | This video's 9 measurements (black diamond) compared with the training videos: real (blue) and deepfake (orange). |
| Download button | Download results |
| Download help | Saves the estimate, frame counts and the 9 measurements as a JSON file. No video or face data is included. |
| Error: unreadable | We couldn't read this video. The file may be damaged or in a format we can't open. Try an MP4 (H.264) file. |
| Error: too long | This video is too long to analyse. It has more than 6,000 frames (about 4 minutes at 25 fps). Trim it to a shorter clip and upload it again. |
| Error: too few frames | Not enough usable frames. We found {kept} frames with a clear, front-facing face; at least 50 are needed. Try a video where one face looks towards the camera. |
| Error: degenerate | We couldn't measure how the face changes, because the frames are almost identical (for example, a still image saved as a video). Try a real video recording. |
| Error: model missing | The detector model isn't set up yet. Run `uv run python -m deepfake_detector.train`, then reload this page. |
| Error: weights missing | The face model isn't downloaded yet. Run `uv run python -m deepfake_detector.weights fetch`, then reload this page. |
| Error: model refused | The saved detector doesn't match this version of the app. Run `uv run python -m deepfake_detector.train` again, then reload this page. |
| Notice: CPU | No GPU found, so the analysis runs on the processor and will take longer. |
| Reference hidden | Training comparison not shown: the training feature table is missing or doesn't match the model. |
| Histogram note (P3) | {n} frame pairs with a similarity below 0.4 are counted but not drawn. |
| Notice: temp copy not deleted (P4) | A temporary copy of your video couldn't be deleted. It will be removed the next time the app starts. |
| Error: face model failed to start (P4) | The face model couldn't start. Restart the app; if it keeps happening, run `uv run python -m deepfake_detector.weights verify`. |

## Charts

Specified with `dataviz`. Library: Altair via `st.altair_chart` (ships with Streamlit, no extra dependency), with per-mark tooltips; light theme only (criterion 12), because the blue/orange pair is validated for light mode and orange fails the dark-mode lightness band.

- **Colour check (recorded 2026-12-01, validator, light, surface `#fcfcfb`):** real `#2a78d6` + Deepfakes `#eb6834` pass all checks (CVD ΔE 24.7). Violet `#6250d6` next to blue fails (CVD ΔE 4.5, normal-vision ΔE 10.5), so violet is never shown with blue. "This video" is therefore drawn in primary ink (Streamlit text colour, near-black), identified by its label and shape, not by a series colour.
- **(a) Histogram:** single series, this video only, bars in violet `#6250d6` (no blue in this chart); x = similarity, fixed domain [0.4, 1.0] with bin width 0.01 as F1 (values below 0.4 counted in a caption note, not dropped); y = share of pairs (%); 2 px gaps between bars; no legend (single series, the title names it); tooltip: bin range and share.
- **(b) Feature chart:** 9 small multiples (3 × 3), one per feature, each with its own y-axis: training `ok` rows from `data/features/features_v1.csv` as jittered dots, real blue / Deepfakes orange, 2 px white ring, low opacity; this video as a black diamond (≥ 10 px) with a direct label "this video" in the first panel; legend above the grid (real, deepfake, this video). Tooltip on dots: subset and value; on the diamond: feature name and value. Shown only if the table's SHA-256 equals the meta's `feature_table_sha256`; otherwise the "Reference hidden" text. No video IDs in tooltips.
- **(c) Table view:** `st.dataframe` with feature, this video, training median (real), training median (deepfake).

## Contract changes

None. The app reads feature-spec §§3, 5, 7 as written.

## Design and affected files

- New dependency, named in the commit message with its reason: `streamlit` (the app UI; brings `altair`). Implementer reads the installed version's docs with `developing-with-streamlit` before writing the UI.
- `src/deepfake_detector/analyze.py` (new): `analyze_video(path, face_model, *, max_frames, on_progress) -> AnalysisResult` (pure apart from reading the file); reuses `video.Video`, `faces.FaceModel`, `filters.drop_reason`, `features`. Refactor `extract.extract_video` to call the same per-frame code so training and app cannot drift (extraction output must stay byte-identical: verify on 3 cached videos).
- `src/deepfake_detector/result.py` (new): `lean(p)`, caveat selection, the download payload; pure and unit-tested. Copy strings live in one module (`app_text.py`) exactly as § Copy.
- `app.py` (repo root, run with `uv run streamlit run app.py`): UI only; temp-file handling in one context manager.
- `.streamlit/config.toml` (new, committed): criterion 12.
- Tests: `analyze_video` on a synthetic video written with OpenCV in a temp dir and a stub face model (kept/dropped counts, frame limit 6,000/6,001, too few frames, degenerate); `lean` band edges (34.9, 35, 65, 65.1); caveat selection; download payload keys and absence of names/paths; temp directory removed after success and after an exception; `streamlit.testing.v1.AppTest` smoke test with the model and face model stubbed (result headline, caveats, error texts). No test uses real face videos.

## Risks

- Uploaded videos of real people are biometric data: everything stays local and temporary (criteria 10–12); the reviewer checks every path that could write or log them.
- Streamlit keeps uploads in memory and may cache; criterion 10 resets the widget and keeps no frames in session state.
- Probability bands are a wording choice, not a calibrated decision rule; the copy says "estimate".
- A 6,000-frame video gives about 18 million pairs (about 144 MB as float64): acceptable; the limit protects memory.

**Risk tier:** A — handles uploaded videos and face embeddings and adds a dependency, both listed in `.claude/workflow.md` § Risk tier A.

## Tasks

- [x] T1 `analyze.py` + shared per-frame code in `extract.py` + tests (extraction unchanged)
- [x] T2 `result.py` + `app_text.py` + tests
- [x] T3 `app.py` + `.streamlit/config.toml` + charts + AppTest smoke test
- [x] T4 README "Using the app" and "Study later"
- [x] T5 QA in the browser pane with dataset videos

## QA scenarios

Test videos: only FF++ C23 files from `data/ff-c23/` (config § Test data); never other videos of real people.

| ID | Group | Role / starting data | Steps | Expected result |
|---|---|---|---|---|
| Q1 | Normal | app running, model present | upload a real FF++ video (e.g. `original/006.mp4`), Analyse | progress steps shown; headline, lean, frames line, caveats, histogram, feature chart, table |
| Q2 | Normal | Q1 | independently run `analyze_video` + `predict_booster` in Python on the same file | same probability and features as the app; features equal the feature table row (same video) to 1e-12 |
| Q3 | Normal | app running | upload its Deepfakes pair (`Deepfakes/006_002.mp4`) | result shown; lean wording matches the band for the shown percent |
| Q4 | Normal | Q1 | Download results, open the JSON | keys per criterion 11; values match the screen; no file name or path |
| Q5 | Variant | Q1 | read every caveat and the short-video caveat values | numbers come from meta and `PAPER_TABLE1`; short-video caveat shown (< 2,000 frames) |
| Q6 | Variant | GPU hidden (`CUDA_VISIBLE_DEVICES=-1` or `--cpu` path) | analyse one video | CPU notice shown; same probability as Q1 |
| Q7 | Edge case | synthetic 6,001-frame video (made with OpenCV, no faces needed) | upload, Analyse | too-long error, no result; a 6,000-frame one passes the limit |
| Q8 | Edge case | a text file renamed `.mp4`; a zero-byte `.mp4` | upload each, Analyse | unreadable error each time; app usable afterwards |
| Q9 | Edge case | synthetic video without faces; `original/225.mp4` (< 50 kept frames) | analyse | too-few-frames error with the kept count |
| Q10 | Edge case | rename `models/detector/` temporarily | reload, analyse | model-missing error; restore folder |
| Q11 | Negative & security | during and after Q1, Q8 and a Stop mid-analysis | list the system temp dir and `data/` | no leftover temp file or folder; nothing new in `data/`, `models/`, `reports/` |
| Q12 | Negative & security | app running | `netstat` / resource monitor for the Streamlit process; check `.streamlit/config.toml` | listens on localhost only; no outbound connections; usage stats off |
| Q13 | Negative & security | after Q1–Q11 | read terminal logs, UI error texts, `git status --short` | no file names, paths, frames or embeddings in logs or UI errors; nothing under `data/`, `models/`, `reports/` tracked |
| Q14 🔑 | Normal | app running | user uploads a video of their choice from the dataset and reads the page | user confirms the result and caveats are clear and the page is usable for the coursework demo |

## Open questions

| # | Question (implementer) | Answer (planner with the user) |
|---|---|---|
| P1 | Review r1 finding 6a: `showErrorDetails = false` is deprecated and means "stacktrace" in Streamlit 1.67 | Use `"none"` (criterion 12 updated). User 2026-12-01. |
| P2 | Review r1 finding 6b: lean bands on raw p or on the shown percent? | On the shown whole percent, so the words always match the number on screen (criterion 6 updated; tests use shown-percent edges 34/35/65/66). User 2026-12-01. |
| P3 | Review r1 finding 6c: wording of the below-0.4 histogram note | The implementer's text, added to § Copy. User 2026-12-01. |
| P4 | Review r1 findings 2 and 3: new texts for a failed temp cleanup and a face model that fails to start | Added to § Copy as approved by the user 2026-12-01. Stale `deepfake-check-*` temp folders are deleted at app start, so the notice's promise holds. |

## QA results

**Commit tested:** `3c4f56b` (= `b63ea40` after rebasing onto develop `27789e1`, docs-only; Q1, Q3, Q10, Q11 and the feature chart re-checked on it); the final commit only extends one test (review r3 #9) and the docs.
**Automated gates:** lint ✔ · type-check ✔ (`mypy src`; also `src app.py`) · test ✔ (233 passed, 1 deselected, on the final commit) · build n.a.

Uploads in the built-in browser pane: it has no file picker, so a QA-only file server on `127.0.0.1:8600` (read-only, CORS for `localhost:8501`, stopped after QA) served `data/ff-c23/` and synthetic test files, and in-page JavaScript put each file into the uploader's `<input type=file>`; the upload then went through Streamlit's own frontend and `PUT /_stcore/upload_file`. Models and feature table: byte-identical copies of the main checkout's in this worktree (gitignored).

| ID | Result | Short evidence |
|---|---|---|
| Q1 | Passed | `original/006`: progress steps shown (GPU, no CPU notice); 23 %, "Leans towards real.", 296 of 310 frames, all caveats, histogram, 3×3 feature chart, table. |
| Q2 | Passed | Independent `analyze_video` + `predict_booster`: p 0.234929159283638 equal to the app's JSON; features equal to the app (max diff 0.0) and to the feature-table row (max diff 0.0). |
| Q3 | Passed | `Deepfakes/006_002`: 50 %, "Uncertain." (band of the shown percent); re-checked on the final code. |
| Q4 | Passed | JSON read in the page (download click intercepted, no file saved): exactly the criterion 11 keys; values match the screen; served as `deepfake-analysis.json`; upload name absent. |
| Q5 | Passed | 296 = meta `n_train` 147 + 149; 78 % = `cv_summary` 0.7773; 89.5 / 96.2 % = `PAPER_TABLE1` 500 / 4000 rows; short-video caveat shown (296 < 2,000). |
| Q6 | Passed | `CUDA_VISIBLE_DEVICES=-1`: CPU notice during and after the run; p 0.234929159283638, identical to Q1 (features differ at 1e-5, frames equal). |
| Q7 | Passed | Synthetic 6,001 frames: too-long error; 6,000 frames passes the limit (then too few frames: no faces). |
| Q8 | Passed | Text file renamed `.mp4` and zero-byte `.mp4`: unreadable error each; uploader empty and app usable afterwards. |
| Q9 | Passed | Synthetic no-face video: too few frames (0); `original/225`: too few frames (37). |
| Q10 | Passed | Worktree `models/detector/` hidden, fresh server: model-missing error; restored, a page reload (no restart) gives the result again. |
| Q11 | Passed | After QA finding 1 fix: working set 1,486 → 1,486 → 1,486 → 1,487 MB over two 97 MB analyses and two Stops (before the fix +92 MB per analysis); no `deepfake-check-*` left after success, errors or Stop; nothing new in `data/`, `models/`, `reports/`. P4 notice shown live with the temp video held open; the folder was removed at the next start. |
| Q12 | Passed | `config.toml` as criterion 12; server listens on 127.0.0.1:8501 only, other sockets are in-process loopback pairs, no UDP; browser network log: only `localhost:8501` and the QA file server on 127.0.0.1. |
| Q13 | Passed | Four server logs: no traceback, no upload name, no temp or dataset path (only InsightFace's FutureWarning and an onnxruntime start-up warning); UI errors are § Copy texts; `git ls-files data models reports` is empty. |
| Q14 🔑 | Passed (user-confirmed) | User uploaded a dataset video of their choice and confirmed: "Yes, usable" (2026-12-01). |

Also checked: keyboard Tab order reaches the uploader with a visible focus ring; light theme only (criterion 12); at 375 px width the text reflows (see QA finding 3).

QA findings:

| # | Kind | Scenario | Symptom | Action | Re-review |
|---|---|---|---|---|---|
| 1 | Implementation bug (tier A) | Q11 | Server memory grew by about the upload size per analysis: old runs' `UploadedFile` copies stayed reachable through the script's module globals, kept alive by `st.cache_resource` functions and the uploader `on_change` callback's widget metadata. | Fixed in `fix(004): QA`: uploader and Analyse button in `upload_and_analyse()`, the upload is a local closed in `finally`, no `on_change` callback; regression test `test_no_copy_of_the_upload_survives_analyses` (fails on `56c7417`), extended to unreadable uploads for review r3 #9. | Yes (tier A): r3 Go to QA |
| 2 | Implementation bug (UI, Low) | Q1 | Feature-chart legend showed "this video" as a faint dot, not the black diamond of the caption. | Fixed in `fix(004): QA`: colour and shape share one legend with opaque symbols; test checks the merged legend. | No |
| 3 | Low, carried | UI check | At 375 px width the 3×3 feature chart (fixed 180 px panels) is wider than the screen and clipped on the right. The plan targets a local desktop app. | Carried; candidate for a later polish plan. | — |
| 4 | Low, carried (review r2 #7) | — | An `OSError` while copying the upload to the temp folder shows Streamlit's generic error instead of a § Copy text. | Carried as decided by the lead. | — |
| 5 | Low, carried (review r2 #8) | — | `remove_stale_temp()` with two app servers at once could delete the other server's running analysis folder. | Carried; QA ran one server at a time. | — |
