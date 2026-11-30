# Plan 001: Project scaffold and per-frame face embeddings

## Status

| Field | Value |
|---|---|
| **Status** | QA passed (2026-11-30) — implementer: Claude (Opus), branch `claude/plan-001-scaffold-and-face-embeddings`, base `develop` @ 9640d13 |
| **References** | requirements R1, R2, R3, R13 (`docs/product/requirements.md`); ADR-001; contract `docs/engineering/feature-spec.md` §§1, 2, 4, 6 |
| **Prerequisites** | none |
| **Implementation commits** | `9640d13..HEAD` of the branch after the final rebase: 92ab232 scaffold + weights, ab70d8a pipeline, fc5d03b drop_reason, 52ff22b CUDA wheels, 100273b DLL preload, 70cade1 review r1 fixes (was 0f05846 before rebase); the rest are docs. Reviewed range r1: `bc95100..a12177c`. |
| **Review** | [r1](../reviews/001-scaffold-and-face-embeddings-r1.md): Go to QA; findings 1–8 fixed in 70cade1 |
| **E2E slot** | held 2026-11-30 for QA, released at QA passed |

## Summary

Create the Python project and the first pipeline stage: turn each FF++ video into a cache file of unit-length ArcFace embeddings for the frames that pass the face and head-pose filters. This is the only expensive step; plans 002–004 read the cache.

## Concepts (for the user)

Face detection finds a box and landmarks; head pose (pitch/yaw/roll) says how far the face is turned; frames turned too far give unreliable embeddings, so the paper drops them. ArcFace maps an aligned face crop to a 512-D vector whose direction encodes identity.

## Scope

- In: `pyproject.toml` (uv, Python 3.11) with the gate commands from `.claude/workflow.md` § Commands; package `src/deepfake_detector/`; weight download with SHA-256 check; video decoding; frame filters; embedding; cache read/write; batch extraction CLI over `data/ff-c23/manifest.csv`; unit tests; README section "Setup and extraction".
- Out: pairwise similarity and features (plan 002), training (003), Streamlit app (004), occlusion filter (ADR-001 deviation 2), any download of videos.

## Requirements and acceptance criteria

1. `uv sync` then `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src`, `uv run pytest` all pass on a fresh clone (workflow config § Commands).
2. `uv run python -m deepfake_detector.weights fetch` downloads buffalo_l from the ADR-001 source into `models/buffalo_l/`, computes SHA-256, and refuses to use an archive whose hash differs from the constant pinned in code (feature-spec §6). The first download's hash is reported under Open questions as P1 for the planner.
3. Frame decoding follows feature-spec §1; frame filters follow §2 exactly (order of reasons, largest face, thresholds) (R1).
4. Kept embeddings are L2-normalised float32 and cached in the format of feature-spec §4; a cache whose `spec_version` or `model_sha256` differs is recomputed, a matching one is skipped (R2).
5. `uv run python -m deepfake_detector.extract --manifest data/ff-c23/manifest.csv` processes all 300 videos, prints progress, continues past failures, and ends with counts: cached, skipped, failed (with IDs), and median kept-frame ratio (R3).
6. onnxruntime uses the CUDA provider when available and falls back to CPU with a one-line notice; the chosen provider is printed at start. On this machine (RTX 5070 Ti) the CUDA provider must actually load, using NVIDIA's CUDA 13 / cuDNN 9 pip wheels as project dependencies (no system CUDA install), per ADR-001 Amendment 1 (P2).
7. The function `drop_reason()` in `src/deepfake_detector/filters.py` passes all tests in `tests/test_filters.py`. Changed by the user 2026-11-30 (R13): the implementer writes it; it is on the user's "Study later" list.
8. Nothing listed in Non-negotiable rules 1, 2, 5 is violated: no network calls except the weight download, nothing under `data/`, `models/` or any video/npz/onnx committed, no face crops written to disk.

**Edge cases:** video with no face at all (all frames `no_face`, cache written with N = 0) · unreadable or corrupt video (listed as failed, run continues) · frame with several faces (largest chosen) · interrupted run (re-run resumes via cache skip) · weights missing or hash mismatch (clear error, no extraction) · no GPU / CUDA provider unavailable (CPU fallback). Draft/inactive items and access revocation: not applicable (single local user).

## Contract changes

- New: `docs/engineering/feature-spec.md` (SPEC_VERSION 1), `docs/product/requirements.md`, ADR-001 — written with this plan.
- After the first weight download the planner fills the SHA-256 in feature-spec §6 from P1, before review.

## Design and affected files

- `pyproject.toml`, `uv.lock`, `.python-version`; dev deps: ruff, mypy, pytest. Runtime deps per ADR-001 only (`scipy` and `xgboost` come with plans 002 and 003). Name each added dependency and its reason in the implementation commit message.
- `src/deepfake_detector/`:
  - `weights.py` — download, SHA-256 verify, unzip; pinned constant `BUFFALO_L_SHA256`.
  - `video.py` — frame iterator (feature-spec §1).
  - `faces.py` — InsightFace `FaceAnalysis` wrapper: provider selection, largest face, returns score, pose, normed embedding.
  - `filters.py` — `drop_reason(face) -> str | None` and thresholds as named constants from feature-spec §2.
  - `cache.py` — write/read/validate the `.npz` format (§4).
  - `extract.py` — CLI over the manifest.
- `tests/`: `test_filters.py` (synthetic faces/poses, every threshold boundary and reason order), `test_cache.py` (round-trip, version/sha mismatch → stale), `test_video.py` (a tiny synthetic video generated in a temp dir with OpenCV). Tests needing the face model are `@pytest.mark.slow` and skipped by default.
- Keep functions small and typed; no global state other than constants.

## Risks

- onnxruntime CUDA support for Blackwell (sm_120) may require a recent `onnxruntime-gpu` with CUDA 12.8+/cuDNN 9; if it fails, ship CPU fallback and record the finding in LESSONS_LEARNED.md.
- 300 videos ≈ 150k frames; on CPU this may take hours. The extractor must be resumable.
- Biometric data: embeddings are personal data; they stay in gitignored `data/embeddings/`.

**Risk tier:** A — adds dependencies and the GPU stack, downloads model weights, and produces face embeddings (biometric data), all listed in `.claude/workflow.md` § Risk tier A.

## Tasks

- [x] T1 Project scaffold and gate commands
- [x] T2 `weights.py` with download, hash check and pinned constant; report hash as P1
- [x] T3 `video.py` and its test
- [x] T4 `faces.py` with provider selection and largest-face choice
- [x] T5 `filters.py` constants + tests + `drop_reason()` (implementer writes it, R13 as changed 2026-11-30)
- [x] T6 `cache.py` and its test
- [x] T7 `extract.py` CLI with resume and summary
- [x] T8 README "Setup and extraction"

## QA scenarios

| ID | Group | Role / starting data | Steps | Expected result |
|---|---|---|---|---|
| Q1 | Normal | weights fetched, manifest present | run extract on the full manifest | 300 cache files, summary printed, failures (if any) listed by ID |
| Q2 | Normal | Q1 done | open 2 cache files (one original, one fake) in Python | keys/dtypes as feature-spec §4, rows unit length, `frame_idx` increasing |
| Q3 | Normal | Q1 done | re-run extract | all 300 skipped, finishes in seconds |
| Q4 | Variant | CUDA unavailable (set `CUDA_VISIBLE_DEVICES=-1`) | extract 1 pair to a temp cache dir | CPU provider notice, same embeddings within 1e-3 cosine of the GPU run |
| Q5 | Variant | cache of one video with `spec_version` changed to 0 | re-run extract | that video recomputed, others skipped |
| Q6 | Edge case | synthetic video with no face (generated) | extract it | cache with N = 0 and all frames `no_face` |
| Q7 | Edge case | truncated/corrupt mp4 copy in a temp dir | extract a manifest containing it | listed as failed, run continues |
| Q8 | Edge case | interrupt Q1 midway (Ctrl+C), re-run | — | resumes; no partial/corrupt cache file is reused |
| Q9 | Negative & security | weights archive altered by one byte | run extract | refuses with hash-mismatch error, no extraction |
| Q10 | Negative & security | after Q1 | `git status --short`, `git ls-files` | no files under data/, models/, no .npz/.onnx/.mp4 tracked |
| Q11 | Negative & security | after Q1 | search the run log | no network calls besides the weight URL; no face images written anywhere |
| Q12 | Normal | `drop_reason()` written | `uv run pytest tests/test_filters.py` | all filter tests pass |

## Open questions

| # | Question (implementer) | Answer (planner with the user) |
|---|---|---|
| P1 | SHA-256 of buffalo_l.zip at first download (2026-11-29, 288,621,354 bytes, matches ADR-001 size): `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f`. Pinned as `BUFFALO_L_SHA256` in `src/deepfake_detector/weights.py`. | Recorded in feature-spec §6 (80ffe37d…ca2f), develop e0152d3. |
| P2 | GPU: `onnxruntime-gpu` 1.32 lists the CUDA provider but cannot load it (`cublasLt64_13.dll` missing; no CUDA toolkit installed). Extraction runs on CPU at ~150 ms/frame (~6 h for 300 videos). Enabling the GPU needs either a CUDA 13 + cuDNN 9 install by the user or new pip dependencies (`nvidia-cublas`, `nvidia-cuda-runtime`, `nvidia-cudnn` for CUDA 13), which this plan does not name. Accept CPU for plan 001, or plan the GPU stack separately? **Implementer follow-up 2026-11-30:** `onnxruntime-gpu[cuda,cudnn]` 1.32 with 7 NVIDIA wheels (see commit) loads `CUDAExecutionProvider` for detection, pose and ArcFace; `faces.py` calls `onnxruntime.preload_dlls()` first. Q4 re-run on pair 006: identical kept frames, min cosine GPU vs CPU 0.999981 (max 1−cos 1.9e-5 < 1e-3), max pose difference 0.28°. Speed on an idle GPU (re-measured 2026-11-30 after the user closed a game that had skewed the first run): 18.7 ms/frame end to end (006_002: 310 frames in 5.8 s; per model det 8.3, pose 4.4, ArcFace 4.7 ms, decode 1.4 ms) vs CPU 164 ms/frame (50.9 s), about 8.8× faster; ~150k frames ≈ 47 min. | User 2026-11-30: "I would like to use GPU instead if it can fasten the app development until it is usable". GPU enabled in plan 001 via NVIDIA CUDA 13 / cuDNN 9 pip wheels (AC 6 amended, ADR-001 Amendment 1); CPU fallback stays. |
| P3 | Dependency versions differ from what ADR-001 implies: PyPI resolved `insightface` 2.1 (ADR context was 0.7.x). Its `FaceAnalysis` loads the same buffalo_l files from a local directory without network access, but defaults to multi-scale detection; the code passes `det_size=(640, 640)` explicitly (feature-spec §1). `insightface` also requires CPU `onnxruntime` and GUI `opencv-python`, which would shadow `onnxruntime-gpu` and `opencv-python-headless`; `pyproject.toml` excludes them with `[tool.uv] override-dependencies`. Detector candidate threshold is InsightFace's default 0.5, so faces scoring below 0.5 count as `no_face`, not `low_score`. Confirm, or record in ADR-001. | Accepted as implemented; recorded in ADR-001 Amendment 1 and feature-spec §2 (faces < 0.5 count as `no_face`). |

## QA results

**Commit tested:** code as of 70cade1 (c17182b before the final rebase; later commits are docs only). Gates re-run on the final commit.
**Automated gates:** lint ✔ · format ✔ · type-check ✔ · test ✔ (64 passed; -m slow 1 passed) · build n.a.

| ID | Result | Short evidence |
|---|---|---|
| Q1 | Passed | Full manifest on GPU (all three sessions CUDAExecutionProvider): `Done: cached 292, skipped 8, failed 0; median kept-frame ratio 100.0%` (8 skipped = cached before the Q8 kill). 300 files, 154,058 frames, drops no_face 9 / low_score 153 / pose 8,022; ~64 min compute incl. other QA jobs running alongside. |
| Q2 | Passed | All 300 files pass `cache.read()` validation; keys/dtypes as §4 (e.g. original/006: embeddings float32 (296, 512), model_sha256 <U64); max \|‖e‖−1\| 8.9e-9; frame_idx strictly increasing; spec_version 1 and pinned model hash in every file. |
| Q3 | Passed | Re-run: `cached 0, skipped 300, failed 0` in 2.8 s wall time. |
| Q4 | Passed | Idle GPU (3 %, 28 W, no other GPU app): pair 006 GPU vs `--cpu`: identical kept frames, min cosine 0.999981 (< 1e-3 apart). Speed GPU 21 ms/frame (006_002: 310 frames in 6.5 s) vs CPU 146 ms/frame (45.3 s). With `CUDA_VISIBLE_DEVICES=-1`: onnxruntime EP-error banner, then `Notice: CUDA provider unavailable, falling back to CPU (slower).`, provider CPU, run completes. |
| Q5 | Passed | spec_version of original/006 set to 0: re-run printed only `original/006: kept 296/310` and `cached 1, skipped 299`; file back to spec_version 1. |
| Q6 | Passed | Generated 60-frame mp4 with a moving disc: cache written with N = 0, drop_counts [60, 0, 0]. |
| Q7 | Passed | Copies of original/006.mp4 cut at 50 % (start removed) and at 60 % (end removed) both listed FAILED (VideoError), run continued. The file keeps `moov` at the end (offset 860274 of 864749), so both cuts lose it and neither decodes partly; copies deleted afterwards. |
| Q8 | Passed | Run 1 hard-killed (Stop-Process, harsher than Ctrl+C) during video 9: 8 .npz, no .tmp left. Run 2 printed `skipped (cached)` for exactly those 8 and redid video 9. |
| Q9 | Passed | Copy of models/ with one byte flipped in buffalo_l.zip: `hash mismatch`, nothing extracted. Copy with an extra `a_extra.onnx` in buffalo_l/ (review note, finding 2): `holds .onnx files not in the archive`, nothing extracted. |
| Q10 | Passed | `git status --short` clean in worktree and main checkout; `git ls-files` has 0 paths under data/, models/, samples/ and 0 .npz/.onnx/.mp4; data/embeddings ignored by .gitignore:7. |
| Q11 | Passed | Extraction process sampled 6× over 60 s with Get-NetTCPConnection / Get-NetUDPEndpoint: 0 sockets. No .jpg/.png/.bmp created in the project during the run. Log lines hold only subset/ID, counts and times. |
| Q12 | Passed | `uv run pytest tests/test_filters.py`: 17 passed (drop_reason() written by the implementer, R13 as changed). |
| AC1 | Passed | Fresh `git clone` of the branch in a scratch folder: `uv sync --locked` completed; ruff, format, mypy, pytest (64) clean; CUDA provider available. The 7 nvidia-* wheels were installed from SHA-256-verified local copies (LESSONS_LEARNED procedure) because PyPI is throttled on this connection. |

QA findings:

| # | Kind | Scenario | Symptom | Action | Re-review |
|---|---|---|---|---|---|
| — | none | — | No scenario failed. Observations: (a) 4 videos keep < 50 frames (original/225, original/826, original/854, Deepfakes/854_747); plan 002 reports them under R5. (b) On CPU fallback onnxruntime prints its own multi-line EP-error banner before the project notice; cosmetic, not changed. | — | no |
