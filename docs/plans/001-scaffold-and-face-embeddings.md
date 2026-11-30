# Plan 001: Project scaffold and per-frame face embeddings

## Status

| Field | Value |
|---|---|
| **Status** | Ready for implementation |
| **References** | requirements R1, R2, R3, R13 (`docs/product/requirements.md`); ADR-001; contract `docs/engineering/feature-spec.md` §§1, 2, 4, 6 |
| **Prerequisites** | none |
| **Implementation commits** | (implementer) |
| **Review** | (link to `docs/reviews/001-scaffold-and-face-embeddings-r1.md`) |
| **E2E slot** | (implementer) |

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
7. The function `drop_reason()` in `src/deepfake_detector/filters.py` is left as `TODO(human)` for the user, with complete unit tests that fail until it is written (R13). QA starts only after the user has written it.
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
  - `filters.py` — `drop_reason(face) -> str | None` (**TODO(human)**) and thresholds as named constants from feature-spec §2.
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

- [ ] T1 Project scaffold and gate commands
- [ ] T2 `weights.py` with download, hash check and pinned constant; report hash as P1
- [ ] T3 `video.py` and its test
- [ ] T4 `faces.py` with provider selection and largest-face choice
- [ ] T5 `filters.py` constants + tests; leave `drop_reason()` as TODO(human) and tell the user
- [ ] T6 `cache.py` and its test
- [ ] T7 `extract.py` CLI with resume and summary
- [ ] T8 README "Setup and extraction"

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
| Q12 🔑 | Normal | user has written `drop_reason()` | `uv run pytest tests/test_filters.py` | all filter tests pass |

## Open questions

| # | Question (implementer) | Answer (planner with the user) |
|---|---|---|
| P1 | SHA-256 of buffalo_l.zip at first download: … | (planner records it in feature-spec §6) |

## QA results

**Commit tested:** …
**Automated gates:** lint ✔/✘ · type-check ✔/✘ · test ✔/✘ · build n.a.

| ID | Result | Short evidence |
|---|---|---|
| Q1 | Not run yet | |

QA findings:

| # | Kind | Scenario | Symptom | Action | Re-review |
|---|---|---|---|---|---|
