# Review 001-r1: Project scaffold and per-frame face embeddings

| Field | Value |
|---|---|
| **Plan** | [`001-scaffold-and-face-embeddings`](../plans/001-scaffold-and-face-embeddings.md) |
| **Commits reviewed** | `bc95100..a12177c` (branch `claude/plan-001-scaffold-and-face-embeddings`, tip `a12177c`; 5 commits: d9c086d, 5f17e75, f78f1f7, dba3e7b, a12177c). Includes the GPU commits, at the lead's request, so no separate GPU round is needed. |
| **Date** | 2026-11-30 |
| **Role** | Reviewer (Opus). Independence: this session neither wrote nor planned this code. The implementer session's worktree was not changed; its `.venv` was used read-only to run the gates once, against this session's own checkout. |
| **Risk tier** | A: dependencies and GPU stack, weight download, biometric embeddings |
| **Verdict** | **Go to QA**. No Critical or High findings. Findings 1–2 (Medium) should be fixed before QA Q1, or explicitly carried; 3–8 (Low) may be carried. |

## Summary

The implementation matches plan 001 and the contracts closely:

- Frame decoding follows feature-spec §1.
- The filters follow §2, with the correct order, inclusive limits and largest-face choice. Detection runs at 640×640, which I confirmed in InsightFace 2.1's `SCRFD.prepare`/`_resolve_input_sizes`.
- The cache follows §4: atomic write, staleness checked by `spec_version` + `model_sha256`, and N = 0 supported.
- Weights are pinned to §6's SHA-256.
- The GPU stack matches ADR-001 Amendment 1.

The main risks:

- The weight check does not cover everything InsightFace actually loads from the pack folder (finding 2).
- The extraction loop catches only some exception types, so one bad video could stop a full run (finding 1).

## Findings

| # | Severity | File:line | Problem | Rule / requirement | Suggested fix | Status |
|---|---|---|---|---|---|---|
| 1 | Medium | `src/deepfake_detector/extract.py:131` | `run()` catches only `VideoError, OSError, ValueError, RuntimeError`. `cv2.error` (checked: it is not a subclass of any of these) and `AssertionError` from InsightFace alignment (`norm_crop`) or landmark code would escape `analyse()` and end the whole batch with a traceback. Because the run resumes from the cache, a re-run would stop at the same video every time, so the batch can never finish. | AC 5 / R3 ("continues past failures"); Edge case "unreadable or corrupt video" | Catch `Exception` per video (`KeyboardInterrupt` still propagates). Print only the exception type and the video ID. Add a test with an analyser that raises a non-listed exception. | Fixed in 70cade1 (0f05846 before rebase) |
| 2 | Medium | `src/deepfake_detector/weights.py:79-89`, `src/deepfake_detector/faces.py:88` | `verify()` only checks that the archive's `.onnx` members exist unchanged in `models/buffalo_l/`. InsightFace 2.1 `FaceAnalysis(name=<dir>)` loads `sorted(glob("*.onnx"))` and keeps the **first** model per task. With a package manifest file present, it switches to a different loader. An extra `.onnx` in that folder (for example one copied from another InsightFace pack) that sorts before `det_10g.onnx` or `w600k_r50.onnx` becomes the detector or recognizer. `verify()` still passes, and every cache is still stamped with `BUFFALO_L_SHA256` even though another model produced it. | feature-spec §6 ("refuses to load weights whose archive hash differs"); config Risk tier A (weights) | In `verify()`, require the folder's `*.onnx` set to equal the archive member set exactly, and reject any manifest file. Alternatively, build the three models from the verified file paths (`model_zoo.get_model(path, providers=…)`) instead of passing the folder. Add a test for an extra `.onnx` file. | Fixed in 70cade1 (0f05846 before rebase) |
| 3 | Low | `src/deepfake_detector/cache.py:117-122` | `is_fresh()` catches `OSError, ValueError, KeyError`. A truncated `.npz` raises `zipfile.BadZipFile` (checked: it subclasses only `Exception`), which also escapes `run()` at `extract.py:121`. Atomic writes make this unlikely, but it can still happen after a disk-full error or a bad manual copy. | AC 5; Edge case "interrupted run" | Also catch `zipfile.BadZipFile` in `is_fresh` (treat the file as stale), and in the `suppress` at `extract.py:123`. | Fixed in 70cade1 (0f05846 before rebase) |
| 4 | Low | `src/deepfake_detector/faces.py:93-95` | The reported provider and `cuda_fallback` come from the **detection** session only. The landmark and ArcFace sessions can fall back to CPU on their own, and the CLI would still print `CUDAExecutionProvider`. | AC 6 (chosen provider printed; fallback notice) | Collect `session.get_providers()[0]` for all three models. Set `cuda_fallback` if any of them is not CUDA, and print one provider per model if they differ. | Fixed in 70cade1 (0f05846 before rebase) |
| 5 | Low | `src/deepfake_detector/faces.py:88` | If `pack_dir` is not a directory, InsightFace's `FaceAnalysis` falls back to `ensure_available()`. That downloads a zip from the model zoo **without a hash check** and calls `extractall`. Today this is unreachable because `extract.main` calls `verify()` first, but `FaceModel` itself has no guard. | Non-negotiable 1 (only network access is the weight download); feature-spec §6 | In `FaceModel.__init__`, raise unless `pack_dir.is_dir()`, or call `weights.verify()` there. | Fixed in 70cade1 (0f05846 before rebase) |
| 6 | Low | `src/deepfake_detector/extract.py:68` | The subset comes from `rel.parent.name` and is never validated. A row `../006.mp4` gives subset `..`, so the target is `<cache-dir>/../006.npz`, outside `--cache-dir` (checked). A bare `006.mp4` gives an empty subset. This contradicts the code comment and the new LESSONS_LEARNED entry. | feature-spec §4 (`<subset>` = `original` or `Deepfakes`) | Reject rows whose subset is not in `{"original", "Deepfakes"}`: fail them or raise on read. The `v.avi` test in `test_extract.py` then needs a subset folder. | Fixed in 70cade1 (0f05846 before rebase) |
| 7 | Low | `src/deepfake_detector/weights.py:92-103` | If the download fails, `buffalo_l.zip.part` stays in `models/`. It holds no biometric data, but it is a leftover temp file. | Non-negotiable 1 (temp files deleted), applied loosely | Wrap the download in `try/finally: partial.unlink(missing_ok=True)` on failure. | Fixed in 70cade1 (0f05846 before rebase) |
| 8 | Low | `README.md:48-49`, `tests/test_filters.py:3`, `docs/plans/001-scaffold-and-face-embeddings.md:10,12` | Stale text: the README and the test docstring say the user writes `drop_reason()` and that `test_filters.py` fails until then. The plan's E2E slot row says QA "waits for the user's `drop_reason()`". After R13 changed, none of this is true. The plan's **Implementation commits** says `59e6ead..HEAD`, which is a planning commit and a moving tip; the actual range is `bc95100..a12177c`. | R13 (as changed 2026-11-30); workflow rule 5 | Update all four places. Record the fixed SHA range. Changing the docstring is not editing a fixture, and the assertions stay unchanged. | Fixed in 70cade1 (0f05846 before rebase) |

## Previous round findings

None (round 1).

## Checked and found correct

- **Filters:** `drop_reason()` checks `no_face`, then `low_score` (< 0.6), then `pose` (|pitch| > 25, |yaw| > 20, |roll| > 20), with limits inclusive. `face.pose` order is [pitch, yaw, roll], per InsightFace `landmark.py`. Faces below 0.5 count as `no_face`, per P3 and feature-spec §2.
- **Embeddings and cache:**
  - Embeddings are normalised in float64 and stored as float32. Zero vectors are rejected.
  - `validate()` checks dtypes, shapes, unit length (< 1e-4), strictly increasing `frame_idx`, and `kept + drops == total_frames`.
  - Both `np.load` calls use `allow_pickle=False`.
- **Weights:**
  - Archive SHA-256 is checked before extraction and again before every extraction run.
  - Zip members are flattened to their base name, so no zip slip.
  - The only network call in the project is `weights._download` to the pinned URL.
- **Dependencies and lock:**
  - Every package in `uv.lock` comes from the PyPI registry with sha256 hashes.
  - The `sys_platform == 'never'` overrides drop `onnxruntime` and `opencv-python`.
  - The 7 NVIDIA wheels are named with reasons in commit `dba3e7b`, as ADR-001 Amendment 1 requires.
  - Transitive packages that `insightface` 2.1 pulls in (`onnx`, `requests`, `scikit-image`, `scipy`, `tqdm`) are not used by project code.
- **Committed files and logs:**
  - `.gitignore` covers `data/`, `models/`, `samples/`, `*.npz`, `*.onnx` and video types. No such files are tracked.
  - Progress output shows only `subset/stem` IDs and counts.
  - `VideoError` messages contain no paths.
- **Tests:** synthetic data only. No skipped tests other than the one `slow` marker. `test_filters.py` assertions are unchanged since 5f17e75.

## Notes for QA

- **Gates run by this reviewer** at `a12177c`, using the implementer's `.venv` read-only with `PYTHONPATH=src`:
  - `ruff check`: pass.
  - `ruff format --check`: pass (27 files).
  - `mypy src`: pass (7 files).
  - `pytest`: 52 passed, 1 deselected (slow).
  - The slow test was not run by the reviewer (no `models/` in the review worktree). The implementer's claim: `pytest -m slow` 1 passed.
- **AC 1 (fresh clone):** **not verified**. A clean detached worktree at `a12177c` ran `uv sync --locked`: it resolved and built the project, but started downloading `nvidia-cudnn-cu13`, `nvidia-cublas` and `nvidia-cufft` (about 950 MB). Those wheels were **not** in the uv cache, because the implementer installed them with `uv pip install --offline` (LESSONS_LEARNED). The reviewer stopped the sync. QA must run `uv sync` on a fresh clone or the main checkout, using the lessons-learned wheel procedure if PyPI is slow, before claiming AC 1.
- **Q1:** run the full manifest before carrying finding 1. If any video stops the run with a traceback, that is finding 1 and blocks QA passed.
- **Q4 / AC 6:** besides the printed provider, confirm that all three sessions use CUDA (finding 4). Re-measure ms/frame on an idle GPU (`nvidia-smi` shows no other load), as the implementer noted.
- **Q7:** an FF++ mp4 truncated **after** the `moov` atom may still decode part of the file and be cached as a success with fewer frames. Use both a truncated-at-start and a truncated-at-end copy, and record which one counts as failed.
- **Q9:** also try an extra `.onnx` file in `models/buffalo_l/` (finding 2). Until it is fixed, expect it to be accepted.
- **Main checkout:** `models/` exists only in the implementer worktree. QA in the main checkout needs `weights fetch` (or a copy) and the NVIDIA wheels, which are in the uv cache per the lead.
