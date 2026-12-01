# Deepfake Detection with ArcFace

A local deepfake **detector** for talking-head videos, reproducing the method of
M. Norman and H. Farid, *"Detecting Deepfake Talking Heads from Facial Biometric Anomalies"*,
WACV 2026. Detection only: the project never generates or edits faces, and everything runs on
your own machine. Built as a course project.

## How it works

The idea: in a real video, the face belongs to one person in every frame, so its identity stays
very consistent. A face-swap is rebuilt frame by frame, and small identity glitches change the
*shape* of that consistency.

```
video ─► frames ─► face per frame ─► ArcFace embedding ─► similarity of every ─► 9 statistics ─► XGBoost ─► P(deepfake)
         (OpenCV)  (detect, filter    (512 numbers,        pair of frames         (mean, variance,
                    head pose)         identity only)      (cosine)               skewness, kurtosis, …)
```

1. **Frames:** every frame is decoded with OpenCV.
2. **Faces:** InsightFace `buffalo_l` detects the largest face; frames with no face, a weak
   detection, or a head turned too far (|pitch| > 25°, |yaw| > 20°, |roll| > 20°) are dropped.
3. **Embeddings:** ArcFace turns each kept face into a 512-number identity vector.
4. **Similarity:** the cosine similarity of every pair of kept frames, N(N−1)/2 values.
5. **Features:** 9 statistics describe the distribution of those similarities.
6. **Decision:** an XGBoost classifier with the paper's settings outputs a probability.

## Results (FaceForensics++ C23, Deepfakes)

296 usable videos (147 real, 149 fake; median about 450 kept frames per clip), grouped 5-fold
cross-validation so that no person appears in both training and test data:

| Metric | This project (mean ± std over 5 folds) | Paper, FaceFusion, 500-frame clips |
|---|---|---|
| Accuracy | 77.7 ± 3.6 % | 89.5 % |
| F1 | 78.1 ± 4.9 % | 89.3 % |
| ROC AUC | 85.2 ± 2.3 % | — |

The learning curve is flat beyond about 140 training videos, so more videos of the same kind
would likely not close the gap. It more likely comes from the different generator, the C23
compression and the short clips (the paper reaches 96.2 % at 4000 frames). Full report:
`python -m deepfake_detector.train` writes `reports/results/report.md`.

## Status

- Done: face embeddings (plan 001), similarity features and figures (plan 002), grouped CV,
  final model and results report (plan 003).
- Done: a local Streamlit app that analyses an uploaded video and shows a probability with
  caveats (plan 004, QA passed); see "Using the app".
- Done: the app restyled per the design guide (plan 005, QA passed).

## Data, models and licences

- **No data or model weights are in this repository.** Videos, embeddings, features, results and
  weights live in gitignored folders (`data/`, `models/`, `reports/`).
- **Dataset:** [FaceForensics++](https://github.com/ondyari/FaceForensics) C23 (150 original +
  150 Deepfakes videos). It is licensed for non-commercial research only and may not be
  redistributed; get it yourself under its terms and list your pairs in
  `data/ff-c23/manifest.csv`.
- **Face model:** InsightFace `buffalo_l`, non-commercial research use only; downloaded by
  `weights fetch` and checked against a pinned SHA-256.
- Project documents: contract `docs/engineering/feature-spec.md`, plans `docs/plans/`, decisions
  `docs/status/adr/`.

## Setup and extraction

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 (uv installs it if missing).

```sh
uv sync
uv run python -m deepfake_detector.weights fetch
uv run python -m deepfake_detector.extract --manifest data/ff-c23/manifest.csv
```

- **Weights.** `weights fetch` downloads InsightFace `buffalo_l` (288.6 MB, non-commercial
  research licence) into `models/`, checks its SHA-256 against the value pinned in
  `src/deepfake_detector/weights.py` (feature-spec §6) and refuses to extract or load a file that
  differs. `weights verify` re-checks an existing download. This download is the project's only
  network access.
- **Extraction.** For every video in the manifest (paths relative to the manifest's folder), each
  frame is decoded, the largest face is detected, frames are dropped for `no_face`, `low_score` or
  `pose` (feature-spec §2), and the kept frames' unit-length ArcFace embeddings are written to
  `data/embeddings/<original|Deepfakes>/<id>.npz` (feature-spec §4). Options: `--cache-dir`,
  `--models-dir`, `--cpu`.
- **Resume.** Videos already cached with the same `SPEC_VERSION` and model hash are skipped, so an
  interrupted run (Ctrl+C) continues where it stopped. Files are written under a temporary name and
  renamed, so a half-written file is never reused.
- **GPU.** onnxruntime's CUDA provider is used when it can load; otherwise extraction falls back to
  CPU with a notice (`--cpu` forces CPU). No system CUDA install is needed: the CUDA 13 and cuDNN 9
  DLLs come from NVIDIA's pip wheels (`onnxruntime-gpu[cuda,cudnn]`, about 1.2 GB) and are loaded
  with `onnxruntime.preload_dlls()`. If PyPI is slow, the same files (same SHA-256 as `uv.lock`)
  are on `https://pypi.nvidia.com`; see `docs/status/LESSONS_LEARNED.md`.
- **Privacy.** `data/`, `models/` and `samples/` are gitignored. Output lists dataset video IDs and
  counts only; no frames or face crops are written to disk.

## Features and figures

```sh
uv run python -m deepfake_detector.featurize --manifest data/ff-c23/manifest.csv
uv run python -m deepfake_detector.figures
```

- **Features.** For each cached video, the kept embeddings E give the pairwise similarities
  s = upper triangle of E·Eᵀ (N(N−1)/2 values, no self-pairs) and the 9 statistics of
  feature-spec §3. `featurize` writes one row per manifest video to
  `data/features/features_v1.csv` (feature-spec §7) and prints the status counts and the median
  kept frames (`n_valid`) and decoded frames per subset. Videos with fewer than 50 kept frames get
  `not_enough_frames`, a zero variance or mean gives `degenerate_distribution`, and a missing,
  stale or invalid cache gives `missing_cache`; those rows have empty features. Options:
  `--cache-dir`, `--out`.
- **Figures.** `figures` reads the feature table and caches and writes PNGs (200 dpi) to
  `reports/figures/`, each with a `.csv` of the plotted values: F1 similarity histograms of two
  real/fake pairs in the style of the paper's Figure 2 (default: the two pairs with the largest
  fake-minus-real variance; `--pairs 006,025` picks others), F2 the 9 features per video, real vs.
  Deepfakes, F3 kept frames per video against the 50-frame minimum and the paper's ~2000-frame
  best-accuracy length. Options: `--features`, `--cache-dir`, `--out`, `--pairs`.
- **Privacy.** `data/` and `reports/` are gitignored. Figures and their CSVs hold aggregate
  statistics and dataset video IDs only, no faces or file paths.

## Training and results

```sh
uv run python -m deepfake_detector.train
```

- **What it does.** Reads `data/features/features_v1.csv`, keeps the rows with status `ok`
  (the others are counted in the report) and trains the paper's XGBoost classifier with its
  published settings (no tuning) on the 9 features. Takes about 1.5 minutes on CPU.
- **Grouped cross-validation.** Videos are grouped by the identities they show (`identities`
  column): an original, its fake and any video sharing a face with them, directly or through a
  chain, form one group. `StratifiedGroupKFold(5, shuffle, seed 42)` keeps each group inside one
  fold, so a score cannot come from recognising a person or a background. Early stopping uses a
  grouped ~20 % validation split of each training fold, never the test fold.
- **Final model.** Trained on all `ok` rows with the median best tree count from the folds and
  saved to `models/detector/detector_v1.json` plus `detector_v1.meta.json` (feature-spec §5).
  `training.load_model()` refuses a model whose `spec_version`, `feature_names` or
  `model_sha256` differs from the running code.
- **Studies.** A learning curve (20-100 % of each fold's training groups, 5 draws each) and all
  511 feature subsets (paper Table 3), both on the same folds.
- **Outputs.** `reports/results/` (fold assignment, per-fold and summary metrics, confusion
  matrix, out-of-fold predictions, learning-curve runs, `feature_subsets.csv`, `report.md`) and
  `reports/figures/` (F4 learning curve, F5 feature importance, each PNG with a CSV). The report's
  numbers are read back from those files; it compares them with the paper and lists the
  limitations. Options: `--features`, `--models-dir`, `--results-dir`, `--figures-dir`, `--quiet`.
  Two runs give the same folds, metrics, ranking and model file.
- **Privacy.** `models/` and `reports/` are gitignored. Outputs hold dataset video IDs and
  aggregate numbers only.

## Using the app

```sh
uv run streamlit run app.py
```

Then open http://localhost:8501. The app needs the face model (`weights fetch`) and the trained
detector (`train`); without them it shows the command to run. The training feature table
(`data/features/features_v1.csv`) is optional: without it, or if it is not the table the model
was trained on, the training comparison is hidden.

- **Upload and analyse.** One MP4, MOV, AVI or MKV file, up to 200 MB and 6,000 frames (about
  4 minutes at 25 fps); longer videos are refused. "Analyse video" runs the training pipeline on
  it (every frame, largest face, the same filters, ArcFace, pairwise similarity, 9 features) and
  asks the saved model for P(deepfake). It runs on the GPU when available, otherwise on the CPU
  with a notice.
- **Page layout** (design guide `docs/engineering/design-system.md`, plan 005). One page, top
  to bottom: the header with the method credit; "1. Choose a video" (privacy note, uploader,
  "Analyse video", which is disabled while an analysis runs); progress while running; "2.
  Result"; "Notes about this result"; "Why this estimate"; and a collapsed "About this method".
  Errors take the result's place. The theme is a calm light slate palette with no blue or orange
  in the page itself, so in the charts blue always means real training videos and orange
  deepfake ones. Fonts are Inter when installed, otherwise the system font; nothing is
  downloaded.
- **Result.** The probability as a whole percent with a plain-words lean (below 35 %: leans
  towards real; 35-65 %: uncertain; above 65 %: leans towards deepfake), never a bare
  "FAKE"/"REAL", and a neutral grey 0-100 % scale with the three zones labelled and a marker at
  the shown percent. "Notes about this result" lists frames used and dropped per reason and the
  video length, then warnings (short video, many dropped frames, a temporary copy that couldn't be
  deleted), then the standing caveats (what the model was trained on and its CV accuracy,
  largest face only). "Why this estimate" has three tabs: the similarity histogram (with its
  numbers in "Show the numbers"), the 9 measurements next to the training videos, and a table
  of them.
- **Download.** "Download results" saves `deepfake-analysis.json`: the probability, lean, frame
  counts, length, the 9 features and the model's version. No file name, path, frames or
  embeddings.
- **Privacy.** Everything runs on this computer. The upload is copied into a temporary folder
  that is deleted when the analysis ends (also after an error or Stop), the uploader is reset so
  Streamlit drops its copy, and nothing is written to `data/`, `models/` or `reports/`.
  `.streamlit/config.toml` keeps the server on localhost, turns usage statistics off and hides
  error details from the page.

## Development

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest            # fast tests, synthetic data only
uv run pytest -m slow    # also tests that load the face model (needs `weights fetch`)
```

## Study later

Key functions the user studies later (R13, changed 2026-11-30); the implementer writes them:

- `drop_reason()` in `src/deepfake_detector/filters.py`: the frame filters (feature-spec §2).
- `pairwise_similarities()` in `src/deepfake_detector/features.py`: similarity matrix, upper
  triangle only.
- `compute_features()` in `src/deepfake_detector/features.py`: the 9 distribution statistics.
- `identity_groups()` in `src/deepfake_detector/grouping.py`: identity graph → groups
  (union-find), so no person is on both sides of a split.
- `cross_validate()` in `src/deepfake_detector/training.py`: the grouped 5-fold CV loop with
  early stopping on an inner split, and `fit_with_early_stopping()` that it calls.
- `analyze_video()` in `src/deepfake_detector/analyze.py`: one video → frame counts, the 9
  features and the similarity histogram, using `scan_frames()`, the per-frame loop that batch
  extraction shares, so training and app cannot drift.
- `lean()` and `caveats()` in `src/deepfake_detector/result.py`: how a probability becomes
  honest words and which caveats a result gets.
- `chart_theme()` in `src/deepfake_detector/app_charts.py`: the one Altair style every app chart
  goes through (font, grey axes and labels, light grid, no border), so the charts follow the
  design guide's tokens in one place (plan 005).
