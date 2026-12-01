# Deepfakes App

A local deepfake **detector** reproducing Norman & Farid (WACV 2026): ArcFace identity similarity
across a video's frames → 9 distribution statistics → XGBoost. Detection only; everything runs on
this machine. Contract: `docs/engineering/feature-spec.md`. Plans: `docs/plans/`.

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
