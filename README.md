# Deepfake Detection with ArcFace

A local deepfake **detector** for talking-head videos, reproducing the method of
M. Norman and H. Farid, *"Detecting Deepfake Talking Heads from Facial Biometric Anomalies"*,
WACV 2026. Detection only: the project never generates or edits faces, and everything runs on
your own machine. Built as a course project.

## Install and run

You don't need the dataset or any training: a ready-trained detector is downloaded from this
project's [GitHub Release `detector-v1`](https://github.com/ZulfanAhmadi12/DeepFake-Detection-with-ArcFace/releases/tag/detector-v1),
and every file is checked against a fixed SHA-256 before it is used.

**Works on:**

- **Windows 10 or 11** (64-bit). An NVIDIA graphics card is optional: it makes the analysis
  faster, and without one the app runs on the CPU.
- **Macs with Apple silicon** (M1 or newer) on **macOS 15 Sequoia or later**. The app runs on
  the CPU. Not yet tested on a real Mac: the Mac install was checked by resolving every package
  for macOS on Apple silicon (all available as ready-built packages), not by running it.
- **Not supported:** Intel Macs (the face-model runtime, onnxruntime 1.32, publishes no package
  for them) and macOS 14 or older (the OpenCV package needs macOS 15). On Linux the Windows
  commands work in a terminal, but this is untested.

**You need:** an internet connection for the setup only (the app itself works offline), and free
disk space: about **3.5 GB on Windows** (measured: 2.7 GB of packages, most of it NVIDIA GPU
libraries, plus 0.6 GB face model) or about **1.2 GB on a Mac** (estimate: no GPU libraries).
The first setup downloads about 2 GB on Windows (0.5 GB on a Mac) and usually takes 10-30
minutes, depending on your connection.

### Windows

Every command below goes into **PowerShell** (Start menu → type `PowerShell` → open it). Paste
one block at a time and press Enter.

1. **Install uv**, the tool that installs Python and the packages for this project:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Then **close PowerShell and open it again**, so it finds `uv`.

2. **Get the code.** With Git (install it once with `winget install --id Git.Git -e`, then
   reopen PowerShell):

   ```powershell
   git clone https://github.com/ZulfanAhmadi12/DeepFake-Detection-with-ArcFace.git
   ```

   ```powershell
   cd DeepFake-Detection-with-ArcFace
   ```

   Without Git: on the GitHub page click **Code → Download ZIP**, unzip it, and `cd` into the
   unzipped folder, for example `cd "$HOME\Downloads\DeepFake-Detection-with-ArcFace-main"`.

3. **Install Python and the packages** (about 1.7 GB download). If it is interrupted, run it
   again: packages that finished downloading are kept, so it skips them (a package that was cut
   off halfway starts again from the beginning):

   ```powershell
   uv sync
   ```

4. **Download the face model** (InsightFace `buffalo_l`, 289 MB, checked against its SHA-256):

   ```powershell
   uv run python -m deepfake_detector.weights fetch
   ```

5. **Download the trained detector** (three small files, checked against their SHA-256):

   ```powershell
   uv run python -m deepfake_detector.detector fetch
   ```

6. **Start the app:**

   ```powershell
   uv run streamlit run app.py
   ```

   Your browser opens the app; if not, open http://localhost:8501. To stop it, press
   **Ctrl+C** in PowerShell.

**Next time** only step 6 is needed: open PowerShell, `cd` into the project folder, and run
`uv run streamlit run app.py`.

**GPU:** with an NVIDIA card and a current NVIDIA driver, the app uses the GPU by itself; you do
not install CUDA (the CUDA libraries come with the packages). Without one, or if the GPU can't be
used, it runs on the CPU and says so on the page; the result is the same, only slower.

### macOS (Apple silicon)

Every command below goes into **Terminal** (press ⌘ Space, type `Terminal`, press Enter). Paste
one block at a time and press Enter.

1. **Install Homebrew** if you don't have it yet (check with `brew --version`). It asks for your
   Mac password; at the end it prints "Next steps" with two or three commands: run those too.

   ```zsh
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```

2. **Install the OpenMP library** that XGBoost (the classifier) needs on a Mac; its Mac
   package does not include it:

   ```zsh
   brew install libomp
   ```

3. **Install uv**, the tool that installs Python and the packages for this project:

   ```zsh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Then **open a new Terminal window**, so it finds `uv`.

4. **Get the code.** The first time you run `git`, macOS offers to install the "Command Line
   Tools"; accept and run the command again.

   ```zsh
   git clone https://github.com/ZulfanAhmadi12/DeepFake-Detection-with-ArcFace.git
   ```

   ```zsh
   cd DeepFake-Detection-with-ArcFace
   ```

   Without Git: on the GitHub page click **Code → Download ZIP**, unzip it, and `cd` into the
   unzipped folder, for example `cd ~/Downloads/DeepFake-Detection-with-ArcFace-main`.

5. **Install Python and the packages** (about 0.25 GB download):

   ```zsh
   uv sync
   ```

6. **Download the face model** (InsightFace `buffalo_l`, 289 MB, checked against its SHA-256):

   ```zsh
   uv run python -m deepfake_detector.weights fetch
   ```

7. **Download the trained detector** (three small files, checked against their SHA-256):

   ```zsh
   uv run python -m deepfake_detector.detector fetch
   ```

8. **Start the app:**

   ```zsh
   uv run streamlit run app.py
   ```

   Your browser opens the app; if not, open http://localhost:8501. To stop it, press
   **Control+C** in Terminal.

**Next time** only step 8 is needed: open Terminal, `cd` into the project folder, and run
`uv run streamlit run app.py`.

**Speed:** on a Mac the face model runs on the CPU, and the page shows a notice saying so. The
result is the same as on a GPU, but an analysis takes longer. On the Windows test machine the
CPU needed about 0.16 s per frame, so a one-minute video (1,500 frames) took about 4 minutes; Mac
speed has not been measured yet.

### Troubleshooting

- **`uv` (or `git`, `brew`) is not recognised / command not found:** close the terminal window
  and open a new one after installing it.
- **Port 8501 is already in use:** start on another port and open http://localhost:8502:
  `uv run streamlit run app.py --server.port 8502`
- **The app says the face model isn't downloaded:** run the `weights fetch` step.
- **The app says the detector model isn't set up yet:** run the `detector fetch` step. (The
  message also mentions `train`; that is only for retraining from the dataset, see below.)
- **The app says the saved detector doesn't match this version of the app:** run
  `uv run python -m deepfake_detector.detector fetch --force` to get the matching model (or
  retrain), then reload the page.
- **`detector fetch` says a file "exists but differs from the release":** you already have a
  different model there, for example one you trained yourself. It is not replaced. Move it
  away, or run `uv run python -m deepfake_detector.detector fetch --force` to replace it with the
  release version.
- **`detector fetch` says a file "does not match" or "the server sent a different file":** the
  download was damaged or is not the published model. Nothing was saved; run the command again.
  If it keeps happening, open an issue on GitHub.
- **`detector fetch` says it "could not download":** check your internet connection and that the
  release page it names opens in your browser, then run the command again. Files that were
  already downloaded and checked are kept.
- **`detector fetch` says it "could not write" a folder:** the problem is on your computer, not
  the internet: check that the project folder is not read-only and that the disk has free
  space, then run the command again.
- **`detector fetch` says the server "redirected somewhere this command does not follow":** the
  download was sent to a host outside GitHub or to plain `http`, and was refused. Nothing was
  saved; try again later, and open an issue on GitHub if it keeps happening.
- **`uv run python -m deepfake_detector.detector verify`** re-checks the three files at any time
  (`weights verify` does the same for the face model).
- **Mac: "XGBoost Library (libxgboost.dylib) could not be loaded":** run `brew install libomp`
  (step 2), then start the app again.
- **Windows: `uv sync` is very slow or stops:** most of the download is NVIDIA's GPU libraries
  (about 1.2 GB). Run `uv sync` again: packages that finished downloading are kept and skipped,
  but one that was cut off halfway starts again from zero. See
  `docs/status/LESSONS_LEARNED.md` ("Dependencies and GPU stack") for a faster workaround.

### Licences of the downloads

- **Face model** InsightFace `buffalo_l`: non-commercial research use only.
- **Trained detector** (`detector-v1` release): derived from FaceForensics++ videos and
  `buffalo_l` embeddings, so it is non-commercial research use only as well.

Use the app for learning and research, not commercially.

### Retrain from the dataset

The download above is the detector this repository trained. To reproduce it yourself, get
FaceForensics++ under its own terms (you must request access and accept them yourself; the
dataset is not distributed here), then follow "Setup and extraction", "Features and figures" and
"Training and results" below. `train` writes a new `models/detector/`; after that,
`detector fetch` refuses to overwrite your model unless you add `--force`.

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
2. **Faces:** InsightFace `buffalo_l` detects the largest face, and its 3D 68-landmark model
   (`1k3d68.onnx`) gives the head pose; frames with no face, a weak detection, or a head turned
   too far (|pitch| > 25°, |yaw| > 20°, |roll| > 20°) are dropped.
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

The learning curve is flat beyond about 140 training videos, so more videos of the same kind may
not help much. We did not test separately why we are below the paper: the dataset, generator,
amount of data, clip length, compression and face tools all differ (the paper reaches 96.2 % at
4000 frames). Every step explained: [How the detector works](docs/guides/how-the-detector-works.md).
Full report:
`python -m deepfake_detector.train` writes `reports/results/report.md`.

## Status

- Done: face embeddings (plan 001), similarity features and figures (plan 002), grouped CV,
  final model and results report (plan 003).
- Done: a local Streamlit app that analyses an uploaded video and shows a probability with
  caveats (plan 004, QA passed); see "Using the app".
- Done: the app restyled per the design guide (plan 005, QA passed).
- Done: install guide for Windows and macOS, macOS (Apple silicon) support and the
  pretrained detector download (plan 006, QA passed); see "Install and run".

## Data, models and licences

- **No data or model weights are in this repository.** Videos, embeddings, features, results and
  weights live in gitignored folders (`data/`, `models/`, `reports/`). The trained detector and
  its training feature table are published separately as the `detector-v1` GitHub Release
  (feature-spec §6.1) and installed with `detector fetch`.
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
  differs. `weights verify` re-checks an existing download. This download and `detector fetch`
  (see "Install and run") are the project's only network access; neither sends any of your data.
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
detector (`detector fetch`, or `train` if you retrain); without them it shows the command to
run. The training feature table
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

## Presentation notebook

`notebooks/deepfake_detection_walkthrough.ipynb` is a guided tour for presenting the project,
for example by a classmate to a professor, on their own Windows PC or Mac. It needs no dataset:
it starts from the published feature table, retrains and evaluates the detector live, and
checks that it gets exactly the published numbers (plan 007).
To prepare a talk, read the [presenter's guide](docs/guides/presentation-notebook-guide.md):
what each section shows, what to say, a running order and answers to likely questions.

1. Follow [Install and run](#install-and-run) up to and including the
   `detector fetch` step. `uv sync` also installs JupyterLab (a development package of this
   project). `weights fetch` is only needed for the optional live demo (Part B).
2. Start JupyterLab from the project folder. Windows (PowerShell):

   ```powershell
   uv run jupyter lab
   ```

   macOS (Terminal):

   ```sh
   uv run jupyter lab
   ```

   It opens in your browser. Open `notebooks/deepfake_detection_walkthrough.ipynb` and choose
   **Run → Run All Cells**.
3. **Run time:** Part A prints its own time; it took 7 s on the development PC and is usually
   under a minute. The notebook finds the project folder itself, so it also works when
   JupyterLab was started in `notebooks/`.

- **Setup cell.** Checks the model and feature table against their SHA-256 values
  (feature-spec §6.1) and stops with the fix command if they are missing or different.
- **Feature-combination study.** Set `RUN_SUBSET_STUDY = True` in the Settings cell to also
  test all 511 feature combinations (paper Table 3); it adds about 2-5 minutes (2¼ minutes on
  the development PC).
- **Part B, live demo.** Set `VIDEO_PATH` in the Settings cell to one video you are allowed to
  use (your own recording, or a FaceForensics++ file if you have the dataset), for example
  `"samples/my_talk.mp4"`. It shows the frame counts, the similarity histogram, the 9 features
  next to the training videos and the estimate with the app's wording and notes.
- **No face images.** The notebook never shows or saves a frame or a face, and never prints the
  video's path: frames are biometric data and the FaceForensics++ licence forbids sharing them.
  Please don't add a cell that displays frames.
- **Results on GitHub.** [`notebooks/deepfake_detection_walkthrough_results.ipynb`](https://github.com/ZulfanAhmadi12/DeepFake-Detection-with-ArcFace/blob/main/notebooks/deepfake_detection_walkthrough_results.ipynb)
  shows Part A already run (feature-combination study included, Part B skipped), so anyone
  can read the results without installing anything ([nbviewer](https://nbviewer.org/github/ZulfanAhmadi12/DeepFake-Detection-with-ArcFace/blob/main/notebooks/deepfake_detection_walkthrough_results.ipynb) if GitHub cannot
  display it). It is generated, not edited by hand: after changing the notebook, rebuild it
  (about 1-3 minutes, on the processor, needs `detector fetch`); the tests fail while it is
  out of date. Windows (PowerShell):

  ```powershell
  uv run python notebooks/build_results.py
  ```

  macOS (Terminal):

  ```sh
  uv run python notebooks/build_results.py
  ```

  It stops without writing if a cell fails or an output would show a path, user name or
  computer name.
- **A copy with your own results.** The notebook in git has no outputs. To keep an executed
  copy (in `reports/notebooks/`, gitignored):

  ```sh
  uv run jupyter nbconvert --to notebook --execute notebooks/deepfake_detection_walkthrough.ipynb --output-dir reports/notebooks
  ```

  JupyterLab saves the notebook automatically, with its results. Before committing, choose
  **Edit → Clear Outputs of All Cells** and save, or run
  `git restore notebooks/deepfake_detection_walkthrough.ipynb`. Its `.ipynb_checkpoints/`
  copies are gitignored.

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
- `fetch_asset()` in `src/deepfake_detector/detector.py`: download one release file to a
  temporary name, check its size and SHA-256 against the pinned values (feature-spec §6.1), and
  only then move it into place, so a wrong or half-downloaded file is never used (plan 006).
- `notebooks/deepfake_detection_walkthrough.ipynb`: the guided tour of the code. It calls the
  functions above in pipeline order (data, features, identity groups, cross-validation, final
  model, one live video), so it is a good map of where each step lives (plan 007).
- `chart_theme()` in `src/deepfake_detector/app_charts.py`: the one Altair style every app chart
  goes through (font, grey axes and labels, light grid, no border), so the charts follow the
  design guide's tokens in one place (plan 005).
