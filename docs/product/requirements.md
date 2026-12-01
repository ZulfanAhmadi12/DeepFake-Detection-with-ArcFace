# Requirements — Deepfakes App

## Problem statement (agreed with the user 2026-11-29)

- **Who:** a student doing a coursework project on deepfake detection, and the people they demo the app to.
- **Now:** Norman & Farid (WACV 2026, `docs/papers/norman-farid-2026-deepfake-biometric-anomalies.md`) claim that the distribution of pairwise ArcFace identity similarity across a video's frames, summarised by 9 statistics and classified with XGBoost, separates real talking-head videos from deepfakes with about 95% accuracy. A local dataset of 150 real FaceForensics++ C23 videos and their 150 paired Deepfakes fakes exists in `data/ff-c23/`. Nothing is implemented, and the claim is untested on this data, whose clips (292–1,489 frames) are shorter than the paper's best case.
- **Outcome:** (1) a reproducible pipeline that turns each video into the paper's 9-D feature vector, trains XGBoost with a pair- and identity-aware split and reports accuracy, precision, recall and F1 next to the paper's numbers; (2) a local Streamlit app that takes an uploaded video and shows a deepfake probability, the similarity histogram, the 9 features and caveats. Detection only, everything local, and the user writes key functions as part of learning.

## Requirements

### Pipeline

- **R1 Frame embeddings.** For every video, each decoded frame is run through face detection, head-pose estimation and ArcFace; frames that fail the filters in `docs/engineering/feature-spec.md` §2 are dropped with a reason; kept frames yield a unit-length 512-D embedding. Model choice: ADR-001.
- **R2 Embedding cache.** Per-video results are stored in the cache format of feature-spec §4 so later steps never re-run the face models. Re-running skips videos already cached with the same spec version and model checksum.
- **R3 Batch extraction.** A command extracts embeddings for every video in `data/ff-c23/manifest.csv` (both columns), reports progress, and continues past a failing video, listing failures at the end.
- **R4 Features.** From a video's kept embeddings, compute the N(N−1)/2 pairwise similarities and the 9 features exactly as in feature-spec §3, in that order.
- **R5 Minimum frames.** A video with fewer valid frames than feature-spec §2 `MIN_VALID_FRAMES` gets no feature vector and is reported as "not enough valid frames", never scored.

### Training and evaluation

- **R6 Grouped 5-fold cross-validation.** Videos are grouped so that an original, its fake, and any video sharing a source or target identity land in the same fold (connected components over identity IDs). Each video is tested exactly once. Metrics: accuracy, precision, recall, F1 (deepfake = positive), mean ± std over folds, plus a pooled confusion matrix.
- **R7 Comparison to the paper.** The results report states video-length statistics of the dataset and puts the metrics next to the paper's closest rows (Table 1 rows by frame count), noting that FF++ C23 videos are shorter and use a different face-swap generator.
- **R8 Final model.** After CV, one model is trained on all 300 videos and saved in the model format of feature-spec §5, with feature importance.

### App

- **R9 Upload and analyse.** The user uploads a video file in the Streamlit app; the app runs R1 → R4 → model and shows progress.
- **R10 Honest result.** The app shows the deepfake probability with caveats: valid vs. dropped frames (by reason), video length, a warning below 2000 frames that accuracy is lower (paper Table 1), and that compression or a generator unlike the training data reduce reliability. Never a bare "FAKE"/"REAL".
- **R11 Explanation.** The app shows the similarity histogram and the 9 feature values.
- **R12 Local and temporary.** Uploaded videos, frames and embeddings stay on the machine and are deleted after the analysis unless the user presses an explicit save action (Non-negotiable rules 1, 5).
- **R14 Design guide (user 2026-12-01).** The app's layout, colours, type, components, feedback and accessibility follow `docs/engineering/design-system.md` (ADR-002).
- **R15 Install on other computers (user 2026-12-01).** Another user can clone the repository from GitHub and run the app on Windows 10/11 (x64, NVIDIA GPU optional) or macOS (CPU only) by following the README.
- **R16 Pretrained detector download (user 2026-12-01).** The trained detector and training feature table are published as GitHub Release assets with pinned SHA-256 (feature-spec §6.1), so running the app needs no dataset; retraining stays documented.
- **R17 Presentation notebook (user 2026-12-01).** A Jupyter notebook lets a classmate show a professor how the detector works and how it was trained and evaluated, on the classmate's own Windows or macOS computer, without the dataset (it uses the released feature table and model); no face images are shown.

### Learning

- **R13 Study list (changed by the user 2026-11-30).** The user will learn the code after the app is finished, so implementers write all code, including the functions earlier marked for the user; no plan waits for user-written code. Each plan instead names one or two key functions under "Study later" for the user's walkthrough at the end.

## Notes

- Non-negotiable rule 5 (no file paths in logs) applies to uploaded user videos. Dataset video IDs such as `006` or `006_002` may appear in batch logs and reports.
- The paper's similarity is written `cos⁻¹(v₁·v₂)` but described as ranging from −1 to 1; this project uses the plain dot product of unit vectors (feature-spec §3).
