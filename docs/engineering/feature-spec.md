# Feature spec (contract)

Contract for the pipeline from video to feature vector to model. The implementer builds to this file and does not edit it; changes go through the planner. Any change that alters cached embeddings or feature values raises `SPEC_VERSION`.

- **SPEC_VERSION:** 1
- Method: Norman & Farid, WACV 2026 (`docs/papers/…`, Methods §§ Dataset, Biometrics, Feature Engineering, Classification). Models: ADR-001.

## 1. Video decoding

- Decode every frame in order with OpenCV (`cv2.VideoCapture`), BGR uint8, original resolution. No frame skipping, no resizing before detection (detector input size 640×640 is handled by InsightFace).
- Frame index `i` starts at 0. Record `total_frames` = number of frames actually decoded and `fps` from the container.

## 2. Frame filters

A frame is **kept** when all hold, otherwise **dropped** with the first failing reason, checked in this order:

| Order | Reason code | Rule |
|---|---|---|
| 1 | `no_face` | no face detected |
| 2 | `low_score` | detection score of the chosen face < `MIN_DET_SCORE` = 0.6 |
| 3 | `pose` | \|pitch\| > 25° or \|yaw\| > 20° or \|roll\| > 20° (InsightFace `face.pose` = [pitch, yaw, roll], degrees, from the pack's 3D 68-landmark model `1k3d68.onnx`, ADR-001) |

- The chosen face is the one with the **largest bounding-box area**.
- The detector runs at `det_size = (640, 640)` with InsightFace's own candidate threshold 0.5: a face scoring below 0.5 is never returned, so such a frame counts as `no_face`; `low_score` therefore covers scores in [0.5, 0.6) (plan 001 P3).
- Occlusion filtering: not applied in SPEC_VERSION 1 (ADR-001 deviation 2).
- `MIN_VALID_FRAMES` = 50. A video with fewer kept frames gets no feature vector (R5).

## 3. Similarity and features

Given kept embeddings E (N × 512, float32, each row L2-normalised to length 1, tolerance |‖e‖ − 1| < 1e-4):

1. S = E · Eᵀ; take the strict upper triangle (k = 1): N(N−1)/2 values s, float64. No self-pairs, no duplicates.
2. The feature vector, **in this order**:

| # | Name | Definition (s as float64, population statistics) |
|---|---|---|
| 0 | `mean` | mean(s) |
| 1 | `variance` | var(s), ddof = 0 |
| 2 | `skewness` | `scipy.stats.skew(s, bias=True)` |
| 3 | `kurtosis` | `scipy.stats.kurtosis(s, fisher=True, bias=True)` (excess kurtosis) |
| 4 | `p25` | `numpy.percentile(s, 25)`, method "linear" |
| 5 | `p50` | `numpy.percentile(s, 50)`, method "linear" |
| 6 | `p75` | `numpy.percentile(s, 75)`, method "linear" |
| 7 | `var_mean_ratio` | variance / mean |
| 8 | `kurt_var_ratio` | kurtosis / variance |

- If variance == 0 or mean == 0, or any of the 9 computed values is not finite (NaN or ±inf, e.g. scipy's moments losing precision when the variance is tiny but not zero), the video gets no feature vector, reason `degenerate_distribution`. Rows with status `ok` therefore always hold 9 finite values. (Amended 2026-12-01, plan 002 review r1 finding 1; SPEC_VERSION unchanged: `ok` values and caches are unaffected.)
- The paper writes the similarity as cos⁻¹(v₁·v₂) but gives its range as [−1, 1]; this spec uses the dot product.

## 4. Embedding cache format

One file per video: `data/embeddings/<subset>/<video_stem>.npz` (gitignored), `<subset>` = `original` or `Deepfakes`.

| Key | dtype / shape | Content |
|---|---|---|
| `embeddings` | float32 (N, 512) | kept, unit-length embeddings in frame order |
| `frame_idx` | int32 (N,) | frame index of each kept embedding |
| `pose` | float32 (N, 3) | pitch, yaw, roll of kept frames |
| `det_score` | float32 (N,) | detection score of kept frames |
| `drop_counts` | int32 (3,) | dropped frames per reason, order `no_face, low_score, pose` |
| `total_frames` | int32 () | frames decoded |
| `fps` | float32 () | container fps |
| `spec_version` | int32 () | SPEC_VERSION used |
| `model_sha256` | str () | SHA-256 of `buffalo_l.zip` used (§6) |

A cache file is reused only if `spec_version` and `model_sha256` match the current values. Uploaded videos from the app (R12) are not cached unless the user saves them.

## 5. Model file format

Written by plan 003, read by the app (plan 004). Both files live in `models/detector/` (gitignored):

- `detector_v<SPEC_VERSION>.json`: the XGBoost booster saved with `Booster.save_model` (XGBoost JSON format). Output: P(deepfake) via the logistic objective (`binary:logistic`).
- `detector_v<SPEC_VERSION>.meta.json`: a JSON object with these keys:

| Key | Type | Content |
|---|---|---|
| `spec_version` | int | SPEC_VERSION the features were computed with |
| `feature_names` | list[str] | exactly the §3 order |
| `model_sha256` | str | buffalo_l SHA-256 (§6) the embeddings came from |
| `feature_table_sha256` | str | SHA-256 of the feature table file used for training |
| `xgboost_version` | str | version that wrote the booster |
| `params` | object | the XGBoost parameters used (plan 003) |
| `n_estimators` | int | number of trees in the saved booster |
| `n_train` | object | `{"original": int, "Deepfakes": int}` rows with status `ok` |
| `threshold` | float | 0.5; the app shows the probability, the threshold is only for reported metrics |
| `cv_summary` | object | mean and std of accuracy, precision, recall, F1, ROC AUC over the 5 outer folds |
| `trained_at` | str | ISO 8601 UTC timestamp |

A reader must refuse a model whose `spec_version`, `feature_names` or `model_sha256` differs from the running code's values.

## 6. Model weights

| Pack | Source | Size (bytes) | SHA-256 | Licence |
|---|---|---|---|---|
| buffalo_l | https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip | 288,621,354 | `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` (pinned at first download 2026-11-29, plan 001 P1) | non-commercial research only |

Weights are stored in `models/buffalo_l/` (gitignored). Code refuses to load weights whose archive hash differs from the value pinned in code, which must equal this table.

### 6.1 Detector release assets (added 2026-12-01, plan 006)

The trained detector (§5) and the training feature table (§7) are distributed as assets of the GitHub Release tagged `detector-v1` of `ZulfanAhmadi12/DeepFake-Detection-with-ArcFace`, so users can run the app without the dataset. They are never committed to git. Download URL pattern: `https://github.com/ZulfanAhmadi12/DeepFake-Detection-with-ArcFace/releases/download/detector-v1/<file>`.

| File | Saved to | Size (bytes) | SHA-256 |
|---|---|---|---|
| `detector_v1.json` | `models/detector/` | 45,191 | `7e6275e25a2257c65a1b060c8b10aa333114d0032e5f5a1dde122d7e3e6459dd` |
| `detector_v1.meta.json` | `models/detector/` | 1,420 | `b96187bc188aef539243792254527daefd3cdcd295b8ed38b00fc2128d1f7eac` |
| `features_v1.csv` | `data/features/` | 86,091 | `13d33a983ff0bdee57c70e38ab958247cc6a3a1a5c8a4e9cf12762dd3bc49281` (= the meta's `feature_table_sha256`) |

Licence: derived from FaceForensics++ (non-commercial research only) and InsightFace `buffalo_l` embeddings (non-commercial research only); the release notes and README state this. Code refuses a downloaded file whose SHA-256 differs from the value pinned in code, which must equal this table. A retrained model is a new release tag and a new table row, never a silent replacement.

## 7. Feature table format

One CSV for the whole dataset: `data/features/features_v<SPEC_VERSION>.csv` (gitignored), one row per manifest video (300 rows: both columns of every manifest row), in manifest order, original before fake. UTF-8, header row, `.` decimal, floats written with `repr` precision (no rounding).

| Column | Type | Content |
|---|---|---|
| `video_id` | str | file stem, e.g. `006` or `006_002` |
| `subset` | str | `original` or `Deepfakes` |
| `pair_id` | str | manifest `pair_id` (the target identity), e.g. `006` |
| `identities` | str | identity IDs present, `;`-separated: original → `006`; fake → `006;002` (target;source). Plan 003 groups folds on these |
| `label` | int | 0 = original, 1 = deepfake |
| `total_frames` | int | from the cache |
| `n_valid` | int | kept frames N |
| `n_pairs` | int | N(N−1)/2 |
| `status` | str | `ok`, `not_enough_frames` (N < MIN_VALID_FRAMES), `degenerate_distribution` (§3), `missing_cache` (no fresh cache file per §4) |
| `mean` … `kurt_var_ratio` | float | the 9 features in §3 order; empty when `status` ≠ `ok` |
| `spec_version` | int | SPEC_VERSION |
| `model_sha256` | str | from the cache |

Only rows with `status = ok` are used for training; the others are counted and reported.
