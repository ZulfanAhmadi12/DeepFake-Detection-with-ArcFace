# Plan 002: Pairwise similarity, the 9 features, and report figures

## Status

| Field | Value |
|---|---|
| **Status** | QA passed |
| **References** | requirements R4, R5, R7 (dataset length statistics), R13; contract `docs/engineering/feature-spec.md` §§2 (`MIN_VALID_FRAMES`), 3, 4, 7 |
| **Prerequisites** | plan 001 at QA passed **and merged into develop** (cache format, `cache.py`, the 300 cache files in `data/embeddings/`) |
| **Implementation commits** | Branch `claude/plan-002-similarity-features-and-figures`: implementation `a8e29df..3322bef` (rebased from the reviewed `2238348`, same content), then the review r1 fix commit directly on top (`fix(002): review r1 findings 1-5`) |
| **Review** | [r1](../reviews/002-similarity-features-and-figures-r1.md): Go to QA; findings 1–5 fixed |
| **E2E slot** | released 2026-12-01 |

## Summary

Turn each cached video into the paper's 9-D feature vector and write the dataset feature table that plan 003 trains on. Also produce report figures in the style of the paper's Figure 2, so the user can see and describe how real and Deepfakes similarity distributions differ on FF++ C23.

## Concepts (for the user)

The pairwise similarities of one video form a distribution. Mean and variance give its position and width; skewness (lopsidedness) and kurtosis (tails vs. shoulders), the percentiles and the two ratios describe its shape. A face-swap typically adds a low-similarity tail or a second bump.

## Scope

- In: `features.py` (pairwise similarities, 9 features, status reasons); `featurize` CLI over the manifest and cache producing the feature table (feature-spec §7); `figures` CLI producing PNG report figures F1–F3; unit tests; README section "Features and figures"; `reports/` added to `.gitignore`.
- Out: training and evaluation (plan 003), the Streamlit app (plan 004), re-extraction of embeddings, any change to the feature definitions.

## Requirements and acceptance criteria

1. `pairwise_similarities(E)` returns the strict upper triangle of E·Eᵀ as float64, length N(N−1)/2, and raises if any row is not unit length within the feature-spec §3 tolerance (R4).
2. `compute_features(s)` returns the 9 values in feature-spec §3 order with exactly the stated estimators (`ddof=0`; `scipy.stats.skew(bias=True)`; `scipy.stats.kurtosis(fisher=True, bias=True)`; `numpy.percentile` linear), or the status `degenerate_distribution` when variance or mean is 0 (R4).
3. A video with N < `MIN_VALID_FRAMES` gets status `not_enough_frames` and no features; a video without a fresh cache (feature-spec §4 freshness) gets `missing_cache` (R5).
4. `uv run python -m deepfake_detector.featurize --manifest data/ff-c23/manifest.csv` writes `data/features/features_v1.csv` exactly as feature-spec §7 (columns, order, 300 rows, `identities` built from the manifest), and prints per-status counts and per-subset median `n_valid` and `total_frames` (R5, R7).
5. Featurizing the same caches twice gives a byte-identical feature table (no new nondeterminism).
6. `uv run python -m deepfake_detector.figures` writes to `reports/figures/` (gitignored):
   - **F1** "Figure 2 style": a 2 × 2 grid of histograms of pairwise similarity: two real videos (top row) and their paired fakes (bottom row). Default pairs: the two manifest pairs with the largest fake-minus-real variance difference among `ok` rows; `--pairs 006,025` overrides. Shared x-axis range [0.4, 1.0] (values below are counted in a left "< 0.4" note, not dropped silently), same bin edges (width 0.01) in all four panels, y = share of pairs (%), so panels of different N compare.
   - **F2** feature comparison: 9 small multiples (3 × 3), one per feature, each a strip plot of per-video values for real vs. Deepfakes (jittered dots, median line per group), own y-axis per panel, never two y-scales in one panel.
   - **F3** data quality: histogram of `n_valid` per subset, with a vertical reference line at 2000 frames labelled "paper's best accuracy ≥ 2000 frames" and one at `MIN_VALID_FRAMES`.
   - Every figure: title naming what is shown, axis labels with units, legend for real vs. Deepfakes plus direct labels; PNG at 200 dpi, light background, and a matching `.csv` of the plotted values next to each PNG (the table view).
7. Figure colours: real `#2a78d6` (blue), Deepfakes `#eb6834` (orange): validated with the dataviz palette validator (light mode, all six checks PASS, CVD ΔE 24.7). Text and axes in neutral ink, never in series colour; thin marks; 2 px gaps between histogram bars; overlapping strip dots have a thin white edge.
8. Nothing listed in Non-negotiable rules 1, 2, 5 is violated: no network access, no face images, only aggregate statistics in figures; `data/` and `reports/` not committed.
9. Study later (R13): `pairwise_similarities()` and `compute_features()` are named in the README's "Study later" list.

**Edge cases:** cache with N = 0 or N = 1 (no pairs → `not_enough_frames`) · all embeddings identical (variance 0 → `degenerate_distribution`) · cache missing or stale (`missing_cache`, run continues) · non-unit rows in a corrupt cache (error names the video ID, run continues, row gets `missing_cache`) · very small variance making `kurt_var_ratio` huge (value kept as computed, see Risks) · `--pairs` naming a pair that is not `ok` (clear error). Draft/inactive items and access revocation: not applicable.

## Contract changes

- feature-spec §7 "Feature table format" added with this plan.

## Design and affected files

- New dependencies, named in the commit message with reasons: `scipy` (the estimators fixed in feature-spec §3) and `matplotlib` (static report figures). No pandas: use `csv` and numpy.
- `src/deepfake_detector/features.py`: `pairwise_similarities`, `compute_features`, `FEATURE_NAMES` (the §3 order as a constant), status constants. Pure functions, no I/O.
- `src/deepfake_detector/featurize.py`: CLI; reuses `cache.py` (`is_fresh`, readers) and the manifest reader from plan 001's `extract.py` (move it to a shared module if needed, no copy).
- `src/deepfake_detector/figures.py`: CLI; reads the feature table and caches; matplotlib with a small style dict holding the two validated colours and neutral ink.
- Similarity matrix: compute E·Eᵀ in float32, take `np.triu_indices(N, k=1)`, cast to float64 before statistics (largest video ≈ 1.1 M pairs; memory is fine).
- Tests (`tests/test_features.py`, `tests/test_featurize.py`, `tests/test_figures.py`): reference values from a fixed synthetic sample checked against scipy/numpy computed independently in the test; the count N(N−1)/2; no self-pairs (identity-matrix input gives all zeros off-diagonal → degenerate); non-unit input rejected; feature order equals `FEATURE_NAMES`; status rules; CSV columns and row order on a 2-pair synthetic manifest; figures smoke test writes the three PNG + CSV files from synthetic data.

## Risks

- `kurt_var_ratio` divides by a variance that can be very small for very consistent videos, amplifying sampling noise (see the user's lesson notes). Keep the contract definition; the reviewer checks there is no silent clipping or NaN; plan 003 reports whether this feature dominates importance.
- Figures are aggregate statistics derived from biometric embeddings of real people; they contain no faces and stay in the gitignored `reports/` folder.

**Risk tier:** A — implements the feature contract (feature-spec §§3, 7), listed in `.claude/workflow.md` § Risk tier A, and adds dependencies.

## Tasks

- [x] T1 `features.py` + tests
- [x] T2 shared manifest reader (`manifest.py`, moved out of `extract.py`) + `featurize.py` CLI + tests
- [x] T3 `figures.py` F1–F3 + CSV side files + smoke test
- [x] T4 `.gitignore` adds `reports/`; README "Features and figures" and "Study later"
- [ ] T5 run featurize and figures on the real dataset (QA)

## QA scenarios

| ID | Group | Role / starting data | Steps | Expected result |
|---|---|---|---|---|
| Q1 | Normal | plan 001 caches for 300 videos | run featurize | 300 rows; status counts printed; per-subset median `n_valid`/`total_frames` printed |
| Q2 | Normal | Q1 done | inspect 3 `ok` rows in Python; recompute their features from the cache with scipy/numpy by hand | identical values; `n_pairs` = N(N−1)/2 |
| Q3 | Normal | Q1 done | run figures | F1, F2, F3 PNG + CSV in `reports/figures/`; open each PNG and check labels, legend, no overlaps |
| Q4 | Normal | Q1 done | run featurize again | byte-identical CSV |
| Q5 | Variant | Q3 | run figures with `--pairs` of two chosen pairs | F1 shows those pairs |
| Q6 | Edge case | temp cache dir with a synthetic N = 30 cache | featurize a manifest pointing at it | row status `not_enough_frames`, empty features |
| Q7 | Edge case | synthetic cache with identical embeddings | featurize | `degenerate_distribution` |
| Q8 | Edge case | delete one cache file in a temp copy | featurize | `missing_cache` for that video, run completes |
| Q9 | Edge case | synthetic cache with a non-unit row | featurize | error names the video ID, row `missing_cache`, run continues |
| Q10 | Negative & security | after Q3 | `git status --short`, `git ls-files` | nothing under `data/` or `reports/` tracked |
| Q11 | Negative & security | after Q3 | check `reports/figures/` content and logs | only aggregate plots/CSVs, no face images, no absolute video paths |
| Q12 🔑 | Normal | Q3 | user looks at F1 and F2 | user confirms the figures are readable and usable for the report |

## Open questions

| # | Question (implementer) | Answer (planner with the user) |
|---|---|---|
| P1 | NaN features in rows marked ok (review r1 #1) | User 2026-12-01: reuse degenerate_distribution; feature-spec §3 amended |

## QA results

**Commit tested:** `e6a1a72` (code; rebased on develop `47a77dd`), 2026-12-01. Real data: manifest and caches of the main checkout, outputs in the QA worktree's gitignored `data/features/` and `reports/`.
**Automated gates:** lint ✔ · format ✔ · type-check ✔ · test ✔ (101 passed, 1 slow deselected) · build n.a.

| ID | Result | Short evidence |
|---|---|---|
| Q1 | Passed | 300 rows in 13 s; ok 296, not_enough_frames 4 (original/225, 826, 854, Deepfakes/854_747, as plan 001 found); median n_valid 445.5 real / 451 fake, total_frames 473.5 both; no nan/inf cell (review note). |
| Q2 | Passed | original/006, Deepfakes/006_002, original/867 (N = 1428, 1,018,878 pairs) recomputed from the raw .npz with numpy/scipy outside the package: bit-identical, n_pairs = N(N−1)/2. |
| Q3 | Passed | F1 (default pairs 281, 370), F2, F3 PNG + CSV in reports/figures/; checked each PNG: titles, axis units, legend, no overlaps. |
| Q4 | Passed | Second featurize run: byte-identical CSV (same SHA-256). |
| Q5 | Passed | `--pairs 006,025` → F1 shows those pairs; `854,006` and `006,006` give clear errors, exit 1. |
| Q6 | Passed | Synthetic N = 30 cache → not_enough_frames, features empty. |
| Q7 | Passed | Synthetic identical embeddings → degenerate_distribution. |
| Q8 | Passed | Deleted cache → missing_cache, run completed. |
| Q9 | Passed | Non-unit row → stderr names Deepfakes/102_202 only (no path), row missing_cache, run continued. |
| Q10 | Passed | `git status`: clean; `git ls-files data reports`: 0; both ignored. |
| Q11 | Passed | reports/ holds 6 PNG + 6 CSV of aggregates; no absolute paths, user names or video/cache file names in CSVs or console output. |
| Q12 🔑 | Passed (user-confirmed) | User 2026-12-01: F1 and F2 readable and usable for the report, incl. F1's shared y-axis; default pairs kept (`--pairs` picks others, e.g. 025 with its bimodal fake). |

QA findings:

| # | Kind | Scenario | Symptom | Action | Re-review |
|---|---|---|---|---|---|
| — | — | — | none | — | — |
