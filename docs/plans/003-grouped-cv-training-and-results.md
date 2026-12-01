# Plan 003: Grouped cross-validation, final model, and results report

## Status

| Field | Value |
|---|---|
| **Status** | QA |
| **References** | requirements R6, R7, R8, R13; contract `docs/engineering/feature-spec.md` §§3, 5, 7; paper Methods § Classification and Results § Feature Importance (`docs/papers/norman-farid-2026-deepfake-biometric-anomalies.md`) |
| **Prerequisites** | plan 002 at QA passed **and merged into develop** (feature table `data/features/features_v1.csv`) |
| **Implementation commits** | Branch `claude/plan-003-grouped-cv-training-and-results`: implementation `67b92cd..1414d57` (rebased from the reviewed `c52aeff..9e18c8a`, same content), then the review r1 fix commit directly on top (`fix(003): review r1 findings 1-4`) |
| **Review** | [r1](../reviews/003-grouped-cv-training-and-results-r1.md): Go to QA; findings 1-4 fixed |
| **E2E slot** | taken by plan 003 QA, 2026-12-01 |

## Summary

Train and evaluate the paper's XGBoost classifier on the 9-D feature table with a grouped 5-fold cross-validation that never lets a person appear on both sides of a split. Save one final model for the app, and write a results report the user can lift into their coursework: metrics next to the paper's numbers, a learning curve ("is 150 pairs enough?"), feature importance, and a reproduction of the paper's Table 3 feature-combination study.

## Concepts (for the user)

Cross-validation tests every video exactly once on a model that never saw it. Grouping keeps an original, its fake, and anyone sharing a face with them in the same fold, so the score cannot come from recognising a person or a background. A learning curve shows whether accuracy is still rising with more training videos.

## Scope

- In: grouping, outer CV, early stopping, metrics, out-of-fold predictions, final model + metadata (feature-spec §5), learning curve, 511-combination feature study, feature importance, figures F4–F5, `reports/results/report.md`; unit tests; README section "Training and results"; study-later list.
- Out: the Streamlit app (plan 004), hyperparameter tuning (user decision 2026-12-01: use the paper's settings), new data, changes to features.

## Requirements and acceptance criteria

1. **Groups (R6).** Build an undirected graph whose nodes are identity IDs from the feature table's `identities` column (feature-spec §7); every video links its IDs. A video's group is its connected component. Only `status = ok` rows are used; excluded rows are counted per status in the report.
2. **Outer CV (R6).** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` over the `ok` rows with these groups. Each video is tested exactly once; no group appears in both train and test of a fold (asserted in code and tested).
3. **Classifier (paper settings).** `xgboost.XGBClassifier(objective="binary:logistic", n_estimators=100, learning_rate=0.1, max_depth=6, min_child_weight=1, gamma=0.1, reg_lambda=1.0, subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="logloss", early_stopping_rounds=10, random_state=42)`. Early stopping uses an inner validation set taken from the outer training fold by one `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` split, about 20 %; the outer test fold is never used for stopping.
4. **Metrics (R6).** Per fold and as mean ± std over folds: accuracy, precision, recall, F1 (deepfake = positive, threshold 0.5) and ROC AUC; plus a pooled confusion matrix over all out-of-fold predictions. Out-of-fold predictions are saved to `reports/results/oof_predictions.csv` (`video_id, subset, label, fold, p_deepfake`).
5. **Final model (R8).** Train on all `ok` rows with the same parameters and `n_estimators` = the median over folds of (best iteration + 1), without early stopping. Save it per feature-spec §5 (`models/detector/detector_v1.json` + `.meta.json`, every meta key filled). A loader function refuses a model whose `spec_version`, `feature_names` or `model_sha256` differs (tested).
6. **Learning curve (user decision 2026-12-01).** In each outer fold, train on 20, 40, 60, 80 and 100 % of the outer training groups (group-wise subsample stratified by label, 5 seeds each), evaluate on that fold's full test set. Report mean ± std of accuracy and F1 against the number of training videos.
7. **Feature-combination study (paper Table 3; user decision 2026-12-01).** For each of the 511 non-empty subsets of the 9 features, run the same outer CV (criteria 2–3) and record mean CV accuracy. Save all 511 to `reports/results/feature_subsets.csv` and list the top 10 and bottom 10 in the report, as in the paper's Table 3.
8. **Feature importance.** Gain importance from the final model, normalised to sum 1, all 9 features.
9. **Figures** (style rules from plan 002 AC 6–7, written to `reports/figures/`, each with a CSV of the plotted values):
   - **F4** learning curve: two panels side by side (accuracy, F1), x = number of training videos, line + shaded ± 1 std band, one series per panel in violet `#6250d6` (validated: all checks pass), y-axis shared range per panel, a dashed neutral horizontal reference line labelled "paper, 500 frames" at the paper's Table 1 row 20 value (accuracy 89.5 %, F1 89.3 %).
   - **F5** feature importance: horizontal bars sorted descending, violet, value labels at bar ends.
   - Blue/orange stay reserved for real/Deepfakes and are not used in F4–F5.
10. **Report (R7).** `uv run python -m deepfake_detector.train` runs everything above and writes `reports/results/report.md`: dataset summary (rows used/excluded, median frames per subset), CV metrics table (mean ± std), confusion matrix, a comparison table against the paper's Table 1 rows 16–20 (FaceFusion trained and evaluated on 4000/3000/2000/1000/500 frames: accuracy 96.2/96.1/94.7/92.2/89.5 %, F1 96.2/96.1/95.0/92.2/89.3 %; read from the PDF page image, page 4, because the converted text misaligns this table) and Table 2 row 9 ("All": accuracy 94.9 %, F1 94.9 %), stating that our median clip (~470 frames) is closest to row 20, the learning-curve reading (still rising or flat), top/bottom-10 subsets, importance ranking, and a "Limitations" section (one generator, one compression level, short clips, ADR-001 deviations, no occlusion filter). Numbers in the report come from the saved CSVs, never typed by hand.
11. **Determinism.** Two runs give identical fold assignments, metrics, subset ranking and model files (except `trained_at`).
12. Nothing listed in Non-negotiable rules 1, 2, 5 is violated; `models/` and `reports/` stay untracked.
13. **Study later (R13):** the grouping function and the CV loop are named in the README's "Study later" list.

**Edge cases:** feature table missing or wrong `spec_version` (clear error) · rows with non-`ok` status (excluded and counted) · a group larger than a fold would be (still assigned whole; report fold sizes) · a fold with very few positives (stratification; report per-fold class counts) · early stopping at iteration 0 · a 1-feature subset (must still train) · loading a model with mismatched meta (refused). Draft/inactive items and access revocation: not applicable.

## Contract changes

- feature-spec §5 "Model file format" written with this plan (2026-12-01).

## Design and affected files

- New dependencies, named in the commit message with reasons: `xgboost` (the paper's classifier), `scikit-learn` (`StratifiedGroupKFold`, metrics). Train on CPU (`tree_method="hist"`): the data is 296 × 9 and needs no GPU.
- `src/deepfake_detector/grouping.py`: identity graph → group IDs (union-find).
- `src/deepfake_detector/training.py`: table loading (status filter, spec check), `cross_validate(features, subset=None)`, final training, model save/load with meta checks.
- `src/deepfake_detector/studies.py`: learning curve and the 511-subset study, both reusing `cross_validate`.
- `src/deepfake_detector/train.py`: CLI writing CSVs, figures (reusing the plan 002 style dict in `figures.py`) and `report.md`.
- Tests: grouping on hand-made identity sets (chains like 006;002 + 002 + 002;114 form one group); no group leakage across folds; metrics on a synthetic separable table (accuracy ≈ 1) and on shuffled labels (≈ 0.5); final-model meta keys and the loader's refusal paths; determinism of two runs on synthetic data; subset study runs on 3 features (7 subsets).

## Risks

- With about 60 test videos per fold, one mistake moves fold accuracy by about 1.7 points: the report states the mean ± std and avoids over-reading small differences.
- The 511-subset study tests many models on the same data; its ranking is descriptive, not a selection step. The final model uses all 9 features as in the paper.
- The model learns one generator (FF++ Deepfakes) at one compression (c23); the report's Limitations and the app's caveats (R10) must say so.

**Risk tier:** A — defines and writes the saved model format (feature-spec §5) and adds dependencies, both listed in `.claude/workflow.md` § Risk tier A.

## Tasks

- [x] T1 `grouping.py` + tests
- [x] T2 `training.py` (CV, final model, save/load) + tests
- [x] T3 `studies.py` (learning curve, 511 subsets) + tests
- [x] T4 `train.py` CLI, F4–F5, `report.md`
- [x] T5 README "Training and results" and "Study later"
- [ ] T6 run on the real feature table (QA)

## QA scenarios

| ID | Group | Role / starting data | Steps | Expected result |
|---|---|---|---|---|
| Q1 | Normal | plan 002 feature table | run `train` | finishes; prints CV mean ± std; writes report.md, CSVs, F4, F5, model + meta |
| Q2 | Normal | Q1 done | check fold assignment CSV against the identity graph | no identity ID appears in two folds; every ok video tested once |
| Q3 | Normal | Q1 done | read report.md | every number matches the CSVs; paper comparison table and Limitations present |
| Q4 | Normal | Q1 done | run `train` again | identical metrics, subset ranking and model (except `trained_at`) |
| Q5 | Normal | Q1 done | load the saved model, predict on 3 table rows | probabilities equal the final model's in-memory predictions |
| Q6 | Variant | Q1 done | inspect F4 | the learning-curve reading in report.md matches the plotted trend |
| Q7 | Variant | Q1 done | open feature_subsets.csv | 511 rows; top/bottom 10 in report.md match it |
| Q8 | Edge case | copy of the table with spec_version 0 | run `train` on it | clear error, nothing written |
| Q9 | Edge case | meta file with one feature name changed | load the model | refused with a clear message |
| Q10 | Negative & security | after Q1 | `git status --short`, `git ls-files` | nothing under models/, reports/ or data/ tracked |
| Q11 | Negative & security | after Q1 | check outputs and logs | only IDs and aggregate numbers; no paths of user videos, no network access |
| Q12 🔑 | Normal | Q1 done | user reads report.md, F4 and F5 | user confirms they are usable for the coursework report |

## Open questions

| # | Question (implementer) | Answer (planner with the user) |
|---|---|---|

## QA results

**Commit tested:** `c3f560e` (implementation `1414d57` + review r1 fixes), rebased on develop `67b92cd`; real feature table rebuilt by `featurize` from the main checkout's caches (300 rows: 296 `ok`, 4 `not_enough_frames`; SHA-256 equal to the meta's `feature_table_sha256`). QA ran in the implementer worktree on CPU; outputs in its gitignored `reports/`, `models/`; checks scripted, evidence in the session log.
**Automated gates:** lint ✔ · type-check ✔ · test ✔ (153 passed, 1 slow deselected) · build n.a.

| ID | Result | Short evidence |
|---|---|---|
| Q1 | Passed | `train` finished in about 95 s, printed CV accuracy 77.7 ± 3.6, F1 78.1 ± 4.9, ROC AUC 85.2 ± 2.3 and wrote report.md, all CSVs, F4, F5, `detector_v1.json` + `.meta.json` (19 trees). |
| Q2 | Passed | `folds.csv`: 296 rows = the 296 `ok` videos, each once; no identity ID in two folds (0 of all IDs); `oof_predictions.csv` 296 unique rows. |
| Q3 | Passed | All 32 table rows built from the CSVs (CV summary, per fold, confusion, learning curve, importance, dataset, excluded) found verbatim in report.md; paper Table 1 rows and Limitations present. |
| Q4 | Passed | Second run into a scratch folder: all result files, figure CSVs and PNGs and `detector_v1.json` byte-identical; meta differs only in `trained_at`. |
| Q5 | Passed | `load_model` (running code's values) + `predict_booster` on 3 rows = in-memory final model's probabilities exactly (0.2349, 0.4307, 0.8197). |
| Q6 | Passed | F4 flattens after 60 %; last step 80 → 100 % is -0.35 points, report reads "flat"; the 100 % point equals the CV table mean and std (review r1 finding 1). |
| Q7 | Passed | `feature_subsets.csv` has 511 rows, 511 distinct sets, sorted by accuracy; top 10 and bottom 10 rows appear verbatim in report.md. |
| Q8 | Passed | Copy with `spec_version` 0: exit 1, "feature table has spec_version [0], this code needs 1; run featurize again"; no output folder created. |
| Q9 | Passed | Meta copy with `feature_names[3]` renamed: `load_model` refuses with "model feature_names differ from feature-spec §3 (names or order); retrain the model". |
| Q10 | Passed | `git status --short` clean; `git ls-files` has nothing under `data/`, `models/`, `reports/`; those outputs are git-ignored. |
| Q11 | Passed | Outputs hold dataset video IDs, labels, folds and aggregates only; no file paths in results, figure CSVs or model files; console output and error messages name no paths; the new modules import no network library. |
| Q12 🔑 | Needs manual verification | The user reads `reports/results/report.md`, F4 and F5 and confirms they are usable for the coursework report. |

QA findings:

| # | Kind | Scenario | Symptom | Action | Re-review |
|---|---|---|---|---|---|
| – | – | – | None | – | – |
