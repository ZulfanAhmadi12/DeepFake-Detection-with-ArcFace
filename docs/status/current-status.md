# Current status

## Summary

Project set up on 2026-11-29. No code yet. Goal: a local Streamlit deepfake detector reproducing Norman & Farid (WACV 2026).

## Open gaps / decisions needed

- Training data: the course requires at least 100 original/fake pairs. Chosen dataset: FaceForensics++ C23, 150 original + 150 paired Deepfakes videos in data/ff-c23/ (gitignored; manifest.csv lists pairs). FF++ clips are mostly shorter than the paper's best-accuracy length (~2000 frames), so expect lower accuracy than the paper; the planner records this in the requirements.
- Pair-aware splitting: an original and its fake share the same background and target person, so train/test splits must keep both videos of a pair (and the source identity) on the same side.

## Next actions

- Embeddings for all 300 videos are in `data/embeddings/` (main checkout, gitignored; plan 001, merged). Plan 002 (similarity, features, report figures) passed QA on 2026-12-01; its branch awaits merge. After the merge, run `featurize` and `figures` in the main checkout: plan 003 reads `data/features/features_v1.csv` there. 4 videos have < 50 kept frames (original/225, original/826, original/854, Deepfakes/854_747) and get no feature vector (R5). Plan 003 (grouped CV, final model, results report) passed QA on 2026-12-01; its branch `claude/plan-003-grouped-cv-training-and-results` awaits merge. After the merge, run `featurize` (if not yet done) and `train` in the main checkout so `models/detector/` and `reports/` exist there: plan 004 (Streamlit app) loads the model with `training.load_model()`. Plan 004 follows (see feature catalog).

## E2E slot

- Held by: none (released by plan 003 QA, 2026-12-01)
- Queue: none

## Needs manual verification

- None.
