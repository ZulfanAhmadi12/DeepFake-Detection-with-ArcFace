# Current status

## Summary

Project set up on 2026-11-29. No code yet. Goal: a local Streamlit deepfake detector reproducing Norman & Farid (WACV 2026).

## Open gaps / decisions needed

- Training data: the course requires at least 100 original/fake pairs. Chosen dataset: FaceForensics++ C23, 150 original + 150 paired Deepfakes videos in data/ff-c23/ (gitignored; manifest.csv lists pairs). FF++ clips are mostly shorter than the paper's best-accuracy length (~2000 frames), so expect lower accuracy than the paper; the planner records this in the requirements.
- Pair-aware splitting: an original and its fake share the same background and target person, so train/test splits must keep both videos of a pair (and the source identity) on the same side.

## Next actions

- Plan 001 QA passed (2026-11-30): embeddings for all 300 videos are in `data/embeddings/` (main checkout, gitignored). The user merges `claude/plan-001-scaffold-and-face-embeddings` into develop. Plan 002 (similarity, features, report figures) is Ready for implementation once plan 001 is merged; 4 videos have < 50 kept frames (original/225, original/826, original/854, Deepfakes/854_747) and get no feature vector (R5). Plans 003–004 follow (see feature catalog).

## E2E slot

- Held by: none (released by plan 001 at QA passed, 2026-11-30)
- Queue: none

## Needs manual verification

- none
