# Current status

## Summary

Project set up on 2026-11-29. No code yet. Goal: a local Streamlit deepfake detector reproducing Norman & Farid (WACV 2026).

## Open gaps / decisions needed

- Training data: the course requires at least 100 original/fake pairs. Chosen dataset: FaceForensics++ C23, 150 original + 150 paired Deepfakes videos in data/ff-c23/ (gitignored; manifest.csv lists pairs). FF++ clips are mostly shorter than the paper's best-accuracy length (~2000 frames), so expect lower accuracy than the paper; the planner records this in the requirements.
- Pair-aware splitting: an original and its fake share the same background and target person, so train/test splits must keep both videos of a pair (and the source identity) on the same side.

## Next actions

- Plan 001 in QA. Plan 002 (similarity, features, report figures) is Ready for implementation once plan 001 is merged. Plans 003–004 follow (see feature catalog).

## E2E slot

- Held by: plan 001 QA (implementer session, branch `claude/plan-001-scaffold-and-face-embeddings`), since 2026-11-30
- Queue: none

## Needs manual verification

- none
