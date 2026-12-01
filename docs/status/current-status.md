# Current status

## Summary

Project set up on 2026-11-29. Plans 001–003 done and merged (embeddings, features, grouped CV + model: accuracy 77.7 ± 3.6 %); repo pushed to GitHub (main = develop, 2026-12-01). Goal: a local Streamlit deepfake detector reproducing Norman & Farid (WACV 2026).

## Open gaps / decisions needed

- Training data: the course requires at least 100 original/fake pairs. Chosen dataset: FaceForensics++ C23, 150 original + 150 paired Deepfakes videos in data/ff-c23/ (gitignored; manifest.csv lists pairs). FF++ clips are mostly shorter than the paper's best-accuracy length (~2000 frames), so expect lower accuracy than the paper; the planner records this in the requirements.
- Pair-aware splitting: an original and its fake share the same background and target person, so train/test splits must keep both videos of a pair (and the source identity) on the same side.

## Next actions

- Main checkout has the rebuilt feature table, figures, report and model (`data/features/`, `reports/`, `models/detector/`, gitignored; model byte-identical to plan 003 QA). Plan 004 (Streamlit app, R9–R12) passed QA on branch `claude/plan-004-streamlit-detector-app`; the user merges it into develop. Carried Lows for a later plan: mobile chart width, review r2 #7 (copy-to-temp `OSError` text) and #8 (stale-folder cleanup with two servers). Plan 005 (UI/UX per design guide, tier A) is in QA (review r1: Go to QA): Q1-Q12 passed, two QA findings fixed (finding 1 needs a reviewer re-check), Q13 waits for the user.

## E2E slot

- Held by: plan 005 QA (since 2026-12-01; app on localhost:8504, because a main-checkout server already runs on 8501)
- Queue: none

## Needs manual verification

- Plan 005 Q13 (user): analyse a dataset video on the QA app (localhost:8504) and confirm the page is calm, clear and ready for the coursework demo.
