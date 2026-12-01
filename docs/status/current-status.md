# Current status

## Summary

Project set up on 2026-11-29. Plans 001–003 done and merged (embeddings, features, grouped CV + model: accuracy 77.7 ± 3.6 %); repo pushed to GitHub (main = develop, 2026-12-01). Goal: a local Streamlit deepfake detector reproducing Norman & Farid (WACV 2026).

## Open gaps / decisions needed

- Training data: the course requires at least 100 original/fake pairs. Chosen dataset: FaceForensics++ C23, 150 original + 150 paired Deepfakes videos in data/ff-c23/ (gitignored; manifest.csv lists pairs). FF++ clips are mostly shorter than the paper's best-accuracy length (~2000 frames), so expect lower accuracy than the paper; the planner records this in the requirements.
- Pair-aware splitting: an original and its fake share the same background and target person, so train/test splits must keep both videos of a pair (and the source identity) on the same side.

## Next actions

- Main checkout has the rebuilt feature table, figures, report and model (`data/features/`, `reports/`, `models/detector/`, gitignored; model byte-identical to plan 003 QA). Plan 004 (Streamlit app, R9–R12) is in QA on branch `claude/plan-004-streamlit-detector-app` (not merged): Q1–Q13 passed; waiting for Q14 (user) and a reviewer re-check of QA finding 1 (upload copies kept in memory, fixed).

## E2E slot

- Held by: plan 004 QA (since 2026-12-01)
- Queue: none

## Needs manual verification

- Plan 004 Q14: the user uploads a dataset video of their choice (`uv run streamlit run app.py`, http://localhost:8501) and confirms the result and caveats are clear and the page is usable for the coursework demo.
