# Current status

## Summary

Project set up on 2026-11-29. Plans 001–003 done and merged (embeddings, features, grouped CV + model: accuracy 77.7 ± 3.6 %); repo pushed to GitHub (main = develop, 2026-12-01). Goal: a local Streamlit deepfake detector reproducing Norman & Farid (WACV 2026).

## Open gaps / decisions needed

- Training data: the course requires at least 100 original/fake pairs. Chosen dataset: FaceForensics++ C23, 150 original + 150 paired Deepfakes videos in data/ff-c23/ (gitignored; manifest.csv lists pairs). FF++ clips are mostly shorter than the paper's best-accuracy length (~2000 frames), so expect lower accuracy than the paper; the planner records this in the requirements.
- Pair-aware splitting: an original and its fake share the same background and target person, so train/test splits must keep both videos of a pair (and the source identity) on the same side.

## Next actions

- Main checkout has the rebuilt feature table, figures, report and model (`data/features/`, `reports/`, `models/detector/`, gitignored; model byte-identical to plan 003 QA). Plan 004 (Streamlit app, R9–R12) passed QA on branch `claude/plan-004-streamlit-detector-app`; the user merges it into develop. Carried Lows for a later plan: mobile chart width, review r2 #7 (copy-to-temp `OSError` text) and #8 (stale-folder cleanup with two servers). Plan 005 (UI/UX per design guide, tier A) passed QA on branch `claude/plan-005-ui-ux-design-guide-dfcc24` (reviews r1, r2: Go to QA); the user merges it into develop. Carried Low: page keeps the running state after Stop (review 005 r1 #1). Planner notes from QA: the intro and the credit caption repeat the citation; "9 measurements" vs "Nine statistics". Plan 006 (install guide, macOS arm64 support, `detector fetch` from release `detector-v1`, tier A) passed QA on branch `claude/plan-006-install-guide-macos-and-model-download` (review r1 Go to QA, Low 1-3 fixed); the user merges it into develop. Plan 007 (presentation notebook, tier A) is in QA on branch `claude/plan-007-presentation-notebook`: review r3 Go to QA, its two Lows fixed in `564a568`; Q13 (results copy on GitHub) passed locally. Criteria 1-11 passed QA (reviews r1, r2 Go to QA; Q12 confirmed by the user). Carried Low: native library logs can reach the notebook on macOS/Linux (review 007 r2 #1, Mac check). QA finding 3 (CPU vs GPU estimate differs on borderline videos) is for a backlog item.

## E2E slot

- Held by: none (plan 007 QA released 2026-12-02)
- Queue: none

## Needs manual verification

- Plan 007 Q13: after the push to `main`, open the results copy's GitHub and nbviewer links (README) and check the note, tables and 4 charts render.
- Plan 007 Q5: upload FF++ `Deepfakes/006_002.mp4` in the app; expected 50 % (Uncertain), as in the notebook's Part B on the GPU.
- Plan 007 criterion 2 / Q6: time the Setup cell (limit 10 s) and Part A on a laptop CPU.
- Plan 007 criterion 8: run the notebook on a Mac with Apple silicon (together with the plan 006 Mac check below), including Part B on one video; read Part B's output for native log lines with a path or hostname (review 007-r2 Low #1, carried).
- Plan 006: install and run on a real Mac with Apple silicon (macOS 15+): README "Install and run" macOS steps, `brew install libomp`, `uv sync`, `weights fetch`, `detector fetch`, one analysis on the CPU. Verified here only by lock resolution for macOS arm64 (wheels only, MACOSX_DEPLOYMENT_TARGET=15.0); no Mac available.
