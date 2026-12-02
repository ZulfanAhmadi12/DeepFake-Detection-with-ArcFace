# Current status

## Summary

Project set up on 2026-11-29. Plans 001–003 done and merged (embeddings, features, grouped CV + model: accuracy 77.7 ± 3.6 %); repo pushed to GitHub (main = develop, 2026-12-01). Goal: a local Streamlit deepfake detector reproducing Norman & Farid (WACV 2026).

## Open gaps / decisions needed

- Training data: the course requires at least 100 original/fake pairs. Chosen dataset: FaceForensics++ C23, 150 original + 150 paired Deepfakes videos in data/ff-c23/ (gitignored; manifest.csv lists pairs). FF++ clips are mostly shorter than the paper's best-accuracy length (~2000 frames), so expect lower accuracy than the paper; the planner records this in the requirements.
- Pair-aware splitting: an original and its fake share the same background and target person, so train/test splits must keep both videos of a pair (and the source identity) on the same side.

## Next actions

- Main checkout has the rebuilt feature table, figures, report and model (`data/features/`, `reports/`, `models/detector/`, gitignored; model byte-identical to plan 003 QA). Plan 004 (Streamlit app, R9–R12) passed QA on branch `claude/plan-004-streamlit-detector-app`; the user merges it into develop. Carried Lows for a later plan: mobile chart width, review r2 #7 (copy-to-temp `OSError` text) and #8 (stale-folder cleanup with two servers). Plan 005 (UI/UX per design guide, tier A) passed QA on branch `claude/plan-005-ui-ux-design-guide-dfcc24` (reviews r1, r2: Go to QA); the user merges it into develop. Carried Low: page keeps the running state after Stop (review 005 r1 #1). Planner notes from QA: the intro and the credit caption repeat the citation; "9 measurements" vs "Nine statistics". Plan 006 (install guide, macOS arm64 support, `detector fetch` from release `detector-v1`, tier A) passed QA on branch `claude/plan-006-install-guide-macos-and-model-download` (review r1 Go to QA, Low 1-3 fixed); the user merges it into develop. Plan 007 (presentation notebook, tier A) passed review r1 (Go to QA; both findings fixed) on branch `claude/plan-007-presentation-notebook` and waits for QA.

## E2E slot

- Held by: none (released by plan 006 QA, 2026-12-01)
- Queue: none

## Needs manual verification

- Plan 006: install and run on a real Mac with Apple silicon (macOS 15+): README "Install and run" macOS steps, `brew install libomp`, `uv sync`, `weights fetch`, `detector fetch`, one analysis on the CPU. Verified here only by lock resolution for macOS arm64 (wheels only, MACOSX_DEPLOYMENT_TARGET=15.0); no Mac available.
