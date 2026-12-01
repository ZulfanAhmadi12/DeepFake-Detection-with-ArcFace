# Workflow config — Deepfakes App

Project config for the Dev-Nika-Workflow plugin. Every Dev-Nika-Workflow skill reads this file first. Keep the section headings as they are; the skills look them up by name. Write "none" for a section that does not apply instead of deleting it.

## Project

- Name: Deepfakes App
- One-line description: A local Streamlit app that estimates whether a talking-head video is a deepfake, using the facial-biometric-anomaly method of Norman & Farid (WACV 2026): ArcFace identity similarity across frames → 9 distribution statistics → XGBoost. It is also a learning project: the user is learning the topic, so plans include a short "Concepts" note and leave small key functions for the user to write when the plan says so.
- Main checkout path: C:/Zulfan Ahmadi/Code Project/Deepfakes App
- Instruction files sessions must also read: none

## Languages

- Docs (plans, reviews, decision records, status files): English
- Chat with the user: English
- User-facing UI copy: English
- Technical identifiers (tables, columns, types, endpoints): English
- Glossary of locked domain terms: none (use the paper's terms: authentic/deepfake, face-swap, lip-sync, biometric similarity, the 9 feature names in docs/engineering/feature-spec.md)

## Branches

- Integration branch: develop
- Main branch: main
- Worktree dir: .claude/worktrees/
- Branch pattern for implementer: claude/plan-NNN-slug
- Branch pattern for reviewer: claude/review-NNN-rK
- Docs-only paths (a branch touching only these may be fast-forwarded by a session): docs/**, .claude/workflow.md
- Build/merge notes: none

## Docs locations

- Plans dir: docs/plans/
- Reviews dir: docs/reviews/
- Plan template: plugin default
- Review template: plugin default
- Decision record (ADR) index: docs/status/architecture-decisions.md
- Decision record dir and naming: docs/status/adr/ADR-NNN-slug.md
- Requirements (PRD) location: docs/product/
- Contract files the implementer must not edit: docs/engineering/feature-spec.md (frame filters, embedding model, the 9 features and their order, model file format); docs/engineering/design-system.md (UI authority for the app, ADR-002)
- Feature catalog: docs/status/feature-catalog.md
- Current status: docs/status/current-status.md
- Lessons learned: docs/status/LESSONS_LEARNED.md
- Other docs the implementer may update: README.md
- Docs map / reading routes: none

## Converted documents

- Storage: docs/papers/ (gitignored: the paper is copyrighted and stays local). Current files: docs/papers/norman-farid-2026-deepfake-biometric-anomalies.md; docs/papers/design-system-reference.md (third-party design-system source for ADR-002; private reference, never commit it or reuse its brand), figures in docs/papers/norman-farid-2026/media/
- Converter: pandoc for DOCX (`pandoc in.docx -t gfm --wrap=none --extract-media=<dir> -o out.md`); pdftotext -layout for text PDFs
- Install note: pandoc 3.10 and pdftotext 4.06 are installed; markitdown is not. The DOCX came from a two-column PDF: in Methods the feature list and the XGBoost equations are interleaved out of order; for exact numbers or equations, check the PDF page (`pdftotext -layout -f N -l N`). Table 2 was spot-checked against the PDF and matches.

## Risk tier A

A plan is tier A if it touches any of these. Everything else is tier B (or C for typo/one-file/docs fixes).

- handling of uploaded videos, extracted frames and face embeddings (biometric data): storage, temp files, deletion, logging
- the feature/model contract (docs/engineering/feature-spec.md): frame filters, embedding model, feature definitions and order, saved model format
- downloading model weights or datasets from the internet (source, checksum, licence)
- dependencies and the GPU stack (new packages, CUDA / onnxruntime / PyTorch versions)

## Models

| Tier | Planner | Implementer | Reviewer |
|---|---|---|---|
| A | Opus | Opus | Opus, with security-review + code-review |
| B | Opus | Sonnet; Opus for large or integration-heavy plans | Opus, short review |
| C | — | Sonnet | not required |

## Commands

Run from: repo root
Package manager: uv — never pip install into the global Python; add dependencies with `uv add`.

- Install: `uv sync`
- Dev server(s): `uv run streamlit run app.py` (port 8501)
- Lint: `uv run ruff check .` and `uv run ruff format --check .`
- Type-check: `uv run mypy src`
- Test (all): `uv run pytest`
- Test (focused file): `uv run pytest tests/test_features.py -q`
- Build: n/a
- Other gates: none yet (a plan may add a reference-feature check against fixed synthetic similarity values)

Gate order for implementer and QA: lint → type-check → test

(The project scaffold does not exist yet; the first implementation plan creates pyproject.toml with these commands.)

## Test isolation

- Test database rule: n/a
- Per-plan test database for implementer: n/a
- Per-review test database for reviewer: n/a
- Other test conventions sessions must know: unit tests use synthetic embeddings/similarity arrays, never real faces; tests that need a face model or a GPU are marked `@pytest.mark.slow` and skipped by default; test videos are generated or synthetic, never real people.

## E2E environment

- Shared dev environment the E2E slot protects: the local GPU (12 GB VRAM) and the running Streamlit dev server on port 8501
- Reset command (the only reset sessions may run, and only while holding the E2E slot): none
- Run mode for E2E: `uv run streamlit run app.py`, then drive it in the built-in browser pane
- Where the E2E slot queue is recorded: docs/status/current-status.md, section "E2E slot"
- Test data rule: only datasets the user chose and accepted the terms of, or sample videos the user provides; never download other videos of real people; never commit videos. Current dataset (user decision 2026-11-29): FaceForensics++ C23, 150 original + 150 paired Deepfakes videos from Kaggle mirror xdxd003/ff-c23 in data/ff-c23/ (selection seed 42, pairs in data/ff-c23/manifest.csv). FF++ terms: non-commercial research only, no redistribution.

## Browser and manual QA

- Browser for E2E: built-in browser pane (localhost:8501)
- Known browser limits: file upload widgets may need the user to pick the file; mark those steps Needs manual verification
- Steps that always need the user (mark "Needs manual verification", never "Passed"): choosing and uploading a real video file; accepting dataset terms (e.g. DeepSpeak on Hugging Face) and logging in to download it; judging whether a result on a real video is plausible
- Where the shared Needs manual verification list lives: docs/status/current-status.md, section "Needs manual verification"

## Demo setup runbook

1. `uv sync`
2. Make sure model weights are present per docs/engineering/feature-spec.md (first plan defines the location, e.g. `models/`, gitignored)
3. `uv run streamlit run app.py`
4. Open http://localhost:8501 and upload a sample video from the user's local `samples/` folder (gitignored)

## Non-negotiable rules

1. Uploaded videos, extracted frames and face embeddings never leave the machine (no cloud or third-party APIs) and are not kept after an analysis unless the user explicitly saves them; temp files are deleted.
2. No videos, frames, datasets, embeddings or model weights are committed to git; they live in gitignored folders (`data/`, `models/`, `samples/`).
3. Detection only: the app never generates, swaps, re-enacts or edits faces or voices.
4. Honest results: the UI shows a probability with caveats (video length, frames kept vs. discarded, known weak spots such as compression shift and short videos), never a bare "FAKE"/"REAL" verdict.
5. No face images, embeddings or file paths of user videos in logs or error messages.

## Forbidden actions

- never download gated datasets or accept their terms for the user; the user does that
- never download model weights without recording source URL and SHA-256 in docs/engineering/feature-spec.md
- never add a dependency without naming it and its reason in the plan
- never edit test fixtures or skip tests to make gates pass

## Secret paths

- .env (all except .env.example)
- ~/.cache/huggingface/token and any HF_TOKEN value
- data/, samples/ (may contain videos of real people: list file names only if needed, never open frames)

## Area-specific reading

| Area | Read first |
|---|---|
| UI | Streamlit app guidelines in the plan; propose `developing-with-streamlit` |
| Security-sensitive (tier A) | docs/engineering/feature-spec.md and Non-negotiable rules above |
| Database | none |
| Method / features | docs/papers/norman-farid-2026-deepfake-biometric-anomalies.md, sections Methods (Dataset, Biometrics, Feature Engineering, Classification) and Discussion |

## Review checklist additions

- features match docs/engineering/feature-spec.md exactly (formulas, order, frame filters: pitch ≤ 25°, yaw ≤ 20°, roll ≤ 20°, no occlusion)
- pairwise similarity is computed on unit-length vectors, upper triangle only (N(N−1)/2 pairs, no self-pairs)
- temp files and uploaded videos are deleted after analysis; nothing sensitive in logs
- UI shows caveats and frame counts; loading, empty and error states

## Supporting skills

- Extra skills to propose: developing-with-streamlit — implementer — any plan that changes app.py or Streamlit UI; dataviz — implementer — the similarity histogram and feature charts
- Skills never to use in this project: none beyond the plugin's list

## External implementer

- none
