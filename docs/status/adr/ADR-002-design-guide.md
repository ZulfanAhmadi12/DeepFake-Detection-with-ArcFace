# ADR-002: Design guide for the app, adapted without third-party branding

- **Status:** Accepted (2026-12-01, user)
- **Changed by:** none

## Context

The user supplied a design-system file from another project: a corporate internal design system with its own brand (name, logos, brand blues, "recognisably <brand>" rule), Indonesian-first copy, light and dark themes. The app is the user's coursework and the repository is public. Its charts already reserve blue for real and orange for deepfake videos.

## Decision

1. Adopt the file's **method** (calm content-first layout, 4 px spacing, type scale, low elevation, component rules, feedback timing, WCAG 2.1 AA, privacy-in-UI rules) as `docs/engineering/design-system.md`, a contract for implementers.
2. Remove the source **brand** completely (name, logos, brand colours, brand story), so the app never appears to be that organisation's product.
3. Primary colour is dark slate ink `#0F172A`; no blue or orange in UI chrome, so the chart colours keep their meaning; info notes are neutral grey, not blue.
4. Light theme only (as plan 004 § Charts); English only (`.claude/workflow.md` § Languages).
5. The source file stays private in `docs/papers/` (gitignored) and is never committed.

## Consequences

- Plan 005 applies the guide to the app after plan 004 is merged.
- No web fonts: Inter is used only if installed locally, otherwise the system sans-serif stack (Non-negotiable rule 1).
- Future UI changes cite this guide; changing it needs the planner and an amendment-log line.
