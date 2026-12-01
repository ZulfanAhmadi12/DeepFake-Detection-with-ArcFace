# Design guide: Deepfake check

**Version:** 1.1 (2026-12-01) · **Status:** Accepted (ADR-002) · **Applies to:** the Streamlit app (`app.py`, `.streamlit/config.toml`, charts in the app)

This guide is the UI authority for the app. It adapts the *method* of a corporate internal design system (calm, content-first productivity UI; spacing, type and feedback rules; accessibility) and removes that organisation's brand entirely: no names, logos, brand colours, brand story or "family resemblance". The source file is kept privately in `docs/papers/` (gitignored) and is not a project document; this file is the only design authority.

Decision order when rules collide: `.claude/workflow.md` (non-negotiable rules) → the feature contract (`docs/engineering/feature-spec.md`) → this guide → Streamlit defaults. Plans cite sections of this guide; changes to it go through the planner (it is a contract for implementers).

## 1. Principles

1. **Calm work.** One page, one job: upload a video, read an honest estimate, understand why. Quiet surfaces, strong type hierarchy, no decoration.
2. **Honest result first.** The estimate, its plain-words lean and its limits are read together. Never a bare verdict; never colour that implies "safe" or "danger" for a result.
3. **Progress must be visible.** The user always knows what the app is doing, how far it is, and what to do next.
4. **Privacy is visible.** The page says what happens to the video before the user uploads it, and never shows file paths.
5. **Clarity before density.** Details (charts, numbers) sit one step down, behind clear headings or disclosure, not on the first screen.
6. **Purpose before ornament.** No hero images, illustrations, gradients or animations; every element orients, explains or acts.

## 2. Colour

Light theme only (decision in plan 004 § Charts: the chart pair is validated for light mode). Values are the slate neutral scale plus semantic colours; there are no brand colours.

| Token | Value | Use |
|---|---|---|
| `canvas` | `#FFFFFF` | page background (`theme.backgroundColor`) |
| `surface-subtle` | `#F8FAFC` | secondary background: sidebar, code, input fill (`theme.secondaryBackgroundColor`) |
| `border` | `#E2E8F0` | container borders, dividers, chart grid |
| `border-strong` | `#CBD5E1` | input borders |
| `text` | `#0F172A` | body and headings (`theme.textColor`) |
| `text-secondary` | `#475569` | captions, helper text, axis labels |
| `text-muted` | `#64748B` | tertiary text only, never essential information |
| `primary` | `#0F172A` | primary button, focus, selected states (`theme.primaryColor`): dark slate ink |
| `primary-hover` | `#1E293B` | hover on primary |
| `link` | `#334155` | links (underlined, so not colour alone) |
| `success` | text `#12613E` on `#ECFDF3` | "analysis finished" confirmations only, never a result |
| `warning` | text `#8A3B0B` on `#FFF7ED` | caveats that need attention (short video, many dropped frames, temp copy left) |
| `error` | text `#912018` on `#FEF3F2` | errors that stop the analysis |
| `info` | text `#334155` on `#F1F5F9` | neutral notes; no blue, so it is never read as "real" |

**Data colours (reserved, from plans 002–004):** real `#2a78d6`, deepfake `#eb6834` (validated pair), single-series violet `#6250d6` (never next to blue), "this video" in `text` ink with a label and a distinct shape. UI chrome never uses these four colours, and the result never uses success/error colours.

## 3. Typography

- **Family:** Inter if installed on the machine, otherwise the system sans-serif stack (`"Inter", "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif`). No web-font download at runtime (Non-negotiable rule 1: the app makes no network requests).
- **Scale (Streamlit element → role):** `st.title` page title (28–32 px, 700) · `st.header` section (24 px, 600) · `st.subheader` sub-section (20 px, 600) · body 16 px / 1.5 · `st.caption` 14 px secondary text · chart labels 12 px.
- One `st.title` per page. Section headings in sentence case. Numbers that are compared (percent, frame counts) use tabular figures where the renderer allows.
- No oversized "marketing" text; the probability headline is the only emphasised number and uses heading size, not display size.

## 4. Spacing, shape, elevation

- Spacing on a 4 px scale (4, 8, 12, 16, 24, 32, 48). Use Streamlit's own gaps; add space with layout (columns, containers), not empty markdown lines.
- Radius: 8 px for controls and containers alike (`theme.baseRadius = "8px"`): Streamlit has one radius setting, and a separate 12 px container radius would need custom CSS (§ 10). No pill shapes except Streamlit's own badges.
- Elevation: none. Separate with whitespace first, a 1 px `border` second. Bordered containers (`st.container(border=True)`) only for the upload step and the result; never "a card for every section".

## 5. Page layout

Desktop first (≥ 1200 px), checked at tablet width (768–1199 px); Streamlit `layout="centered"` keeps line length readable. No sidebar navigation (one page). Reading order, top to bottom:

1. **Header:** title, one-sentence purpose, method credit (paper) in a caption.
2. **Upload step** (bordered): accepted types and size limit, privacy note, uploader, primary button.
3. **Progress** (only while running): progress bar plus step text (§ 7).
4. **Result** (bordered): probability headline, lean, "estimate, not a verdict" line, probability scale (§ 6), download button.
5. **Notes about this result:** frames line, then warnings (attention needed) and always-shown notes, in that order.
6. **Why this estimate:** histogram, feature chart and table, behind tabs or expanders so the first screen stays calm.
7. **About this method** (collapsed expander): what the app measures, what it was trained on, limitations, privacy.

Errors replace sections 4–6 and sit where the result would be.

## 6. Components (Streamlit mapping)

| Need | Component | Rules |
|---|---|---|
| Primary action | `st.button(type="primary")` | One primary action per step ("Analyse video"). Disabled while an analysis runs, so it cannot be pressed twice. |
| Secondary action | `st.download_button` (default type) | Verb + object label; help text says what is and isn't included. |
| Upload | `st.file_uploader` | State types, size limit and privacy before selection; never echo a path. |
| Progress | `st.progress` + status text | Determinate when frames are known; never fake percentages. |
| Attention notes | `st.warning` | Icon plus text; short title sentence first. |
| Neutral notes | plain text / `st.caption` list | No info icon merely to decorate. |
| Errors | `st.error` | What happened, why, what to do; no stack traces; app usable afterwards. |
| Disclosure | `st.tabs` / `st.expander` | For charts, tables and method details. |
| Probability scale | Altair horizontal bar 0–100 % | Three zones at the lean bands (below 35, 35–65, above 65 on the shown percent) in neutral greys (`#F1F5F9`, `#E2E8F0`, `#F1F5F9`) with direct zone labels; a `text`-ink marker and label at the shown percent. No red/green, no blue/orange. |
| Charts | Altair, `use_container_width` | Axes, grid and labels in `text-secondary` / `border`; tooltips on marks; a table view next to every chart; alt text. |

## 7. Feedback timing

| Elapsed | Feedback |
|---|---|
| < 100 ms | Button shows pressed/disabled state. |
| > 400 ms | Spinner or progress bar appears. |
| > 2 s | Text names the work in progress ("Finding faces (frame n of m)…"). |
| > 10 s | Determinate progress (frames) and the step name; say that closing the tab stops the analysis. |

No animation beyond Streamlit's own; nothing delays showing a result.

## 8. Accessibility

WCAG 2.1 AA: text contrast ≥ 4.5:1 (all `text`/`text-secondary` pairs above pass on `canvas`), non-text contrast ≥ 3:1, visible keyboard focus (Streamlit default with `primary`), meaning never by colour alone (labels, shapes, icons), alt text and a table view for every chart, page language English.

## 9. Content

English, sentence case, the terms of plan 004 § Copy ("video", "frames", "usable frames", "estimate"). Errors: what happened + why + how to fix. No blame, no jokes, no false reassurance, no words "FAKE"/"REAL" alone. Copy lives in `app_text.py` and changes only through a plan.

## 10. Rules for implementers

- MUST use the tokens above through `.streamlit/config.toml` theme options and Altair config, not hard-coded colours scattered in code.
- MUST keep Non-negotiable rules 1–5: no remote fonts, scripts, images or analytics; no paths or file names on the page.
- MUST NOT inject custom CSS or HTML (`unsafe_allow_html`) unless a plan says so; if a rule cannot be met with Streamlit's own options, ask the planner.
- MUST NOT add logos, illustrations, hero images, gradients, dark theme or new colours.

## Amendment log

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-12-01 | Adapted from a corporate design-system method for this app; brand removed; slate-ink primary; light only (ADR-002). |
| 1.1 | 2026-12-01 | § 4: one 8 px radius for controls and containers (Streamlit has a single radius option; no CSS). User decision, plan 005 open question 1. |
