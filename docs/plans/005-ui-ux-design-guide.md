# Plan 005: Apply the design guide to the app (UI/UX)

## Status

| Field | Value |
|---|---|
| **Status** | QA passed (2026-12-01; branch `claude/plan-005-ui-ux-design-guide-dfcc24`, not merged) |
| **References** | requirements R14, R9–R11; ADR-002; contract `docs/engineering/design-system.md` (all sections); plan 004 § Copy and § Charts (unchanged unless listed below) |
| **Prerequisites** | plan 004 at QA passed **and merged into develop** (this plan restyles its `app.py`, config and charts) |
| **Implementation commits** | `406c2b8..HEAD` of `claude/plan-005-ui-ux-design-guide-dfcc24` (rebased onto develop `406c2b8`): `81353dd` feat(005) (reviewed as `d240278`/`17f4997` in r1), `b468e30` fix(005) QA fixes (reviewed as `5d0ddb4` in r2), then QA docs commits |
| **Review** | [r1](../reviews/005-ui-ux-design-guide-r1.md): Go to QA; [r2](../reviews/005-ui-ux-design-guide-r2.md): Go to QA (QA finding 1 fix verified). r1 #1 (Low) carried |
| **E2E slot** | released 2026-12-01 (QA ran on localhost:8504; a main-checkout server on 8501 was left alone) |

## Summary

Restyle and reorganise the plan 004 app so it follows the adapted design guide: calm slate-ink theme, a clear top-to-bottom reading order (upload → progress → result → notes → why → about), a neutral probability scale, consistent chart styling, and feedback timing. Behaviour, numbers, privacy handling and existing copy stay the same.

## Concepts (for the user)

A design guide turns "make it look good" into checkable rules: which colour means what, how big each text level is, where things go on the page and how the app reacts while it works. Keeping UI colours away from the chart colours means blue and orange keep one meaning on the whole page: real and deepfake training videos.

## Scope

- In: `.streamlit/config.toml` theme; page structure and component choices in `app.py`; Altair chart config (axes, grid, fonts) shared by all app charts; the probability scale chart; new section headings and the "About this method" text (§ New copy); tests; README screenshot-free description update.
- Out: dark theme, other languages, custom CSS/HTML, logos or images, new analysis features, changes to the pipeline, the model, the upload/temp/release code paths (plan 004 criteria 2–4, 10–12 must keep working unchanged), copy changes other than § New copy.

## Requirements and acceptance criteria

User decisions 2026-12-01: keep the method of the supplied design file, drop its brand (ADR-002); primary colour dark slate ink; source file kept private in `docs/papers/`.

1. **Theme (design guide § 2–4).** `.streamlit/config.toml` `[theme]` sets `base = "light"`, `primaryColor = "#0F172A"`, `backgroundColor = "#FFFFFF"`, `secondaryBackgroundColor = "#F8FAFC"`, `textColor = "#0F172A"`, the font stack of § 3 with no remote font, and the radius and border options closest to § 4 that the installed Streamlit supports (read its docs with `developing-with-streamlit`; record the chosen keys in the plan's Open questions if one is missing). The existing `[server]`, `[browser]`, `[client]` keys are unchanged.
2. **Layout (§ 5).** `st.set_page_config(page_title="Deepfake check", layout="centered")`; no sidebar; sections in the § 5 order with the headings of § New copy. Upload step and result are the only bordered containers.
3. **Primary action and feedback (§ 6–7).** "Analyse video" is the only primary button and is disabled while an analysis runs (no double start). Progress follows § 7; the step text from plan 004 stays; during analysis a caption says closing the tab stops it (§ New copy).
4. **Result block (§ 5–6; R10).** Headline, lean and "estimate, not a verdict" line as in plan 004 § Copy, in `text` ink, no success/error colouring; below them the **probability scale** (§ 6 spec: 0–100 %, three neutral zones at the shown-percent bands, direct zone labels "leans real" / "uncertain" / "leans deepfake", ink marker with the shown percent; alt text; zone edges from the same constants as the lean bands, not retyped); then the download button.
5. **Notes (§ 5–6; R10).** Heading "Notes about this result"; the frames line first; then attention notes as `st.warning` (short video, dropped frames, temp copy left), then the always-shown notes (training caveat, largest face) as plain text with no info icon. Texts unchanged from plan 004 § Copy.
6. **Why this estimate (§ 5–6; R11).** The histogram, feature chart and table move into `st.tabs` labelled per § New copy; the first tab is the histogram. Chart content and colours as plan 004 § Charts.
7. **Chart styling (§ 2, 3, 6).** One shared Altair config function used by every app chart: font stack of § 3, axis labels and titles `#475569`, grid and domain `#E2E8F0`, 12 px labels, no chart border; tooltips kept; each chart has alt text and a table view (the histogram gets a small table of bin counts in an expander).
8. **About this method (§ 5).** A collapsed expander at the bottom with the § New copy text; numbers in it are read from code (training count and CV accuracy from the model meta; paper values from `paper.py`).
9. **Errors (§ 6, § 9).** Errors render in the result's place with `st.error`; texts unchanged; the upload step stays usable.
10. **Accessibility (§ 8).** Every text/background pair used passes WCAG AA (≥ 4.5:1 text, ≥ 3:1 marks and focus) — verified with the dataviz contrast helper or an equivalent script and recorded in QA results; meaning never by colour alone.
11. **Unchanged behaviour.** All plan 004 tests still pass unchanged except tests that assert layout details this plan changes (each such change named in the commit message); upload release, temp cleanup, frame limit and download payload behave exactly as before.
12. **Rules (§ 10).** No `unsafe_allow_html`, no custom CSS, no remote assets, no new colours outside § 2, no blue/orange/violet in UI chrome.
13. **Study later (R13):** the shared chart-config function is added to the README "Study later" list.

**Edge cases:** very low or very high probability (marker at 0 % / 100 % stays inside the scale with its label readable) · shown percent exactly 35 or 65 (marker on a zone edge; zone label from the band rule) · error state (no scale, notes or tabs rendered) · narrow window 768 px (no horizontal page scroll; charts fit the container) · Inter not installed (system font used) · reference table missing (feature tab shows the plan 004 "Reference hidden" text). Draft/inactive items and access revocation: not applicable.

## New copy

Written with `design:ux-copy` in the planner session; added to `app_text.py`.

| Element | Text |
|---|---|
| Header caption (method credit) | Method: Norman & Farid, "Detecting Deepfake Talking Heads from Facial Biometric Anomalies", WACV 2026. |
| Upload step heading | 1. Choose a video |
| Result heading | 2. Result |
| Running caption | Analysing on this computer. Closing this tab stops the analysis. |
| Probability scale alt text | Scale from 0 to 100 percent. This video is at {p} percent, in the "{zone}" zone. |
| Scale zone labels | leans real · uncertain · leans deepfake |
| Notes heading | Notes about this result |
| Why heading | Why this estimate |
| Tab labels | Similarity · 9 measurements · Table |
| Histogram table expander | Show the numbers |
| About expander title | About this method |
| About text | The app finds the largest face in every frame, turns each face into 512 identity numbers with ArcFace, and compares every frame with every other frame. Real faces stay very consistent; face swaps often leave small identity glitches. Nine statistics describe that pattern, and a model trained on {n_train} FaceForensics++ videos turns them into an estimate. In testing it was right about {cv_accuracy} % of the time. It was trained on one face-swap method at one compression level, so other tools, filters or heavy compression can make it less reliable. Your video is analysed on this computer and deleted afterwards. |

## Contract changes

- New contract `docs/engineering/design-system.md` v1.0 and ADR-002 (written with this plan, 2026-12-01).
- Requirement R14 added; `.claude/workflow.md` lists the design guide as a contract file.

## Design and affected files

- `.streamlit/config.toml`: `[theme]` only.
- `app.py`: section order, containers, tabs, expander, disabled button. Keep the plan 004 upload/temp/release structure (`released_upload`, `temporary_video`, the `finally` blocks) intact; move rendering code, not lifecycle code.
- `src/deepfake_detector/app_support.py` (or a new `app_charts.py`): `chart_theme()` shared config and `probability_scale(p_shown)` chart; zone edges from `result.py` band constants.
- `src/deepfake_detector/app_text.py`: § New copy strings.
- Tests: probability scale data (zones from constants, marker at 0/35/65/100, label text); chart config applied to every app chart; AppTest: section order and headings, button disabled while running, tabs present, errors replace the result block, no `unsafe_allow_html` anywhere (grep test); contrast check of the § 2 pairs.
- No new dependencies.

## Risks

- Restructuring `app.py` could break the plan 004 privacy path (upload release, temp cleanup): the reviewer re-checks plan 004 criteria 10–12 and their tests.
- Streamlit theme keys vary by version; missing options are recorded, not worked around with CSS.

**Risk tier:** A — `app.py` holds the uploaded-video handling (temp files, deletion, upload release) listed in `.claude/workflow.md` § Risk tier A, and this plan edits that file.

## Tasks

- [x] T1 theme config + shared chart config + tests (`.streamlit/config.toml`, `app_charts.py`: tokens, `chart_theme()`; `tests/test_app_charts.py`)
- [x] T2 probability scale + tests (`app_charts.probability_scale()`, `scale_zones()`, `scale_marker()`, `scale_alt()`)
- [x] T3 `app.py` layout, tabs, notes, about, disabled button + AppTest (`tests/test_app.py`, plan 005 section)
- [x] T4 README update and "Study later"
- [x] T5 QA in the browser pane

## QA scenarios

Test videos: only FF++ C23 files from `data/ff-c23/`.

| ID | Group | Role / starting data | Steps | Expected result |
|---|---|---|---|---|
| Q1 | Normal | app running, model present | open the page | header, caption, upload step with privacy note; slate theme; no sidebar; no blue/orange/violet outside charts |
| Q2 | Normal | Q1 | analyse `original/006.mp4` | button disabled while running; progress and running caption; then result, scale, download, notes, tabs in § 5 order |
| Q3 | Normal | Q2 | check the scale | marker at the shown percent, in the zone matching the lean text; zone labels visible; alt text present |
| Q4 | Normal | Q2 | open each tab and the "Show the numbers" expander | histogram, feature chart, table; axes grey, grid light; tooltips work |
| Q5 | Variant | app running | analyse `Deepfakes/006_002.mp4` | same layout; probability and lean equal plan 004's result for this file |
| Q6 | Variant | Q2 | open "About this method" | text per § New copy with numbers from the model meta |
| Q7 | Edge case | app running | upload a text file renamed `.mp4` | `st.error` in the result's place; no scale, notes or tabs; upload step usable |
| Q8 | Edge case | window at 768 px width (`resize_window`) | repeat Q2 | no horizontal page scroll; charts fit |
| Q9 | Edge case | Q2 | keyboard only: Tab through the page | visible focus on uploader, button, tabs, expanders, download |
| Q10 | Negative & security | after Q2, Q7 and a Stop mid-analysis | list the system temp dir; check plan 004 privacy tests pass | no leftover temp copy; upload released (plan 004 criteria 10–12 unchanged) |
| Q11 | Negative & security | app running | read network activity / `config.toml`; grep the code for `unsafe_allow_html` and `http` | no remote fonts, scripts or images; no custom HTML/CSS; localhost only, usage stats off |
| Q12 | Negative & security | after QA | `git status --short`, `git ls-files` | nothing under `data/`, `models/`, `reports/`, `docs/papers/` tracked |
| Q13 🔑 | Normal | app running | user analyses a dataset video and looks at the page | user confirms the page is calm, clear and ready for the coursework demo |

## Open questions

| # | Question (implementer) | Answer (planner with the user) |
|---|---|---|
| 1 | Criterion 1 / design guide § 4: Streamlit 1.67 has one radius option for widgets and containers (`theme.baseRadius`, plus `buttonRadius`); there is no separate container radius, so the 12 px container radius cannot be set without CSS. Chosen: `baseRadius = "8px"` for everything (containers too), no CSS. Other keys used: `borderColor`, `linkColor` + `linkUnderline`, `codeTextColor`/`codeBackgroundColor`, `dataframe*`, `headingFontSizes`, and the semantic `blue*`/`yellow*`/`red*`/`green*` text and background colours (st.info → § 2 info, st.warning → warning, st.error → error, st.success → success). Not blocking; answer only if 12 px containers are required. | User 2026-12-01: use one 8 px radius for widgets and containers, no CSS; design guide v1.1 § 4. |

## QA results

**Commit tested:** `17f4997` plus the QA fixes `5d0ddb4` (now `81353dd` + `b468e30` after the rebase onto develop `406c2b8`, same code); every scenario after Q2 ran on the fixed code, and Q2/Q3 were re-run after the fixes. Gates re-run on the final commit after the rebase.
**Automated gates (on the fixes):** lint ✔ (`ruff check`, `ruff format --check`) · type-check ✔ (`mypy src`, `mypy src app.py`) · test ✔ (277 passed, 1 deselected; plan 004 privacy subset 8 passed) · build n.a.
**Environment:** QA app on `localhost:8504` (`uv run streamlit run app.py --server.port 8504`), because a Streamlit server from the main checkout was already listening on 8501; it was not touched. Uploads went through Streamlit's own frontend from a QA-only read-only file server on 127.0.0.1:8600 (three whitelisted files) via `DataTransfer`. Approved skills: `design:accessibility-review`, `design:ux-copy`.

| ID | Result | Short evidence |
|---|---|---|
| Q1 | Passed | Header, method credit, bordered upload step with privacy note; no sidebar, no decoration bar; page colours only slate tokens (the only other colour is Streamlit's hidden skip link, slate when focused). |
| Q2 | Passed | `original/006.mp4`: one `analyse` button disabled for the whole run (sampled every 50 ms), running caption, frame progress; then result, scale, download, notes, tabs in § 5 order (after QA finding 1 fix). |
| Q3 | Passed | 23 % marker in the "leans real" zone, matching the lean text; zone labels readable below the bar (after QA finding 2 fix); alt text names the percent and zone; 0/35/65/100 and the edges are covered by unit tests. |
| Q4 | Passed | Tabs Similarity / 9 measurements / Table; axis labels `#475569` 12 px, grid `#E2E8F0`; histogram tooltip shows from/to/share; "Show the numbers" opens the bin table. |
| Q5 | Passed | `Deepfakes/006_002.mp4`: 50 %, "Uncertain", same layout; equals plan 004's p = 0.4955. |
| Q6 | Passed | About text verbatim per § New copy with 296 videos and 78 % from the model meta. |
| Q7 | Passed | Text file as `junk.mp4`: one `st.error` with the unchanged text inside the result block; no scale, notes or tabs; uploader empty and usable. |
| Q8 | Passed | 768 px: page scroll width = client width (768) in all three tabs; feature chart fits. Also 640 px (about 200 % zoom): no horizontal scroll. |
| Q9 | Passed | Keyboard only: visible ink focus ring on skip link, uploader, download, expanders and tabs (arrow keys switch tabs); disabled Analyse is skipped. |
| Q10 | Passed | After Analyse, a junk upload and a Stop mid-analysis: no `deepfake-check-*` folder in the temp dir; plan 004 privacy tests pass; no file name or path in the server log. After Stop the page keeps the frozen progress bar, running caption and disabled button until the next interaction (review r1 finding 1, carried Low). |
| Q11 | Passed | All requests to localhost:8504 (plus the QA file server); fonts from Streamlit static; no `unsafe_allow_html`, `st.html`, `<style>` or URLs in UI files; `[server]`/`[browser]`/`[client]` unchanged. |
| Q12 | Passed | `git status` shows only plan files; nothing under `data/`, `models/`, `reports/`, `docs/papers/`, `samples/` tracked (all gitignored). |
| Q13 🔑 | Passed | User analysed a dataset video on localhost:8504 and confirmed (2026-12-01): "Q13 confirmed". |

QA findings:

| # | Kind | Scenario | Symptom | Action | Re-review |
|---|---|---|---|---|---|
| 1 | Implementation bug (criterion 3) | Q2 | While an analysis ran, the clicked `analyse` button stayed on the page as a faded but enabled stale element under the disabled copy (`analyse_running`): Streamlit keys elements per widget, so the copy could not replace it until the run ended. AppTest cannot see stale elements. | Fixed in `fix(005): QA`: the click is read from session state before the button is drawn, and the one `analyse` button is drawn disabled; no second key, no callback. Regression test `test_button_disabled_while_the_analysis_runs` now asserts `[("analyse", True)]` (fails on `17f4997`). Live: one disabled button for the whole run. | Yes: done in [r2](../reviews/005-ui-ux-design-guide-r2.md), Go to QA, no new findings. |
| 2 | Implementation bug (criterion 4) | Q3 | At 50 % the marker line covered the "uncertain" zone label. | Fixed in `fix(005): QA`: zone labels sit below the bar, where the marker never reaches (`app_charts.py` layout constants, chart 104 px). Regression test `test_marker_never_covers_a_zone_label` (fails on `17f4997`). | No (chart only). |
| 3 | Carried Low (review r1 #1) | Q10 | After Stop mid-analysis the page keeps the frozen progress bar, running caption and disabled button until the next interaction; no temp copy is left and the upload is released. | Carried (allowed by r1 and r2); for a later plan. | n/a |

Notes (not findings, for the planner):

- Copy (`design:ux-copy`): the intro already names Norman & Farid (WACV 2026) and the new credit caption repeats it; the tab says "9 measurements" while the About text says "Nine statistics". Copy is a contract, left unchanged.
- Accessibility (`design:accessibility-review`): `lang="en"`, `header`/`main` landmarks, every control named, all text pairs at least 4.5:1 (tests). Streamlit's own heading anchors (16 px) and uploader remove/add icons (14-20 px) are small targets; the 44 px target rule is AAA, not AA, and these are Streamlit chrome. The chart toolbar's hover tint is Streamlit's light blue (not themeable without CSS).
