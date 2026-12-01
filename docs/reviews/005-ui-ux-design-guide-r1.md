# Review 005-r1: Apply the design guide to the app (UI/UX)

| Field | Value |
|---|---|
| **Plan** | [`005-ui-ux-design-guide`](../plans/005-ui-ux-design-guide.md) |
| **Commits reviewed** | `4dfb614..d240278` (branch `claude/plan-005-ui-ux-design-guide-dfcc24`, one commit, `feat(005)`) |
| **Date** | 2026-12-01 |
| **Role** | Reviewer, round 1. Independence: the lead started this session for review only. It did not write this code (the implementer session did) and did not write plan 005 or the design guide (the lead/planner did). `security-review` and `code-review` were not run as skills: the lead asked for them or for the same checks by hand, and this session did the checks by hand (below). |
| **Risk tier** | A (plan field: `app.py` holds the uploaded-video handling) |
| **Verdict** | **Go to QA**. One Low finding (#1) may be carried. QA watches it in Q10. |

## Summary

The commit follows the plan and the design guide closely.

- **Theme and layout.** The theme uses only § 2 tokens. The page follows the § 5 order, with the upload step and the result as the only bordered containers.
- **Probability scale and charts.** The scale takes its zone edges from `result.LEAN_REAL_BELOW` / `LEAN_DEEPFAKE_ABOVE` and its zone label from `result.lean()`. Every app chart goes through one `chart_theme()`.
- **Copy and dependencies.** All § New copy strings are verbatim. No dependency changed (`pyproject.toml` and `uv.lock` are untouched).
- **Privacy lifecycle.** This was the main risk, and it is unchanged:
  - `run_analysis`, `scored`, `temporary_video`, `released_upload` and both `finally` blocks of `upload_and_analyse()` (uploader reset, `upload.close()`) are the same as in plan 004.
  - Only the uploader moved, into `st.container(border=True)`, together with the button slot.
  - The plan 004 privacy tests pass unchanged.

The one finding is small: after a Stop, the page still shows the running state.

## Findings

| # | Severity | File:line | Problem | Rule / requirement | Suggested fix | Status |
|---|---|---|---|---|---|---|
| 1 | Low | `app.py:264-265` | After a Stop during the analysis, the page keeps showing the disabled "Analyse video" copy and "Analysing on this computer. Closing this tab stops the analysis." The run ended, so no later script call replaces them. The page then says the app is working when it is not, until the user touches the uploader. The new test `test_button_disabled_while_the_analysis_runs` asserts exactly this state after a `StopException`. The temp copy is gone and the upload is released (both checked by that test and by plan 004's tests), so this is a feedback problem, not a privacy one. | Design guide § 1.3 and § 7 (progress must be visible and true); plan 005 criterion 3 | Either accept it (Stop is rare, and the Streamlit status widget shows that nothing is running), or try to clear the slot and the caption when the run ends early. Use `button.empty()` and an `st.empty()` slot for the caption in an `except BaseException: …; raise`, then confirm in QA that a stopped run still renders those calls. Do not add an `on_change`/`on_click` callback: plan 004 removed it for the leak. | Open |

## Checks done by hand (in place of `security-review` / `code-review`)

- **Lifecycle diff (`git diff 4dfb614 d240278 -- app.py`).**
  - Changed: rendering (`show_outcome`, `show_result`, `show_notes`, `show_why`, `show_about`), the container around the uploader, the `st.empty()` button slot, the disabled copy and the running caption.
  - Unchanged: `run_analysis`, `scored`, `released_upload`, `temporary_video`, the `upload_round` reset and `upload.close()`.
  - The download payload call is the same (`result.download_payload(analysis, p, meta, app_version())`). It only moved into the result block.
- **Window between `st.file_uploader` and the `try` that closes the upload.** `button = st.empty()` and the container's exit now run before that `try`. Every Streamlit call can raise Stop/Rerun, so I tested whether a Stop there skips the close. I ran a temporary reviewer test that raised `StopException` from `st.empty()` right after an upload: `UploadedFile.close` was still called, from the object's finaliser when the script frame unwound. The upload is a local with no other reference, which is the plan 004 QA-fix design. **Not a finding.** The test was deleted afterwards.
- **No unsafe HTML or remote assets.**
  - No `unsafe_allow_html`, `st.html`, `<style`, components or `http(s)://` appear in `app.py`, `src/deepfake_detector/app_*.py` or `.streamlit/config.toml`. `test_no_custom_html_css_or_remote_assets` checks the same.
  - The font is a stack with no `fontFaces` entry, so nothing is downloaded.
- **Config.** `[server]`, `[browser]` and `[client]` are byte-identical to `4dfb614`; only `[theme]` changed. Streamlit 1.67 parses the file: `theme.font`, `baseRadius = 8px`, `headingFontSizes`, `server.address = localhost`, `gatherUsageStats = False` and `showErrorDetails = none` all load.
- **Colours.**
  - Every `[theme]` value and every `app_charts` token is a § 2 value. `codeBackgroundColor` and the scale's side zones use `#F1F5F9`, the § 2 info background, as § 6 specifies.
  - The blue palette is set to the neutral info pair, so `st.info` is slate.
  - Chart data colours stay in `figures.py`.
  - No blue, orange or violet appears in UI chrome by source. The rendered page is checked in QA Q1.
- **Contrast (WCAG 2.1, computed independently).**
  - Text pairs:
    - `#0F172A` on `#FFFFFF`, `#F8FAFC`, `#F1F5F9` and `#E2E8F0`: 17.85 / 17.06 / 16.30 / 14.48.
    - `#475569` on the same four: 7.58 / 7.24 / 6.92 / 6.15. This covers the zone labels on the zone fills.
    - `#64748B` on white: 4.76. `#334155` on `#F1F5F9`: 9.45.
    - Warning 7.30, error 7.97, success 7.10.
    - The primary button (white on ink): 17.85.
  - All text pairs pass AA. The ink marker on the zone fills passes the non-text minimum (≥ 14:1).
  - The zone fills themselves are 1.10–1.23:1 against the canvas. That is acceptable: the guide specifies these fills, and the zones are not identified by fill alone (direct text labels plus axis labels at 35 % and 65 %).
- **Copy.** All § New copy strings in `app_text.py` are verbatim. The About text takes its numbers from the meta through `result.training_numbers()`, which the training caveat also uses, so the two cannot drift.
- **Rule 5 (no paths or file names on the page).** The new alt texts and table carry only percentages and bin numbers. Error texts are unchanged.
- **Tests.**
  - Only one existing assertion changed: `at.dataframe[0]` → `at.dataframe[-1]` in `test_result_with_training_reference`. That is a layout detail, named in the commit as criterion 11 allows.
  - No skipped tests. No fixture edits.
  - New tests cover tokens against the config, contrast, the chart style on every chart, the scale at 0/35/65/66/100, section order, errors in the result's place, and the disabled button.

## Open question 1 (radius)

The user settled it after the implementation: design guide v1.1 (`749baac`) sets one 8 px radius for controls and containers with no CSS. That matches the implementation (`baseRadius = "8px"`). The plan's Open questions answer cell is still empty. The planner may fill it in; this does not block anything.

## Notes for QA

- **Gates at `d240278`** (reviewer's detached copy):
  - `ruff check`, `ruff format --check` and `mypy src app.py` pass.
  - `pytest`: 276 passed, 1 deselected. This matches the implementer's claim.
  - Focused tier A tests: `tests/test_app.py`, `test_app_support.py` and `test_app_charts.py`, 85 passed. The privacy subset of `test_app.py` (survive / release / temp / stale / frame limit / too long / download), 6 passed.
- **Q10 (Stop mid-analysis):** record what the page shows after Stop (finding #1). Also list the temp dir. No `deepfake-check-*` folder may remain, and the uploader must not keep the file once the user interacts again.
- **Q1:** look for Streamlit chrome that keeps default colours the theme does not set:
  - the top decoration bar;
  - the running/status widget;
  - the alert icons, since `yellowColor`, `redColor` and `greenColor` are not set, only their text and background.

  None of these may show blue, orange or violet.
- **Q8 (768 px):** the feature chart still uses `width="content"`. Plan 004 carried a Low for mobile chart width. Check for horizontal page scroll in the "9 measurements" tab.
- **Q3:** check that the marker label stays inside the scale at a low or high percent (inward alignment below 6 % / above 94 %). Check the marker at a shown 35 % or 65 % if a dataset video gives one; otherwise rely on the unit tests.
- **Q9:** the focus ring now uses ink `#0F172A` (17.85:1 on white). Confirm it is visible on tabs and expanders.
