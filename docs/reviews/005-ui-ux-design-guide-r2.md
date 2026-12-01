# Review 005-r2: Apply the design guide to the app (QA fix)

| Field | Value |
|---|---|
| **Plan** | [`005-ui-ux-design-guide`](../plans/005-ui-ux-design-guide.md) |
| **Commits reviewed** | `17f4997..5d0ddb4` (branch `claude/plan-005-ui-ux-design-guide-dfcc24`, one code commit, `fix(005): QA`). It fixes QA findings 1 and 2. `17f4997` is r1's `d240278` rebased onto `dcd2811`, with identical code. `811e448` changes only plan and status docs. |
| **Date** | 2026-12-01 |
| **Role** | Reviewer, round 2, in the same reviewer session as r1. Independence: the lead started this session for review only. It did not write this code (the implementer session did) and did not write plan 005 (the lead/planner did). `security-review` and `code-review` were done by hand, as in r1. |
| **Risk tier** | A (plan field; the fix is in `upload_and_analyse()` in `app.py`) |
| **Verdict** | **Go to QA**. QA may continue to QA passed. r1 Low #1 is still open and may be carried. |

## Summary

QA finding 1 was a stale button. The r1 design drew the button into an `st.empty()` slot and then replaced it with a disabled copy under the key `analyse_running`. In the browser, the clicked `analyse` button stayed on the page as a faded but enabled stale element for the whole run.

The fix reads the click from session state before the button is drawn: `clicked = upload is not None and bool(state.get("analyse", False))` (`app.py:260`). It then draws one `analyse` button, disabled while `clicked` is true (`app.py:261`), and returns early when `clicked` is false (`app.py:265`). There is no callback, so plan 004 QA finding 1 stays fixed.

The checks the lead asked for:

- **Lifecycle lines are unchanged.** `git diff 17f4997 5d0ddb4 -- app.py` touches only lines 256–266: the `st.empty()` slot, the button call, the `if not clicked` test and the removed disabled copy. Everything from `st.caption(text.RUNNING_CAPTION)` down is byte-identical:
  - `get_script_run_ctx()` and `released_upload`;
  - `state.outcome = run_analysis(upload)`;
  - both `finally` blocks (`upload_round += 1`, `upload.close()`);
  - `st.rerun()`.

  `run_analysis`, `scored`, `temporary_video` and the rest of `app.py` are not touched. As in r1, two Streamlit calls still sit between the uploader and the `try`; here they are `state.get` and `st.button`. r1 showed that a Stop at that point still closes the upload.
- **The button cannot start a second run.** While the run is going, the only Analyse button on the page is disabled, so the browser cannot send a click. A plain rerun starts nothing: a button's value is only true on the run right after the click. Any leftover click after the run finds `upload is None`, because the uploader key changed.

  I confirmed this with a temporary reviewer test, deleted afterwards. With a patched `analyze_video` call counter: upload then click gave 1 analysis; two plain reruns, still 1; a new upload without a click, still 1; one more click, 2. After each run the page shows one `analyse` button, disabled.
- **The test proves the structure.** In `test_button_disabled_while_the_analysis_runs`, the analysis is stopped mid-run and the page's buttons are then `[("analyse", True)]`. With `app.py` from `17f4997` the test **fails** (reviewer run), and on `5d0ddb4` it passes. AppTest does not keep the browser's stale elements, so the test checks the cause: no second widget under another key. QA's browser re-check covers the symptom itself.

QA finding 2 (the scale's zone labels moved below the bar) was not re-reviewed, as the lead asked. It changes only the y positions and the height in `app_charts.py`, and has a test that fails on `17f4997` according to the implementer.

## Findings

No new findings.

## Previous round findings

| # | Severity | Status after r2 |
|---|---|---|
| 1 | Low | **Still open, may be carried.** The fix doesn't change it. After a Stop mid-analysis, the page still shows the clicked `analyse` button, disabled, and "Analysing on this computer. Closing this tab stops the analysis." (`app.py:261`, `app.py:267`), until the user touches the uploader. This is now the same button rather than a copy, but the run that would redraw it ended early. Nothing is left behind: the same test checks that no temp folder remains and that no outcome is stored. |

## Notes for QA

- **Gates at `5d0ddb4`** (reviewer's detached copy):
  - `ruff check`, `ruff format --check` and `mypy src app.py` pass.
  - `pytest`: 277 passed, 1 deselected. This matches the implementer's claim.
  - Focused tier A tests: `tests/test_app.py`, `test_app_support.py` and `test_app_charts.py`, 86 passed.
- **Re-check of QA finding 1 in the browser:** during the analysis, exactly one Analyse button is visible, and it is disabled. No faded, enabled copy appears. After the result, the button is disabled until a new video is chosen.
- **Q10 (Stop mid-analysis):** record the page state after Stop (r1 #1, carried). Check that no `deepfake-check-*` folder remains.
