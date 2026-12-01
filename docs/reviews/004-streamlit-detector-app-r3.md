# Review 004-r3: Streamlit detector app (QA fix)

| Field | Value |
|---|---|
| **Plan** | [`004-streamlit-detector-app`](../plans/004-streamlit-detector-app.md) |
| **Commits reviewed** | `56c7417..3c4f56b` (branch `claude/plan-004-streamlit-detector-app`, one commit, `fix(004): QA`, which fixes QA findings 1 and 2) |
| **Date** | 2026-12-01 |
| **Role** | Reviewer, round 3, in the same reviewer session as r1 and r2. Independence: the lead started this session for review only. It did not write this code (the implementer session did) and did not write plan 004 (the lead/planner did). |
| **Risk tier** | A (plan field; QA finding 1 concerns uploaded videos in memory) |
| **Verdict** | Go to QA (QA may continue to QA passed once Q14 is done) |

## Summary

The fix removes every way the upload could outlive the analysis, on success, on error and on Stop:

- The uploader and the Analyse button now run inside `upload_and_analyse()`, so `upload` is a local variable, not a module global.
- The `on_change` callback is gone. It held a reference to the old script's globals.
- `upload.close()` runs in a `finally` on every script run. Because `UploadedFile` is an `io.BytesIO`, closing it frees its buffer, even if some leftover reference to the object remains.
- `released_upload` still removes the server-side bytes (the r1 #1 fix).

I ran the regression test against the old `app.py` from `56c7417`, where it **fails**, and on `3c4f56b`, where it **passes**. I also tried the error path with a reviewer-only test (unreadable uploads, three times): it fails on `56c7417` and passes on `3c4f56b`.

The r1/r2 fixes are unchanged. `run_analysis`, `temporary_video`, `remove_folder`, `remove_stale_temp` and `released_upload` are untouched by this commit, and the two `finally` blocks (uploader reset, release) moved into the function as they were.

There is one new Low finding: the committed test covers only successful analyses.

## Findings

| # | Severity | File:line | Problem | Rule / requirement | Suggested fix | Status |
|---|---|---|---|---|---|---|
| 9 | Low | `tests/test_app.py` (`test_no_copy_of_the_upload_survives_analyses`) | The regression test runs only successful analyses. The error path (for example an unreadable upload) went through the same leak before the fix: I confirmed this with a temporary reviewer test that failed on `56c7417` and passes on `3c4f56b`, and I deleted that test afterwards. The committed suite would not catch a future change that closes the upload only on success. The Stop path is covered only by construction (`finally`). | Criterion 10 (success, error and Stop); r1 finding 1 test request | Parametrize the test over a valid video and an unreadable payload (for example `b"not a video\n" * 5000` named `.mp4`), with the same `open_copies(...) <= 1` check. Stop cannot be driven from AppTest. A unit test of `upload_and_analyse` is not needed; the existing `KeyboardInterrupt` test of `released_upload` covers the release part. | Fixed in the `docs(004): QA passed` commit (parent `6f1f21e`): the test is parametrized over a valid video and an unreadable payload; both fail on `0224dc8` and pass now. |

### Checked and found correct (no finding)

- **Closing on every run is safe.** Closing in `finally` also happens on runs where Analyse is not pressed. In Streamlit 1.67 the uploader's value is deserialized again (a new `UploadedFile` from the file manager's `bytes`) whenever the browser sends widget states (`session_state.py` `WStates.__getitem__` → `Value(deserialized)`). The Analyse click is such a rerun, so `run_analysis` always gets an open file. `serialize` only reads attributes (`file_id`, `name`, `size`), not the buffer. The AppTest flow (upload, run, then click) exercises exactly this order and passes.
- **No other references.** `run_analysis` does not store `upload`: the `on_progress` closure holds only `bar`, and the `temporary_video` generator ends with its block. Session state still holds only `upload_round` and `outcome`, so the `state.pop("outcome")` on a new upload replaces the old `on_change` behaviour without a callback.
- **The regression test.** `open_copies` counts open `BytesIO` objects of exactly the upload's size after `gc.collect()`, and allows the AppTest harness's own staged copy (`<= 1`). The server-side `bytes` in the file manager are checked separately by the r2 tests `test_released_upload_*` and `test_upload_released_from_streamlit_storage`.
- **QA finding 2 (legend).** Colour and shape use the same `alt.Legend` (`title=None`, `orient="top"`, `symbolOpacity=1`), so Vega-Lite merges them and "this video" shows as the black diamond. This is tested on the chart spec. The § Charts colours are unchanged.
- **Gates re-run in this reviewer worktree (detached at `3c4f56b`):** `ruff check`, `ruff format --check` and `mypy src` pass; `pytest` gives 232 passed, 1 deselected, which matches the implementer.
- **Docs.** The implementer changed only the plan's Status, Implementation commits, E2E slot and QA results, plus the shared status files. r2 findings #7 and #8 are carried as QA findings 4 and 5, as the lead decided.

## Previous round findings

| # | Status after r3 |
|---|---|
| 1–6 (r1) | Closed in r2; still intact. The code paths were not changed by `3c4f56b` except for the move into `upload_and_analyse()`. |
| 7 (r2) | Open, carried (QA finding 4). |
| 8 (r2) | Open, carried (QA finding 5). |

## Notes for QA

- The implementer's Q11 measurement (working set flat over two 97 MB analyses and two Stops) is consistent with this review. No re-run of Q11 is needed for r3.
- Q14 is still with the user.
