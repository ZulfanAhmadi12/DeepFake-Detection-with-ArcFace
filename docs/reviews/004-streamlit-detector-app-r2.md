# Review 004-r2: Streamlit detector app

| Field | Value |
|---|---|
| **Plan** | [`004-streamlit-detector-app`](../plans/004-streamlit-detector-app.md) |
| **Commits reviewed** | `fd3a977..5ed86d8` (branch `claude/plan-004-streamlit-detector-app`). This holds `b898236`, the feat commit rebased onto develop `fd3a977`, and `5ed86d8`, the fix for the r1 findings. |
| **Date** | 2026-12-01 |
| **Role** | Reviewer, round 2. The same reviewer session as r1. Independence: the lead started this session for review only; it did not write this code (the implementer session did) and did not write plan 004 or the planner answers P1–P4 (the lead/planner did). |
| **Risk tier** | A (plan field) |
| **Verdict** | Go to QA |

## Summary

All six r1 findings are fixed and verified against the code and tests.

- **Upload in Streamlit's memory (#1).** The upload is now removed from Streamlit's server-side storage in a `finally`, so this happens on success, on error and on Stop. Tests check this against the real `MemoryUploadedFileManager`.
- **Temp folder cleanup (#2).** Deleting the temp folder can no longer hide an analysis result or raise an error. It retries once. If it still fails, the page shows the P4 notice. Leftover `deepfake-check-*` folders are deleted when the app first runs.
- **Rebased feat commit.** `b898236` has the same code as the r1 commit `c2b95f7`. `git diff c2b95f7 b898236` touches only the plan and the r1 review file.

The fix commit adds one new Low finding (#7): a failure while copying the upload to disk now ends up on Streamlit's generic error page. There is also one Low note for QA (#8). Neither blocks QA.

The user's approval of `security-review` and `code-review` covers this session and plan 004. Neither skill was run again for this small fix range (about 350 lines, mostly tests). I did the same checks by hand on the changed paths: temp lifecycle, release of the upload, error paths, and logs.

## Findings

| # | Severity | File:line | Problem | Rule / requirement | Suggested fix | Status |
|---|---|---|---|---|---|---|
| 7 | Low | `app.py:86-89`; `src/deepfake_detector/app_support.py:93-99` | The fix moved `upload.seek(0)` and the copy into the temp folder (`shutil.copyfileobj` in `temporary_video`) outside every `except`. In r1, a failure there, such as a full disk or a temp dir without write access, showed the "unreadable" text. Now the `OSError` escapes `run_analysis`, so the page shows Streamlit's generic error instead of a § Copy text. The folder is still deleted, the upload is still released, and the uploader is still reset by the `finally` blocks, so nothing stays behind. On Windows a full disk usually reports `[Errno 28]` without a path. An `open()` failure would put the random temp path, never the user's file name, into the console traceback. | Criterion 9 (each error shows a § Copy text) | Wrap the `with support.temporary_video(...)` block in `try … except OSError: failure = text.ERROR_UNREADABLE`, keeping the existing inner `try` for the analysis. Add one AppTest that patches `shutil.copyfileobj` to raise `OSError`. | Open |
| 8 | Low (note) | `app.py:44-47`, `:186`; `app_support.py:102-106` | `remove_stale_temp()` deletes every `deepfake-check-*` folder in the system temp dir on the first script run of a server. If two app servers run at once, for example QA on 8501 and a second instance on another port, the second server's first page load can delete the folder of an analysis running in the first. On Windows the open video file blocks a full delete, but the analysis may still fail. This only happens with two servers on one machine, which the plan does not support, so no change is required. | Criterion 10 | Optional: skip folders modified in the last few minutes, or document "one app server at a time" in the README. | Open (may be carried) |

## Previous round findings

| # | r1 severity | Verified in `5ed86d8` |
|---|---|---|
| 1 | High | **Closed.** `app.py:198-210`: `support.released_upload(ctx.uploaded_file_mgr, ctx.session_id, upload.file_id)` wraps `run_analysis`. `released_upload` (`app_support.py:113-133`) calls `remove_file` in a `finally`, so it also runs for `BaseException` (Stop). It falls back to `remove_session_files` if a manager lacks `remove_file`. `upload_round += 1` moved into an outer `finally`. Tests: `test_released_upload_after_success`, `test_released_upload_after_error_and_stop` (`RuntimeError` and `KeyboardInterrupt`; the second stands in for Streamlit's `StopException`, also a `BaseException`), `test_released_upload_twice_is_harmless` and the fallback test all use the real `MemoryUploadedFileManager`. `test_upload_released_from_streamlit_storage` (AppTest) checks that the manager holds the file during the analysis and holds nothing afterwards, for both a successful and an unreadable upload. That the internal API was checked on 1.67.0 is stated in the docstring. |
| 2 | Medium | **Closed.** `temporary_video` (`app_support.py:84-99`) uses `mkdtemp`, and `remove_folder` in a `finally` never raises. `remove_folder` retries once after `CLEANUP_WAIT_S` and returns whether the folder is gone. In `app.py` the analysis `try` sits inside the `with`, so a failed cleanup can no longer turn into an error message. `temp_left` leads to `NOTICE_TEMP_LEFT` (P4 text, verbatim), and the result is still shown (`test_temp_left_notice`). `remove_stale_temp` matches only `deepfake-check-*` directories (`test_remove_stale_temp_only_touches_our_folders` leaves a sibling folder alone). It runs once per server through `st.cache_resource`. Retry and "reported, not raised" are tested with a patched `rmtree`, and the block's own exception still comes through. Not covered: if cleanup fails during a Stop, no outcome is set and so no notice is shown. The next start removes the folder, as the P4 text promises, which is acceptable. |
| 3 | Low | **Closed.** `app.py:66-72` catches any other face-model start-up error and shows `ERROR_FACE_MODEL` (P4, verbatim). The `weights verify` subcommand it names exists (`weights.py:160`). The uploader is reset in the `finally` (`test_face_model_start_failure`). |
| 4 | Low | **Closed.** `test_numbers_in_fixed_copy_match_their_constants` ties "200 MB", "6,000", "50", "500" and "4,000", and "0.4" to `MAX_UPLOAD_MB`, `MAX_FRAMES`, `MIN_VALID_FRAMES`, `PAPER_TABLE1` and `SIM_LOW`. The copy text itself is unchanged. |
| 5 | Low | **Closed.** `whole_percent()` (`result.py:38-41`) rounds half up after removing float noise (`round(x*100, 9)`). It is used for both the headline and the CV accuracy. Tests: 0.765 → 77, 0.125 → 13, 0.7649 → 76. |
| 6 | Low (planner) | **Closed** by P1–P3. Criterion 12 now says `"none"`, and `.streamlit/config.toml` already matches. Criterion 6 says the bands apply to the shown percent, with tests at 34/35/65/66. § Copy now has the histogram note, and the code matches it. |

### Checked and found correct (no finding)

- **Copy.** All 36 § Copy strings, including the three P3/P4 rows, appear verbatim in `app_text.py` (checked by script).
- **No new data paths.** Session state still holds only `upload_round` and `outcome`; the only new key is the boolean `temp_left`. `TempVideo` holds the temp path only for the length of the `with` block and is not stored. Nothing new is logged. The user's file name is still used only by `upload_suffix`.
- **Docs.** The implementer changed only the plan's Status, Implementation commits, Review link and Tasks, the r1 Status column, and the shared status files.

## Notes for QA

- **Gates re-run in this reviewer worktree (detached at `5ed86d8`):** `ruff check`, `ruff format --check` and `mypy src` pass, and `pytest` gives 231 passed, 1 deselected. This matches the lead's run.
- **Q11:** in one tab, analyse two large uploads, one of them stopped mid-analysis. The Streamlit process's memory should drop back after each one (finding 1). `%TEMP%\deepfake-check-*` should be empty afterwards (finding 2).
- **Q11 / P4:** to see the notice, keep `video.*` open in another program while an analysis finishes, if that is practical. Otherwise, the AppTest coverage is enough, so mark it Needs manual verification.
- **One app server at a time** during QA (finding 8).
- **Q12/Q13** as in r1: browser network log and `netstat` show localhost only, and the terminal shows no traceback after Q8.
