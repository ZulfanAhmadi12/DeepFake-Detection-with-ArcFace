# Review 006-r1: Install guide for Windows and macOS, macOS support, pretrained detector download

| Field | Value |
|---|---|
| **Plan** | [`006-install-guide-macos-and-model-download`](../plans/006-install-guide-macos-and-model-download.md) |
| **Commits reviewed** | `720e515..2e93e2e` (`claude/plan-006-install-guide-macos-and-model-download`; `d87ccc8` T1, `a7c0619` T2, `2e93e2e` T3) |
| **Date** | 2026-12-01 |
| **Role** | Reviewer. Independent: this session was started for review only. It did not write this plan's code (the implementer session did) and did not write the plan (the lead/planner did). |
| **Risk tier** | A (dependencies and GPU stack; model download) |
| **Verdict** | **Go to QA**. Low findings 1–3 may be carried. |

## Summary

The implementation matches criteria 1–8 and feature-spec §6.1. The dependency split is correct:

- CPU `onnxruntime` can only resolve on macOS, so it cannot shadow `onnxruntime-gpu` on Windows or Linux.
- Windows package versions are unchanged.
- The Intel-Mac exclusion and the macOS 15 minimum are both backed by a resolver check, which I repeated.

`detector fetch` downloads through a temp file, checks size and hash before moving the file into place, refuses to overwrite a different file unless `--force` is given, and cleans up on every failure path. `package` never publishes anything.

The main remaining risk is that macOS was checked by lock resolution only. The plan and README say this, and it is on the Needs manual verification list.

`security-review` and `code-review` were not run as skills. I did the same checks by hand (dependency/lock diff, download and integrity path, redirect behaviour, temp-file lifecycle, data leaving the machine, README claims), as the lead allowed.

## Findings

| # | Severity | File:line | Problem | Rule / requirement | Suggested fix | Status |
|---|---|---|---|---|---|---|
| 1 | Low | `src/deepfake_detector/download.py:35` | `urllib.request.urlopen` follows redirects to any host and also allows an https→http downgrade (the default `HTTPRedirectHandler` accepts http, https and ftp targets). GitHub release downloads always redirect (to `release-assets.githubusercontent.com` / `objects.githubusercontent.com`), so redirects cannot be turned off. Integrity is still guaranteed: the size cap (`max_bytes`) and the pinned SHA-256 reject any other content, and the request carries no user data. What is left is defence in depth only: a redirected request can reach a host other than GitHub in plain text. | R16; feature-spec §6.1 ("code refuses a downloaded file whose SHA-256 differs"); lead check "no redirect to other hosts accepted blindly" | Optional: install a redirect handler in `download()` that refuses non-https redirect targets. For the default `BASE_URL`, also restrict redirect hosts to `github.com` and `*.githubusercontent.com`; an explicit `--base-url` stays the user's choice. Add one test with a fake redirect. Or record in the `download.py` docstring that integrity rests on the pinned hash, not on the host. | Fixed in a5d2704 |
| 2 | Low | `src/deepfake_detector/detector.py:124` | `except OSError` also catches local file-system errors from `download()`, for example permission denied or a full disk while writing `models/detector/detector_v1.json.download.part`. In those cases the user is told to "check your internet connection and that the release exists". The underlying error text is included, so this misleads but hides nothing. | Plan criterion 3 edge cases (clear messages); README troubleshooting | Catch `urllib.error.URLError`, `TimeoutError` and `ConnectionError` for the network message. Report other `OSError`s as "could not write \<target folder\> (\<exc\>)". | Fixed in a5d2704 |
| 3 | Low | `README.md` "Install and run" → Windows step 3 | "it continues where it stopped if you run it again": uv keeps packages that finished downloading in its cache, but a package that was cut off mid-download starts again from zero (no byte-range resume). That matters most for the 1.2 GB of NVIDIA wheels this sentence is about. The troubleshooting line "Run `uv sync` again and it continues" has the same wording. | Criterion 5 (nothing promised that was not verified) | Reword to "packages that finished downloading are kept, so running it again skips them". | Fixed in a5d2704 |

No Critical, High or Medium findings.

Checks that passed (evidence):

- **Criterion 1, dependencies.** `pyproject.toml` has `onnxruntime-gpu[cuda,cudnn]` with marker `sys_platform != 'darwin'` and `onnxruntime>=1.32.0,<1.33` with marker `sys_platform == 'darwin'`. The override changed from `sys_platform == 'never'` to the darwin-only entry. A uv override replaces every requirement on `onnxruntime`, including the one from insightface, so on Windows and Linux CPU `onnxruntime` is never installed.
- **Lock file.** In `uv.lock` the only `onnxruntime` wheel is `macosx_14_0_arm64`; the insightface edge is darwin-only. `uv lock --check` passes. Exported `name==version` sets before (720e515) and after differ in nothing (80 = 80 lines, empty diff).
- **Per-platform resolution.** `uv pip compile` results:
  - Windows x64: `onnxruntime-gpu==1.32.0`, no CPU `onnxruntime`.
  - Linux x86_64: same as Windows.
  - macOS arm64 with `MACOSX_DEPLOYMENT_TARGET=15.0 --only-binary :all:`: resolves with `onnxruntime==1.32.0` and no `nvidia-*` or `onnxruntime-gpu`.
  - macOS arm64 with target 14.0 and wheels only: fails on `opencv-python-headless` (justifies "macOS 15 or later").
  - `x86_64-apple-darwin`: fails, with no onnxruntime 1.32 wheel for it (justifies excluding Intel Macs).
- **Criterion 2, runtime.** `faces.FaceModel` calls `preload_cuda_dlls()` only when CUDA was chosen, and `choose_providers` returns `[CPU]` when CUDA is not offered. The new test case covers CoreML + CPU. No pipeline code changed.
- **Criterion 3, pinned values.** `detector.ASSETS`, `REPOSITORY` and `RELEASE_TAG` equal §6.1. `test_pinned_assets_equal_feature_spec_6_1` parses the spec table. `detector verify --root <main checkout>` reports all three local files verified, so the published release will carry exactly the §6.1 bytes.
- **Criterion 3, download behaviour.**
  - Files are written via `<name>.download(.part)`, with the size cap during the download and size + SHA-256 checks before `replace`.
  - A `finally` block removes the temp file.
  - An existing file that is correct is skipped; one that differs is refused without `--force`.
  - With `--force`, the local file is kept if the downloaded file is wrong.
  - The offline and 404 messages name the release page.
  - A plain GET with urllib's default User-Agent; no user data, no query string.
- **Shared helper.** `download()` and `sha256_file()` moved to `download.py` without behaviour change for `weights fetch`: no `max_bytes` cap and the same `.part` cleanup. The progress line now needs a file larger than 10 MB, which buffalo_l is. The pinned `BUFFALO_L_SHA256` check in `weights.fetch` is untouched. The deleted weights test moved to `tests/test_download.py`.
- **Criterion 4, `package`.** Copies only after `verify()`, re-checks each copy, and prints the web-UI steps and release notes with the licence. It has no network code.
- **Criteria 5, 6, 8, README.**
  - Separate PowerShell and zsh blocks; official uv and Homebrew install commands.
  - `brew install libomp`. The xgboost wheel's rpath `/opt/homebrew/opt/libomp/lib` matches Homebrew's Apple-silicon prefix.
  - Measured and estimated sizes are labelled as such, and the Mac is clearly marked "not yet tested on a real Mac".
  - Licences, the retrain pointer and the Study later entry are present.
- **Criterion 7, no data in git.** `dist/` is in `.gitignore`. `git ls-files models data dist` is empty.

## Previous round findings

None (first round).

## Notes for QA

- **Gates re-run by the reviewer at 2e93e2e:** `ruff check` passes, `ruff format --check` passes (75 files), `mypy src` finds no issues (23 files), `pytest` gives 308 passed, 1 deselected. Focused tier-A tests (`test_detector`, `test_download`, `test_dependencies`, `test_weights`, `test_faces`): 51 passed, 1 deselected. These match the implementer's numbers.
- **Q6 / Q8:** after a refused or failed fetch, check that no `*.download` or `*.download.part` file is left in `models/detector/` or `data/features/` (the double suffix is expected while a download runs).
- **Q11:** `detector fetch` and `weights fetch` follow GitHub's redirect to `*.githubusercontent.com`; that host in a network log is expected (finding 1).
- **Q13 🔑:** run it against the real release. This is the only scenario that exercises the real GitHub redirect chain.
- **Mac (Needs manual verification, already listed):**
  - `detector fetch` does not import xgboost, so it works even without libomp.
  - The app imports xgboost at start-up through `training`, so without libomp the page shows xgboost's own load error, which names `brew install libomp`. Confirm the wording on a real Mac.
- **Open question 1** (the app's "model missing" copy names `train`) has been decided: the user said yes, change it in plan 006 (relayed by the lead, 2026-12-01). The implementer will change two texts in `app_text.py` together with any fixes:
  - "model missing" will name `detector fetch` first, with training as the alternative;
  - "model refused" will name `detector fetch --force` or retraining.

  This is not a finding of this round. Check the new texts in r2 or in QA. When they change, the README troubleshooting line "(The message also mentions `train`…)" needs updating too.
