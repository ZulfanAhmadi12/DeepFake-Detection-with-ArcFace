# Lessons learned

Durable lessons only.

## Dependencies and GPU stack

- `insightface` (2.x) depends on CPU `onnxruntime` and GUI `opencv-python`. Installed next to `onnxruntime-gpu` / `opencv-python-headless` they overwrite the same import names, and `onnxruntime.get_available_providers()` silently loses CUDA. Exclude them with `[tool.uv] override-dependencies = ["<pkg>; sys_platform == 'never'"]`.
- `onnxruntime-gpu` 1.32 on Windows needs CUDA 13 DLLs (`cublasLt64_13.dll`, `cudart64_13.dll`) and cuDNN 9. `CUDAExecutionProvider` appears in the available list even when they are missing; check `session.get_providers()` after creating the session to see what actually loaded. The fix without a system CUDA install is `onnxruntime-gpu[cuda,cudnn]` plus `onnxruntime.preload_dlls()`; the newest `nvidia-cublas` has no Windows wheel, so `[tool.uv] required-environments` must name win32/AMD64.
- Slow PyPI downloads on this connection are throttled **per connection** (one stream ~10–60 KB/s, 16 parallel byte ranges ~0.7–1.1 MB/s). `pypi.nvidia.com` serves the identical nvidia-* wheels. Recovery that keeps the lock intact: download the files in parallel ranges, check each SHA-256 against `uv.lock`, `uv pip install --no-deps --offline <files>`, then delete the PEP 610 `direct_url.json` from those `nvidia_*.dist-info` folders so `uv sync` treats them as the locked registry installs instead of downloading them again.
- macOS support without a Mac (plan 006): check the locked set with `uv export --frozen --no-hashes --all-groups --no-emit-project > req.txt`, then `MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile req.txt --python-platform aarch64-apple-darwin --python-version 3.11 --no-deps --only-binary :all:`. Without the deployment target uv assumes an older macOS and reports "no usable wheels" (opencv-python-headless 5.1 ships `macosx_15_0` wheels only). onnxruntime 1.32 has no Intel-Mac wheel, and the xgboost macOS wheel links `@rpath/libomp.dylib` (rpath `/opt/homebrew/opt/libomp/lib`) without bundling it, so Macs need `brew install libomp`.
- Measure GPU speed only with the GPU idle (`nvidia-smi`): a running game made the GPU look only ~3× faster than the CPU; idle it is ~9× (19 vs 164 ms/frame).

## Extraction

- FF++ C23 mp4 files keep the `moov` index at the end, so any truncated copy fails to open (no partial decode); QA Q7 cannot produce a half-decodable FF++ file by truncation.
- On this machine the full 300-video extraction takes about an hour on the GPU (~20–25 ms/frame, 154k frames).
- Build cache paths from the manifest's folder name, never from the full relative path: an absolute path in the manifest otherwise escapes `--cache-dir` (`Path / absolute` discards the left side).

## Features and scripts

- `np.var` of a constant float64 sample is not always exactly 0 (e.g. twenty copies of 0.8 give ~1e-33, because the computed mean differs from 0.8 in the last bit). Test "all values equal" when the contract means mathematical variance 0; constant float32-derived similarities (identical embeddings) do give an exact 0.
- On Windows, `Path.read_text()` / `write_text()` without `encoding=` use cp1252: writing `ᵀ` raises mid-write and leaves a truncated file. Pass `encoding="utf-8"` (and an explicit `newline=`) in every helper script that edits repo files.
- QA in a worktree writes `data/features/` and `reports/` into that worktree (gitignored), not into the main checkout. After merging, rerun `featurize` and `figures` in the main checkout before a later plan reads those outputs.
- The largest fake-minus-real variance difference picks pairs whose fakes have a long low-similarity tail. A fake with a clear second bump (e.g. pair 025) can show the paper's Figure 2 effect better, so look through several pairs with `--pairs` before choosing report figures.

## Training and studies

- In a fresh worktree, plain `uv run` re-syncs the environment and stalls on the large NVIDIA wheels. Sync once with `uv sync --locked --no-install-package <each nvidia-* package>`, then run every gate and command with `uv run --no-sync`; training and the studies need no GPU.
- A study that repeats random draws must check for draws that cannot differ (here: 100 % of the training groups). Counting identical runs as independent shrinks the reported std; average within a fold first, then take the std over folds.

## App (Streamlit)

- Streamlit 1.67: `client.showErrorDetails = false` is deprecated and means "stacktrace", so tracebacks still reach the page. Use `"none"` to show only a generic message in the browser and keep details in the console.
- Streamlit's Stop and rerun are `BaseException` subclasses (`ScriptControlException`), so an `except Exception` around the analysis still lets Stop unwind through `finally` and the temp-directory cleanup.
- `st.cache_resource` caches only successful returns: raise inside the cached loader for a missing or refused model, so "fix it, then reload the page" works without a server restart.
- The agent API (`--server.enableAgentApi=true`) cannot drive `st.file_uploader` (`action_unsupported`); test the upload flow with `AppTest` (`at.file_uploader[0].upload(name, bytes)`) or in the browser pane.
- Once the uv cache holds the NVIDIA wheels (any earlier sync on this machine), `uv add` in a fresh worktree installs them from the cache in seconds.
- Streamlit keeps old script runs' module globals reachable (functions decorated with `st.cache_resource`, and widget callbacks in the metadata Streamlit keeps for every old widget key). A top-level `upload = st.file_uploader(...)` therefore keeps a full `BytesIO` copy of every uploaded file alive after the analysis, even once `remove_file` has dropped it from the file manager. Keep uploads as locals inside a function and `close()` them in `finally`; check with the process working set across two large uploads, or `gc.get_objects()` for open `BytesIO` of the upload's size.
- To see the app's "model missing" or "model refused" text in E2E after a model already loaded, restart the server: the cached successful load keeps serving the old model even when the files are moved away (plan 006 QA).
- The built-in browser pane has no file picker: for E2E, serve test files read-only from 127.0.0.1 with CORS and set the uploader's `<input type=file>` through a `DataTransfer` in page JavaScript; the upload then goes through Streamlit's own frontend and upload route.
- Streamlit 1.67 theming without CSS: `st.info` uses the theme's blue palette, so `blueTextColor`/`blueBackgroundColor` turn it neutral; `st.warning` uses the yellow palette. A `font` value like `"Inter, Segoe UI, system-ui, …, sans-serif"` reaches the page as a CSS font stack (Streamlit appends its bundled Source Sans), with no download. There is one radius option (`baseRadius`) for widgets and containers.
- `st.altair_chart(..., width="stretch")` fits the whole chart, axis labels included, into the chart's `height`. Marks placed with fixed pixel `alt.value(...)` positions then overlap the axis; place them on a fixed data scale (`alt.YDatum(v, scale=alt.Scale(domain=[0, 10]))`) so they follow the plot height that remains. Altair `configure_*` on the chart wins over Streamlit's chart theme.
- To show a button as disabled while its own click runs, read the click from `st.session_state[key]` before drawing the button and draw it once with `disabled=True`. Replacing it in an `st.empty()` slot with a disabled copy under another key leaves the clicked button on the page as a faded but enabled stale element until the run ends; AppTest does not show stale elements, so check it in the browser.

## Notebooks

- Library output lands in notebook cells and in any saved copy: onnxruntime's CUDA-fallback `print` carries the computer's hostname and insightface's `FutureWarning` carries the `.venv` path with the user name. Wrap model loading in `contextlib.redirect_stdout` and `warnings.catch_warnings()`. This covers Python-level output only: on macOS/Linux ipykernel also forwards native fd 1/2 writes into the cell (on Windows they go to the kernel console).
- ArcFace on CPU and GPU gives features that differ by up to ~0.13 % relative; for a borderline video that is enough to cross XGBoost splits (FF++ `Deepfakes/006_002`: 50 % GPU vs 43 % CPU). Compare probabilities across machines only on the same device type.
- JupyterLab autosaves outputs into the tracked `.ipynb`, which blocks a rebase; compare cell sources with the committed version before `git restore`, so a presenter's edits are not lost.
