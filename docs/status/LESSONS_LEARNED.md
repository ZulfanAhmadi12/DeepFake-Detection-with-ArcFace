# Lessons learned

Durable lessons only.

## Dependencies and GPU stack

- `insightface` (2.x) depends on CPU `onnxruntime` and GUI `opencv-python`. Installed next to `onnxruntime-gpu` / `opencv-python-headless` they overwrite the same import names, and `onnxruntime.get_available_providers()` silently loses CUDA. Exclude them with `[tool.uv] override-dependencies = ["<pkg>; sys_platform == 'never'"]`.
- `onnxruntime-gpu` 1.32 on Windows needs CUDA 13 DLLs (`cublasLt64_13.dll`, `cudart64_13.dll`) and cuDNN 9. `CUDAExecutionProvider` appears in the available list even when they are missing; check `session.get_providers()` after creating the session to see what actually loaded.

## Extraction

- Build cache paths from the manifest's folder name, never from the full relative path: an absolute path in the manifest otherwise escapes `--cache-dir` (`Path / absolute` discards the left side).
