# ADR-001: InsightFace buffalo_l for face detection, head pose and ArcFace

- **Status:** Accepted (user, 2026-11-29)
- **Changed by:** Amendment 1 (2026-11-30, plan 001 P2/P3)

## Context

The paper uses Dlib for face detection, Dlib + OpenCV solvePnP for head pose, MediaPipe Holistic for occlusion, and ArcFace for 512-D embeddings. Dlib is hard to build on Windows and slow on CPU; the machine has an RTX 5070 Ti (Blackwell, 12 GB).

## Decision

Use the InsightFace Python package with the `buffalo_l` model pack, run through onnxruntime (GPU provider when available, CPU fallback):

- detection: SCRFD-10G (`det_10g.onnx`), largest face per frame;
- head pose: the pack's 3D 68-landmark model (`1k3d68.onnx`), giving pitch, yaw, roll in degrees;
- embedding: ArcFace ResNet-50 trained on WebFace600K (`w600k_r50.onnx`), 512-D, L2-normalised.

Source: `https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip` (288,621,354 bytes). GitHub publishes no digest for this asset; the SHA-256 is pinned at first download (plan 001) and recorded in `docs/engineering/feature-spec.md` §6.

## Deviations from the paper

1. SCRFD instead of Dlib for detection; landmark-based pose instead of solvePnP on Dlib landmarks. Same thresholds.
2. **Occlusion check (MediaPipe Holistic) is not implemented in plan 001.** Frames are dropped only for no face, low detection score or pose. A later plan may add it; the results report names this deviation.

## Consequences

- Pretrained weights are licensed for **non-commercial research only** (InsightFace README). Acceptable for coursework; the app must not be offered commercially.
- Weights live in `models/buffalo_l/` (gitignored) and are verified against the pinned SHA-256 before use.
- Dependencies: `insightface`, `onnxruntime-gpu` (or `onnxruntime` on CPU), `opencv-python-headless`, `numpy`. GPU support on Blackwell depends on the onnxruntime CUDA build; CPU fallback is required.

## Amendment 1 (user, 2026-11-30; plan 001 P2, P3)

- **Versions:** PyPI resolves `insightface` 2.1 (not 0.7.x). Accepted: it loads the same buffalo_l files offline. `det_size=(640, 640)` is passed explicitly; faces below InsightFace's candidate threshold 0.5 count as `no_face` (feature-spec §2). `insightface`'s own `onnxruntime` (CPU) and `opencv-python` (GUI) dependencies are excluded via `[tool.uv] override-dependencies` so they cannot shadow `onnxruntime-gpu` and `opencv-python-headless`.
- **GPU:** the user chose to enable the GPU in plan 001. No system CUDA install: the CUDA 13 runtime libraries come from NVIDIA's pip wheels (`nvidia-cuda-runtime`, `nvidia-cublas`, `nvidia-cudnn` for CUDA 13 / cuDNN 9, plus whatever else onnxruntime-gpu 1.32 reports missing, e.g. `nvidia-cufft`, `nvidia-curand`), loaded before session creation (for example `onnxruntime.preload_dlls()`). Exact package names and versions are recorded in the plan 001 implementation commit. CPU fallback stays.
