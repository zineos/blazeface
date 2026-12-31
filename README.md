# BlazeFace Omni-32 (`v3.0`)

[**Live WebGPU Demo**](https://zineos.github.io/blazeface/) · [**Hugging Face Weights**](https://huggingface.co/neos2008/blazeface-omni) · [**Release `v3.0.0`**](https://github.com/zineos/blazeface/releases/tag/v3.0.0) · [**RFC-0001**](docs/rfcs/0001-blazeface-v2.md)

<p align="center"><img src="docs/assets/showcase_omni32_hero.png" alt="BlazeFace v3.0 Omni-32 Showcase" width="100%"/></p>

Ultra-lightweight single-pass **3D face perception engine** co-designed for persistent GPU megakernels (`MegaRT`), Apple Neural Engine, and browser `WebGPU`. From one packed tensor `[1, 192, H/16, W/16]`, a zero-malloc `128-byte` C11/C++17 decoder outputs **2D boxes, 5 landmarks with 2D Laplace RLE `1σ` uncertainty & occlusion visibility, `6D SO(3)` 3D head pose, and blur** — with native **`O2O NMS-Free`** decoding.

---

## Comparison with Lightweight SOTA (`WIDER FACE val` & `AFLW2000-3D`)

| Model | Params | Artifact Size | WIDER `640×640` (`Easy / Med / Hard`) | WIDER Native `Hard` | `AFLW2000-3D` MAE | Single-Pass Outputs | `NMS-Free` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| RetinaFace-MN0.25 | `0.44M` | `1.7 MB` (FP32) | `87.78 / 81.16 / 47.32` | `73.82` | — | Box + 5pt | No |
| YuNet (OpenCV Zoo) | `0.08M` | `338 KB` (FP32) | `83.40 / 82.40 / 70.80` | `75.03` | — | Box + 5pt | No |
| SCRFD-500M | `0.57M` | `2.5 MB` (FP32) | `90.57 / 88.12 / 68.51` | — | — | Box only | No |
| SCRFD-500M-KPS | `0.57M` | `2.5 MB` (FP32) | `90.97 / 88.44 / 69.49` | — | — | Box + 5pt | No |
| HopeNet *(crop-only 3D pose)* | `23.9M` | `95 MB` (FP32) | — | — | `6.15°` *(GT crop)* | 3D Pose only | — |
| **`Omni-32-Nano` (Ours)** | **`0.23M`** | **`483 KB` (FP16)** / `949 KB` (FP32) | `82.06 / 79.63 / 66.16` | `73.03` | **`6.23°`** *(full frame)* | **Box + 5pt + RLE `1σ` + Vis + 3D Pose + Blur** | **Yes** (`60.47` Hard) |
| **`Omni-32-Apex` (Ours)** | **`0.62M`** | **`1.26 MB` (FP16)** / `2.51 MB` (FP32) | **`90.89 / 87.37 / 70.95`** | **`78.34`** | **`6.28°`** *(full frame)* | **Box + 5pt + RLE `1σ` + Vis + 3D Pose + Blur** | **Yes** (`70.63` Hard) |

- **Hardware Throughput (`640×640`, live `NVIDIA L4` `MegaRT CUDA_SM89` single-stage persistent kernel, `0` HBM spill)**: **`1.98 ms` (`504.6 FPS`)** on `Omni-32-Nano` · **`3.35 ms` (`298.5 FPS`)** on `Omni-32-Apex` · **`130 FPS`** live in Chrome WebGPU.
- **Zero-Leakage 3D Pose**: `AFLW2000-3D` (`1,988` total / `1,965` eligible, `0%` train overlap) is evaluated end-to-end on uncropped images without external face detectors.

---

## Core Highlights

- **32-Channel All-in-One Perception (`128B` C11 ABI)**: Replaces a 2-stage `Detector + 3D Pose / Quality` cascade (`20–100 MB`) with one sub-1.3 MB / sub-500 KB graph and zero runtime heap allocation (`bf_perception_t`).
- **Hall-Adaptive `O2O NMS-Free` & `O2M` Dual Export**: Folded standalone graphs run either pure `NMS-Free` (`70.63%` WIDER Hard @ `640×640`) or quality-calibrated `O2M` (`90.89%` Easy / `78.34%` Native Hard).
- **L2-Resident Persistent Megakernel Co-Design**: Shared Split Selector keeps the full `640×640` activation working set inside L2 SRAM (`spill_hbm_bytes = 0`) across `MegaRT` (`CUDA_SM89` / `16-Core ANE`), `ONNX Runtime`, and `WebGPU`.

---

## Quickstart

```bash
# 1. Build C11/C++17 zero-malloc decoder & install Python package
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
pip install -e .

# 2. Run local zero-server WebGPU 3D Pose & RLE live demo
python -m http.server -d web 8080
```

```python
from contextlib import closing
import numpy as np
from blazeface import DecodeConfig, Session

image_rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
with closing(
    Session.from_onnx("web/model/detector.onnx", decode_config=DecodeConfig(nms_free=True))
) as session:
    perceptions = session.perceive_rgb(image_rgb)
```

---

## Repository Layout & License

- `include/blazeface/abi/schema.h` & `csrc/decode_and_nms.cc` — C11 `64B`/`128B` ABI, inverse packer, & FP64 Gram-Schmidt `SO(3)`.
- `src/blazeface/` — Model-agnostic runtime, ONNX/safetensors folding exporter, & `MegaRT` bridge (`0` Tarjan SCC).
- `workloads/` & `web/` — `Omni-32` training/distillation/evaluation suite & standalone WebGPU/WASM client.
- **License**: Engine, C11 ABI, compiler backend, and WebGPU client are [Apache-2.0](LICENSE); pretrained weights (`WIDER FACE`, `300W-LP`, `WFLW`) follow upstream non-commercial research dataset terms. Legacy 2021 `v1.0` (`PyTorch 1.7 + NCNN`) is archived at tag [`v1.0-legacy-2021`](https://github.com/zineos/blazeface/tree/v1.0-legacy-2021).
