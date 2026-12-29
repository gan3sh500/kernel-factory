---
tags:
  - kernels
  - triton
  - cuda
  - pytorch
library_name: kernels
---

# fused-mrope-3d

High-performance pure-Triton kernel for **Qwen4-VL / LTX-2.5 / Wan2.2**, built and verified with [kernel-factory](https://github.com/gan3sh500/kernel-factory).

Supports all 3 modes:
- **Inference (`Mode.INFERENCE`)**
- **Training (`Mode.TRAINING`)** — fused Triton backward pass
- **Compile (`Mode.TORCH_COMPILE`)** — `torch.library.custom_op` with `fullgraph=True`

## Benchmark (NVIDIA L4, `bfloat16`, Cold-HBM 256 MB L2 Flush)
- 9.0x infer & compile (0.410 ms, 204.8 GB/s = 68.3% L4 peak), 6.5x train

## Verification
Verified against exact PyTorch reference across `float32`, `float16`, and `bfloat16` (forward + backward + `torch.compile(fullgraph=True)`).
