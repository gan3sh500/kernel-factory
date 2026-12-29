---
tags:
  - kernels
  - triton
  - cuda
  - pytorch
library_name: kernels
---

# fused-grouped-topk-router

High-performance pure-Triton kernel for **DeepSeek-V3 / Nemotron-3**, built and verified with [kernel-factory](https://github.com/gan3sh500/kernel-factory).

Supports all 3 modes:
- **Inference (`Mode.INFERENCE`)**
- **Training (`Mode.TRAINING`)** — fused Triton backward pass
- **Compile (`Mode.TORCH_COMPILE`)** — `torch.library.custom_op` with `fullgraph=True`

## Benchmark (NVIDIA L4, `bfloat16`, Cold-HBM 256 MB L2 Flush)
- 16.4x infer (0.026 ms) & 10.7x train at 4096x256e, 10.3x decode (6.1 us)

## Verification
Verified against exact PyTorch reference across `float32`, `float16`, and `bfloat16` (forward + backward + `torch.compile(fullgraph=True)`).
