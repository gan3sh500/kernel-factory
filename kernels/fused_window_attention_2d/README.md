---
tags:
  - kernels
  - triton
  - cuda
  - pytorch
library_name: kernels
---

# fused-window-attention-2d

High-performance pure-Triton kernel for **SAM 2 Hiera / Florence-2 DaViT**, built and verified with [kernel-factory](https://github.com/gan3sh500/kernel-factory).

Supports all 3 modes:
- **Inference (`Mode.INFERENCE`)**
- **Training (`Mode.TRAINING`)** — fused Triton backward pass
- **Compile (`Mode.TORCH_COMPILE`)** — `torch.library.custom_op` with `fullgraph=True`

## Benchmark (NVIDIA L4, `bfloat16`, Cold-HBM 256 MB L2 Flush)
- 8.0x op speedup (0.327 ms), 1.40x end-to-end 12-block ViT inference speedup, 1.37x E2E training

## Verification
Verified against exact PyTorch reference across `float32`, `float16`, and `bfloat16` (forward + backward + `torch.compile(fullgraph=True)`).
