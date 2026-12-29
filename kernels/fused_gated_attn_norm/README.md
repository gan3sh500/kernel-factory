---
tags:
  - kernels
  - triton
  - cuda
  - pytorch
library_name: kernels
---

# fused-gated-attn-norm

High-performance pure-Triton kernel for **Qwen3.5 Gated Attention**, built and verified with [kernel-factory](https://github.com/gan3sh500/kernel-factory).

Supports all 3 modes:
- **Inference (`Mode.INFERENCE`)**
- **Training (`Mode.TRAINING`)** — fused Triton backward pass
- **Compile (`Mode.TORCH_COMPILE`)** — `torch.library.custom_op` with `fullgraph=True`

## Benchmark (NVIDIA L4, `bfloat16`, Cold-HBM 256 MB L2 Flush)
- 8.9x infer (0.225 ms, 223.5 GB/s = 74.5% L4 peak), 9.0x compile, 10.5x train

## Verification
Verified against exact PyTorch reference across `float32`, `float16`, and `bfloat16` (forward + backward + `torch.compile(fullgraph=True)`).
