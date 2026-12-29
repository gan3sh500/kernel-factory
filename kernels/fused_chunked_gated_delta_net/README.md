---
tags:
  - kernels
  - triton
  - cuda
  - pytorch
library_name: kernels
---

# fused-chunked-gated-delta-net

High-performance pure-Triton kernel for **Qwen3.5 / Qwen4**, built and verified with [kernel-factory](https://github.com/gan3sh500/kernel-factory).

Supports all 3 modes:
- **Inference (`Mode.INFERENCE`)**
- **Training (`Mode.TRAINING`)** — fused Triton backward pass
- **Compile (`Mode.TORCH_COMPILE`)** — `torch.library.custom_op` with `fullgraph=True`

## Benchmark (NVIDIA L4, `bfloat16`, Cold-HBM 256 MB L2 Flush)
- 1.29x faster than FLA at L=2048 infer (0.318 ms, 2166x vs eager), 1.20x faster than FLA at 32K infer, 2.58x faster than FLA at 2K train

## Verification
Verified against exact PyTorch reference across `float32`, `float16`, and `bfloat16` (forward + backward + `torch.compile(fullgraph=True)`).
