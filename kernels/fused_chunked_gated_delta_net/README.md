---
tags:
  - kernels
  - triton
  - cuda
  - pytorch
library_name: kernels
---

# fused-chunked-gated-delta-net

High-performance pure-Triton chunked WY-representation **Gated DeltaNet** kernel for **Qwen3.5 / Qwen4** (75% of all token-mixing layers), built and verified with [kernel-factory](https://github.com/gan3sh500/kernel-factory).

Supports all 3 modes:
- **Inference (`Mode.INFERENCE`)** — `CHUNK_SIZE=64` native `bf16`/`fp16` Tensor Core `tl.dot`
- **Training (`Mode.TRAINING`)** — zero-`s_hist` parallel 2-stage chunked WY Triton backward (`dq, dk, dv, dg, dbeta`)
- **Compile (`Mode.TORCH_COMPILE`)** — `torch.library.custom_op` with `fullgraph=True`

## Full Benchmarks (NVIDIA L4, `bfloat16`, Cold-HBM 256 MB L2 Flush)

### 1. Head-to-Head vs. `flash-linear-attention` (`fla`) — `B=1, H=8, D=64`
| Sequence Length (`L`) | Mode | Ours | `fla` | Ratio (`fla / ours`) |
| :--- | :--- | ---: | ---: | ---: |
| `L = 2,048` | Inference | 0.1792 ms | **0.1618 ms** | `0.90x` |
| `L = 2,048` | Training (fwd+bwd) | **0.5427 ms** | 1.3998 ms | **2.58x faster** |
| `L = 8,192` | Inference | 0.6410 ms | **0.5765 ms** | `0.90x` |
| `L = 8,192` | Training (fwd+bwd) | 2.5344 ms | **2.1658 ms** | `0.85x` |
| `L = 32,768` *(32K)* | Inference | **2.5487 ms** | 3.0536 ms | **1.20x faster** |
| `L = 32,768` *(32K)* | Training (fwd+bwd) | 10.7931 ms | **10.7121 ms** | `0.99x` *(tied)* |

### 2. Batched Prefill vs. Eager PyTorch & `fla` — `B=4, H=8, D=64`
| Sequence Length (`L`) | Mode | Eager PyTorch | `fla` | **Ours** | vs. Eager | vs. `fla` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `L = 512` | Inference | 170.39 ms | 0.1137 ms | **0.1075 ms** | **1,585x** | **1.06x** |
| `L = 512` | Training (fwd+bwd) | — | 1.3875 ms | **0.3052 ms** | — | **4.55x** |
| `L = 2,048` | Inference | 689.77 ms | 0.4106 ms | **0.3184 ms** | **2,166x** | **1.29x** |
| `L = 2,048` | Training (fwd+bwd) | — | **1.5124 ms** | 1.5370 ms | — | `0.98x` |

## Verification
Verified against exact PyTorch reference across `float32`, `float16`, and `bfloat16` (forward + all 5 backward gradients `dq, dk, dv, dg, dbeta` + `torch.compile(fullgraph=True)`).
