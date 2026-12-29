# kernel-factory

A CLI (`kf`) and Agent Skill (`skills/kernel-factory/SKILL.md`) for quickly identifying missing operations in Hugging Face `kernels` for popular or newly released models, scaffolding `kernel-builder` projects, verifying numerical accuracy, benchmarking performance, and pushing fast kernels to the Hugging Face Hub.

## Features

- **Discover & Diff (`kf scan`, `kf gaps`)**: Inspect trending or specific Hugging Face models, extract candidate `nn.Module` operations via AST, and cross-reference against `@use_kernel_forward_from_hub` and `kernels-community`.
- **Scaffold (`kf init`)**: Generate a `kernel-builder`-compatible kernel project (`build.toml`, `torch-ext/`, CUDA/Triton source, PyTorch reference, `verify.py`, `bench.py`) with all 3 modes (`Inference`, `Training`, `Compile`).
- **Verify & Benchmark (`kf verify`, `kf bench`)**: Run 3-mode accuracy and cold-HBM (256 MB L2 flush) roofline benchmarks locally (`--runner local`, including inside Colab) or remotely on Hugging Face Jobs GPUs (`--runner hf-jobs`).
- **Build & Push (`kf push`)**: Package via `kernel-builder` and upload to the Hugging Face Hub.
- **Self-Improving Skill**: `skills/kernel-factory/SKILL.md` + `LEARNINGS.md` capture hardware quirks and optimization wins across kernels.

## Benchmarks (NVIDIA L4, Cold-HBM, `bfloat16`)

All kernels are verified across **Inference**, **Training (fwd+bwd)**, and **`torch.compile(fullgraph=True)`**, timed with a **256 MB L2 cache flush** between iterations:

| Kernel | Workload | Eager PyTorch | Inference | Compile (`fullgraph`) | Training (fwd+bwd) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `gated_delta_net` | Prefill `4 × 8 × 512 × 64` (Qwen3.5 / Qwen4) | 162.94 ms | **0.605 ms (269.2x)** | **0.604 ms (269.7x)** | **2.406 ms (361.8x)** |
| `gated_delta_net` | Prefill `4 × 8 × 256 × 64` (Qwen3.5 / Qwen4) | 77.79 ms | **0.315 ms (246.6x)** | **0.315 ms (246.6x)** | **1.242 ms (358.1x)** |
| `fused_gated_attn_norm` | Prefill `4 × 512 × 4096` (Qwen3.5, 74.5% L4 peak) | 2.013 ms | **0.225 ms (8.9x)** | **0.223 ms (9.0x)** | **0.658 ms (10.5x)** |
| `fused_gated_attn_norm` | Decode `1 × 1 × 4096` (Qwen3.5) | 0.034 ms | **0.007 ms (4.7x)** | **0.007 ms (4.7x)** | **0.016 ms (4.7x)** |
| `fused_qk_norm_rope` | Prefill `4 × 512`, GQA `32q/8k × 128` (Qwen3) | 2.449 ms | **0.220 ms (11.1x)** | **0.221 ms (11.1x)** | **1.011 ms (8.2x)** |
| `fused_qk_norm_rope` | Decode `1 × 1`, GQA `32q/8k × 128` (Qwen3) | 0.082 ms | **0.006 ms (13.3x)** | **0.006 ms (13.3x)** | **0.038 ms (33.9x)** |
| `fused_grouped_topk_router` | Prefill `4096 × 256e, k=8` (DeepSeek-V3) | 0.420 ms | **0.026 ms (16.4x)** | **0.027 ms (15.8x)** | **0.043 ms (10.7x)** |
| `fused_grouped_topk_router` | Prefill `4096 × 128e, k=6` (Nemotron-3) | 0.330 ms | **0.031 ms (10.7x)** | **0.030 ms (11.1x)** | **0.045 ms (8.1x)** |
| `fused_grouped_topk_router` | Decode `1 × 128e, k=6` | 0.064 ms | **0.006 ms (10.3x)** | **0.006 ms (10.3x)** | **0.012 ms (7.0x)** |
| `mamba_rms_norm_gated` | `(4, 512, 4096)`, `g=512` | 1.784 ms | **0.252 ms (7.1x)** | **0.254 ms (7.0x)** | **0.670 ms (9.9x)** |

## Quickstart

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Scan trending models for missing kernel ops
kf gaps --trending --limit 10

# Inspect a specific model
kf scan --model Qwen/Qwen2.5-7B-Instruct

# Scaffold a new kernel project
kf init rms_norm --backend triton --model Qwen/Qwen2.5-7B-Instruct --repo-id your-org/rms-norm

# Verify & benchmark locally (or on HF Jobs GPU)
kf verify ./rms_norm --runner local
kf verify ./rms_norm --runner hf-jobs --flavor l4x1
kf bench ./rms_norm --runner hf-jobs --flavor l4x1

# Build & push to Hugging Face Hub
kf push ./rms_norm --repo-id your-org/rms-norm --runner hf-jobs --flavor l4x1
```
