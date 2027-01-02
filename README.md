<p align="center">
  <img src="assets/logo.webp" alt="kernel-factory logo" width="280" />
</p>

# kernel-factory

A CLI (`kf`) and Agent Skill (`skills/kernel-factory/SKILL.md`) for quickly identifying missing operations in Hugging Face `kernels` for popular or newly released models, scaffolding `kernel-builder` projects, verifying numerical accuracy, benchmarking performance, and pushing fast kernels to the Hugging Face Hub.

## Features

- **Discover & Diff (`kf scan`, `kf gaps`)**: Inspect trending or specific Hugging Face models, extract candidate `nn.Module` operations via AST, and cross-reference against `@use_kernel_forward_from_hub` and `kernels-community`.
- **Scaffold (`kf init`)**: Generate a `kernel-builder`-compatible kernel project (`build.toml`, `torch-ext/`, CUDA/Triton source, PyTorch reference, `verify.py`, `bench.py`) with all 3 modes (`Inference`, `Training`, `Compile`).
- **Verify & Benchmark (`kf verify`, `kf bench`)**: Run 3-mode accuracy and cold-HBM (256 MB L2 flush) roofline benchmarks locally (`--runner local`, including inside Colab) or remotely on Hugging Face Jobs GPUs (`--runner hf-jobs`).
- **Build & Push (`kf push`)**: Package via `kernel-builder` and upload to the Hugging Face Hub.
- **Self-Improving Skill**: `skills/kernel-factory/SKILL.md` + `LEARNINGS.md` capture hardware quirks and optimization wins across kernels.

## End-to-End Model Stack Benchmarks (NVIDIA L4, Cold-HBM, `bfloat16`)

Full multi-layer model stacks using real `cuBLAS` linear projections/MLPs, real Flash SDPA, and real `cuDNN` convolutions (timed with a 256 MB L2 flush between iterations):

| Model Stack | Kernels Applied | Workload | Eager PyTorch | Kernelized | E2E Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Ergo / DeepSeek-V3 MoE** *(4-layer, 128 experts)* | `grouped_topk_router` + `moe_grouped_gemm` + `moe_permute` + `ergo_squared_relu_norm` + `ergo_gated_residual` | Prefill `B=2, L=512` | 236.34 ms | **8.54 ms** | **27.7x** |
| **Ergo / DeepSeek-V3 MoE** *(4-layer, 128 experts)* | Same 5 MoE kernels | Training `B=2, L=512` (fwd+bwd) | 2658.86 ms | **22.67 ms** | **117.3x** |
| **Inkling-2 Relative-Attn** *(6-layer, 2048d)* | `fused_inkling_relative_attention` | Prefill `B=2, L=2048` | 310.58 ms | **60.66 ms** | **5.12x** |
| **Inkling-2 Relative-Attn** *(6-layer, 2048d)* | `fused_inkling_relative_attention` | Training `B=2, L=1024` (fwd+bwd) | 224.19 ms | **94.63 ms** | **2.37x** |
| **BigVGAN / DAC Audio Vocoder** *(6 ResBlocks)* | `fused_snake_activation` | Inference `1×256×65536` | 63.33 ms | **18.00 ms** | **3.52x** |
| **SAM 2 / Florence-2 ViT** *(12-block)* | `fused_window_attention_2d` | Inference `4×64×64` | — | — | **1.40x** |
| **Wan2.1 / LTX-2.5 3D Video DiT** *(8-layer)* | `fused_3d_window_attention` | Inference `1×16×32×32×1024` | 131.84 ms | **100.46 ms** | **1.31x** |
| **Qwen4 3:1 Hybrid Stack** *(8-layer)* | `fused_chunked_gated_delta_net` + `fused_block_sparse_attention` | Prefill `L=1024` / Train `L=512` | 2179.2 / 5644.9 ms | **13.56 / 35.64 ms** | **160.7x / 158.4x** |

## Per-Kernel Benchmarks (NVIDIA L4, Cold-HBM, `bfloat16`)

All kernels are verified across **Inference**, **Training (fwd+bwd)**, and **`torch.compile(fullgraph=True)`**, timed with a **256 MB L2 cache flush** between iterations:

| Kernel | Workload | Eager PyTorch | Inference | Compile (`fullgraph`) | Training (fwd+bwd) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `fused_chunked_gated_delta_net` | Prefill `4 × 8 × 2048 × 64` (Qwen3.5 / Qwen4, **1.29x faster than FLA**) | 689.77 ms | **0.318 ms (2166x)** | **0.318 ms (2166x)** | **0.543 ms (2.6x vs FLA)** |
| `fused_moe_grouped_gemm` | MoE `8192 × 256e` / `128e` (DeepSeek-V3 / Ergo / Qwen3-MoE) | 11.91 / 5.94 ms | **1.632 ms (7.3x)** / **0.955 ms (6.2x)** | **1.633 ms (7.3x)** / **0.952 ms (6.2x)** | **4.065 ms (305.5x)** / **2.174 ms (153.4x)** |
| `fused_inkling_relative_attention` | Inkling-2 `2 × 16 × 2048 × 128` + sinks (**36.7 TFLOP/s**) | 43.11 ms | **0.936 ms (46.1x)** | **0.863 ms (49.9x)** | **5.101 ms (18.0x)** |
| `fused_w4a16_matmul` | W4A16 Decode `B=1` / `B=16`, `4096 × 14336` (QLoRA / Int4) | 14.64 / 14.81 ms | **0.178 ms (82.2x)** / **0.485 ms (30.5x)** | **0.177 ms (82.6x)** / **0.452 ms (32.8x)** | **0.532 ms (28.5x)** / **0.850 ms (17.9x)** |
| `fused_rl_logp_entropy_kl` | RL `1024 × 128K` / `512 × 152K` (PPO/GRPO/`verl`, **82.6% peak**) | 27.68 / 16.66 ms | **1.060 ms (26.1x)** / **0.653 ms (25.5x)** | **1.061 ms (26.1x)** / **0.655 ms (25.4x)** | **3.400 ms (22.1x)** / **2.075 ms (21.6x)** |
| `fused_cross_entropy_zloss` | Loss `512 × 256K` / `1024 × 100K` (Gemma / OLMo-2, **81.6% peak**) | 24.50 / 17.37 ms | **1.071 ms (22.9x)** / **0.858 ms (20.2x)** | **1.073 ms (22.8x)** / **0.858 ms (20.2x)** | **3.726 ms (15.7x)** / **2.993 ms (14.6x)** |
| `fused_lora_add` | PEFT LoRA `4096 × 4096 r=32` / `4096 × 14336 r=64` (**75.1% peak**) | 2.60 / 9.09 ms | **0.300 ms (8.7x)** / **1.055 ms (8.6x)** | **0.300 ms (8.7x)** / **1.047 ms (8.7x)** | **0.780 ms (5.7x)** / **2.981 ms (5.5x)** |
| `fused_geglu` | MLP `2 × 2048 × 14336` / `9216` (Gemma-3/4 / FLUX, **80.1% peak**) | 9.56 / 6.15 ms | **1.466 ms (6.5x)** / **0.963 ms (6.4x)** | **1.466 ms (6.5x)** / **0.963 ms (6.4x)** | **3.988 ms (5.8x)** / **2.576 ms (5.8x)** |
| `fused_fp8_block_quant` | FP8 `4096 × 7168` / `4096 × 4096` (DeepSeek-V3 / Qwen3, **76.2% peak**) | 4.916 / 2.726 ms | **0.389 ms (12.6x)** / **0.228 ms (11.9x)** | **0.390 ms (12.6x)** / **0.228 ms (11.9x)** | — |
| `fused_logits_processor` | Decode `B=32, V=256K` / `152K` (`generate()` temp+rep+freq) | 3.021 / 1.464 ms | **0.254 ms (11.9x)** / **0.153 ms (9.6x)** | **0.256 ms (11.8x)** / **0.154 ms (9.5x)** | **0.532 ms (10.7x)** / **0.330 ms (7.7x)** |
| `fused_fp8_kv_cache_write` | FP8 KV Prefill `4×8×2048` / Decode `B=32` (halves KV VRAM) | 2.259 / 0.057 ms | **0.259 ms (8.7x)** / **0.007 ms (8.0x)** | **0.259 ms (8.7x)** / **0.007 ms (8.0x)** | — |
| `fused_adamw_8bit` | 8-Bit AdamW `64M` / `16M` params (**4x less VRAM, 77.3% peak**) | 75.31 / 18.70 ms | **2.893 ms (26.0x)** / **0.741 ms (25.2x)** | **2.892 ms (26.0x)** / **0.739 ms (25.3x)** | — |
| `fused_topk_topp_sampling` | Nucleus Sample `B=32, V=256K` / `152K` (`generate()`) | 5.973 / 3.295 ms | **0.295 ms (20.3x)** / **0.214 ms (15.4x)** | **0.292 ms (20.5x)** / **0.214 ms (15.4x)** | — |
| `fused_rope_2d_vit` | 2D Axial RoPE `64×64, 24h` / `32×32, 16h` (FLUX / SigLIP-2) | 4.852 / 0.940 ms | **0.496 ms (9.8x)** / **0.207 ms (4.5x)** | **0.494 ms (9.8x)** / **0.207 ms (4.5x)** | **2.141 ms (6.9x)** / **0.476 ms (5.2x)** |
| `fused_mxfp4_moe` | GPT-OSS MXFP4 MoE `32e` / `128e × 2880×2880` (19.8x less VRAM) | 68.14 / 270.94 ms | **1.064 ms (64.0x)** / **4.510 ms (60.1x)** | **1.288 ms (52.9x)** / **4.148 ms (65.3x)** | **2.069 ms (35.2x)** / **8.960 ms (33.1x)** |
| `zonos3_gdn` | Zonos3 GatedDeltaNet `4×2048` / `4×512`, `8k/16v×64` (1.5x less train VRAM) | 17.39 / 5.02 ms | **4.15 ms (4.2x)** / **0.82 ms (6.1x)** | **4.23 ms (4.1x)** / **0.77 ms (6.5x)** | **20.72 ms (7.1x)** / **5.22 ms (4.6x)** |
| `xlstm_mlstm` | xLSTM-7B mLSTM `4×8×2048` / `512` (1.32B E2E: **1.75x** inf / **3.35x** train, **1.11x** vs compile, `-990 MB`) | 15.18 / 4.38 ms | **0.30 ms (51.3x)** / **0.09 ms (47.0x)** | **0.43 ms (35.3x)** / **0.20 ms (21.9x)** | **309.7 ms (3.35x / 1.11x vs comp)** |
| `fused_muon_newton_schulz` | Muon 5-step `2048×4096` / `4096×4096` (Symmetric Gram, **beats cuBLAS**) | 9.04 / 40.64 ms | **5.849 ms (1.55x)** / **26.80 ms (1.52x)** | **5.851 ms (1.55x)** / **26.18 ms (1.55x)** | — |
| `fused_flow_matching_loss` | Diffusion `2×16×21×64×64` / `4×16×128×128` (Wan2.1 / FLUX) | 0.294 / 0.131 ms | **0.102 ms (2.9x)** / **0.047 ms (2.8x)** | **0.102 ms (2.9x)** / **0.047 ms (2.8x)** | **0.197 ms (2.6x)** / **0.081 ms (2.1x)** |
| `fused_3d_window_attention` | Video DiT `1×16×16×32×32×64` (Wan2.1 / LTX-2.5) | 5.984 ms | **0.595 ms (10.1x)** | **0.597 ms (10.0x)** | **1.694 ms (8.7x)** |
| `fused_ergo_squared_relu_norm` | Ergo `4096 × 4096` / `2048` (**76.4% L4 peak**) | 3.968 / 1.365 ms | **0.293 ms (13.5x)** / **0.146 ms (9.3x)** | **0.292 ms (13.6x)** / **0.145 ms (9.4x)** | **0.864 ms (17.2x)** / **0.426 ms (14.8x)** |
| `fused_ergo_gated_residual` | Ergo FP32 Res `4096 × 4096` / Decode `B=1` (**78.1% peak**) | 3.840 / 0.035 ms | **0.716 ms (5.4x)** / **0.008 ms (4.3x)** | **0.715 ms (5.4x)** / **0.008 ms (4.3x)** | **2.089 ms (6.3x)** / **0.026 ms (3.1x)** |
| `fused_block_sparse_attention` | `2 × 16 × 4096 × 64`, 87.5% sparse (DeepSeek-V3.2 / Qwen4) | 104.20 ms | **0.348 ms (299.3x)** | **0.341 ms (305.6x)** | **6.433 ms (39.8x)** |
| `fused_sliding_window_attention` | `2 × 16 × 4096 × 128`, `W=512` (Gemma-4 / gpt-oss-20b) | 102.05 ms | **1.105 ms (92.4x)** | **0.938 ms (108.8x)** | **6.912 ms (37.7x)** |
| `fused_softcap_attention` | `2 × 16 × 2048 × 128`, cap=50 (Gemma-4, 34.5 TFLOP/s) | 38.99 ms | **0.995 ms (39.2x)** | **0.881 ms (44.3x)** | **5.002 ms (18.9x)** |
| `gated_delta_net` | Recurrent `4 × 8 × 512 × 64` (Qwen3.5 / Qwen4) | 162.94 ms | **0.605 ms (269.2x)** | **0.604 ms (269.7x)** | **2.406 ms (361.8x)** |
| `fused_adaln_zero` | DiT `2 × 4096 × 3072` (Qwen-Image-2.1 / LTX-2.5, **78.2% L4 peak**) | 3.908 ms | **0.429 ms (9.1x)** | **0.428 ms (9.1x)** | **1.619 ms (5.8x)** |
| `fused_mrope_3d` | VLM/Video `1 × 4096`, `32q/8k × 128` (Qwen4-VL / LTX-2.5) | 3.672 ms | **0.410 ms (9.0x)** | **0.411 ms (8.9x)** | **1.532 ms (6.5x)** |
| `fused_window_attention_2d` | SAM 2 / Florence-2 `4 × 64 × 64`, `8h × 64`, `win=8` (**1.40x E2E ViT**) | 2.620 ms | **0.327 ms (8.0x)** | **0.328 ms (8.0x)** | **1.057 ms (6.6x)** |
| `fused_gated_attn_norm` | Prefill `4 × 512 × 4096` (Qwen3.5, **74.5% L4 peak**) | 2.013 ms | **0.225 ms (8.9x)** | **0.223 ms (9.0x)** | **0.658 ms (10.5x)** |
| `fused_qk_norm_rope` | Prefill `4 × 512`, GQA `32q/8k × 128` (Qwen3) | 2.449 ms | **0.220 ms (11.1x)** | **0.221 ms (11.1x)** | **1.011 ms (8.2x)** |
| `fused_grouped_topk_router` | Prefill `4096 × 256e, k=8` (DeepSeek-V3 / Nemotron-3) | 0.420 ms | **0.026 ms (16.4x)** | **0.027 ms (15.8x)** | **0.043 ms (10.7x)** |
| `fused_clamped_swiglu` | MoE `2 × 2048 × 8192` (gpt-oss-20b / 120b, **79.1% L4 peak**) | 11.846 ms | **0.848 ms (14.0x)** | **0.846 ms (14.0x)** | **2.290 ms (13.5x)** |
| `fused_snake_activation` | Audio `1 × 256 × 65536` / `512 × 16384` (DAC / BigVGAN) | 4.080 / 1.472 ms | **0.324 ms (12.6x)** / **0.180 ms (8.2x)** | **0.325 ms (12.6x)** / **0.180 ms (8.2x)** | **0.757 ms (19.6x)** / **0.412 ms (15.5x)** |
| `fused_moe_permute` | MoE `4096 × 4096, K=8` (DeepSeek-V3 / Qwen3-MoE, **82.0% L4 peak**) | 13.137 ms | **1.228 ms (10.7x)** | **1.230 ms (10.7x)** | **3.685 ms (8.3x)** |
| `fused_group_norm_silu_3d` | Video VAE `1×128×16×128×128` / `256×8×64×64` (LTX-2.5 / Wan2.1, **91% peak**) | 4.812 / 0.800 ms | **0.932 ms (5.2x)** / **0.184 ms (4.3x)** | **0.932 ms (5.2x)** / **0.184 ms (4.3x)** | **2.322 ms (4.7x)** / **0.452 ms (4.7x)** |
| `fused_group_norm_silu` | VAE `1 × 256 × 256 × 256` (FLUX / SD3.5 / Wan2.1 / LTX-2.5) | 2.340 ms | **0.597 ms (3.9x)** | **0.597 ms (3.9x)** | **1.935 ms (2.8x)** |
| `fused_mla_qk_rope` | MLA Decode `1 × 1 × 32 × (128+64)` / Prefill `L=2048` (DeepSeek-V3) | 0.047 / 0.832 ms | **0.007 ms (6.6x)** / **0.468 ms (1.8x)** | **0.007 ms (6.6x)** / **0.468 ms (1.8x)** | **0.034 ms (11.1x)** / **1.877 ms (1.4x)** |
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

# Static CPU-side GPU perf lint, SMEM/occupancy estimate & PTX audit (<50ms, no GPU needed)
kf lint ./rms_norm --gpu l4 --strict

# Verify & benchmark locally (or on HF Jobs GPU)
kf verify ./rms_norm --runner local
kf verify ./rms_norm --runner hf-jobs --flavor l4x1
kf bench ./rms_norm --runner hf-jobs --flavor l4x1

# Build & push to Hugging Face Hub
kf push ./rms_norm --repo-id your-org/rms-norm --runner hf-jobs --flavor l4x1
```
