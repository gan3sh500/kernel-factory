# Kernel Factory — Engineering Learnings

This file is a living knowledge base updated after every kernel benchmark and verification run.
**Agents MUST read this file before writing a new kernel, and append new verified findings after benchmarking.**

---

## 1. Benchmarking, Discovery & Roofline Hygiene
- **Pre-Build In-Tree Framework Audit**: Missing on HF Hub (`kernels-community`) does **not** mean missing in the target framework. Always grep `transformers`, `trl`, `verl`, `peft`, `diffusers`, and `torch.nn.functional` before building (e.g., `trl/kernels/logprob_entropy.py`, `verl/.../lce_cuda.py`, `torchao.optim.AdamW8bit`, and `torch.nn.functional.grouped_mm` already live in-tree). Only build when genuinely missing (like `optim="muon"` in `transformers`) or when the in-tree fallback is a slow Python loop on SM80/SM89 or `fp16`/`fp32` (like `_grouped_mm_fallback`).
- **Always flush L2 cache between timed iterations**: Modern GPUs have huge L2 caches (L4: 48 MB, A100: 40 MB, H100: 50 MB, L40S/G4: 96 MB). Without a 256 MB L2 flush between CUDA events, ~50 MB tensors stay hot in L2 and report misleading >100% HBM bandwidth (e.g., L4 reported 814 GB/s / 271% of its 300 GB/s DRAM peak before flushing, vs. 196.6 GB/s / 65.5% cold-HBM after flushing).
- **Use median of per-iteration CUDA events** (excluding the flush) to eliminate OS/driver jitter.
- **Always log GPU clocks, power draw, and temperature** before and after benchmarking (`nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu`). Low-TDP GPUs (T4: 70W, L4: 72W) can hit their power limit under sustained load.

## 2. Hardware & `torch.compile` Quirks
- **T4 (`sm_75`) & `bfloat16` compilation**: `torch.cuda.is_bf16_supported()` returns `True` on T4 (emulated bf16), but TorchInductor skips `bfloat16` frames and raises `RuntimeError` under `fullgraph=True`. Always gate `fullgraph=True` `bfloat16` tests on **`torch.cuda.get_device_capability()[0] >= 8`** (Ampere+: A100, L4, G4, H100).
- **Triton `tl.dot` on `float32` uses TF32 on Ampere/Ada (L4/A100)**: `tl.dot(fp32, fp32)` defaults to TF32 (~10-bit mantissa, `~5e-4` error). Use `atol=2e-3, rtol=2e-3` for `float32` `tl.dot` verification (or pass `input_precision="ieee"` if strict fp32 is required).
- **Prevent `OutOfResources` (shared memory) across GPUs (T4: 64 KB, L4: 99 KB, A100: 164 KB, H100: 228 KB)**: Always wrap heavy `tl.dot` forward **and** backward kernels in `@triton.autotune` and include at least one conservative `num_stages=1` (and smaller `BLOCK_M/N=32`) config. Triton's autotuner automatically skips configs that exceed the current GPU's shared memory and selects the fastest one that fits.
- **Always ship 3 modes per kernel**:
  1. `Mode.INFERENCE` (forward-only, never writes backward state like `rstd` to HBM).
  2. `Mode.TRAINING` (`torch.autograd.Function` with fused backward).
  3. `Mode.TORCH_COMPILE` (`torch.library.custom_op` + `register_fake`, zero graph breaks).

## 3. High-Impact Triton Optimization Patterns (Targeting 80–90% Peak)
- **Autotune `num_warps` and `num_stages`**: Default `num_warps=4` is often suboptimal for small `BLOCK_SIZE` (e.g. 256–512). Autotune `num_warps` ∈ `{1, 2, 4, 8}` and `num_stages` ∈ `{2, 3}` keyed on shape/flags.
- **Multi-row / persistent grid coarsening (`ROWS_PER_BLOCK`)**: Launching 16k+ tiny blocks (1 group per block) incurs scheduling overhead and reloads 1D weights (`weight`) from memory on every row. Processing 4–8 rows per program loads `weight` **once into registers** and amortizes launch overhead.
- **Streaming eviction hints**: For large streaming tensors (`x`, `gate`) that are read once, use `eviction_policy="evict_first"` so they don't evict reused `weight` tensors from L2.
- **Avoid full-tensor `dw_partial` in backward**: Writing a `(n_rows, hidden_size)` fp32 `dw_partial` tensor to HBM and reducing it in a second kernel adds a huge HBM round-trip. Instead, accumulate `dw` in registers across `ROWS_PER_BLOCK` (or a persistent grid of `num_sms` blocks) and reduce only `(num_blocks, hidden_size)`.
- **Triton autotune + variable-grid partial buffers**: When autotuning `ROWS_PER_BLOCK` with a shared partial-reduction buffer (`dw_partial_ptr`), **always pass `reset_to_zero=["dw_partial_ptr"]`** to `@triton.autotune` — otherwise a smaller `ROWS_PER_BLOCK` trial leaves stale values in higher row indices that corrupt `dw_partial.sum(dim=0)` when a larger `ROWS_PER_BLOCK` wins.
- **Use native `bf16`/`fp16` Tensor Core `tl.dot` (not `fp32` TF32) + `CHUNK_SIZE=64`**: On Ada/Ampere (L4), `bf16` Tensor Cores are 4x faster than TF32 (121 vs 30 TFLOP/s). Cast `tl.dot` inputs to `in_dtype` (`bf16`/`fp16`), accumulate in `fp32`, and store intermediate tensors (`W`, `U`) in `in_dtype` to halve HBM traffic.
- **Never read-modify-write a tensor in-place inside `@triton.autotune`**: Autotune runs multiple configs on the same tensor; in-place accumulation (`out = in + delta` on the same pointer) multiplies the result across trials. Always use separate `in_ptr` and `out_ptr` (or `reset_to_zero`).
- **Eliminate per-token `O(L · D²)` `s_hist` buffers in recurrent backward**: A 537 MB `s_hist` at `L=2048` costs >1 GB of HBM traffic (~4.2 ms on L4). Save only per-chunk states (`O(L/C · D²)`) and use algebraic chunked adjoints (never divide by `1 - beta * ||k||²` to invert states).
- **Split heavy backward kernels + add `num_stages=3` for forward**: Splitting a >100 KB shared-memory backward into 2 lean kernels keeps it safe on L4 (99 KB) and T4 (64 KB), while `num_stages=3` pipelining on forward boosted 32K inference by ~14% (to 1.20x faster than `fla`).
- **Avoid exact clamp/ReLU kink points in `fp16`/`bf16` backward tests**: Over millions of `fp16`/`bf16` elements, random inputs hit exact clamp boundaries (e.g., `±7.0`) where the subgradient is non-unique (`<=` vs `<`). Nudge exact boundary values off the kink in `verify.py` so tests validate real numerical accuracy.
- **L2-swizzled 1D block ordering (`GROUP_M=8`) + `128×64` tiles for GEMMs / symmetric Gram**: For large matmuls (`X @ X^T`, Grouped-GEMM), swizzle 1D `pid` into `GROUP_M=8` groups and include `BLOCK_M=128, BLOCK_K=64, num_stages=3` (alongside a `num_stages=1` safe fallback) + ping-pong `out=` buffers in iterative loops to eliminate per-step allocations.
- **Dedicated single-load GEMV path for small-batch quantized decode (`M <= 4`)**: On W4A16/quantized matmuls, `tl.dot` wastes 15/16 of a `16×64` tile at `M=1`. Dispatch `M <= 4` to a single-byte-load register-unpack GEMV kernel (jumped `B=1` from 31.6x → **82.2x**), and keep Tensor Core `tl.dot` for `M > 4`.

## 4. Recorded Kernel Benchmarks
| Kernel | GPU | Dtype | Shape | Cold-HBM Inference | Bandwidth (% Peak) | Training (fwd+bwd) | Notes |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `mamba_rms_norm_gated` | T4 | fp16 | `(4, 512, 4096)` | 0.2005 ms (12.1x) | 251.0 GB/s (78.4%) | 0.889 ms (8.6x) | Pre-flush (4 MB L2) |
| `mamba_rms_norm_gated` | L4 | fp16 | `(4, 512, 4096)` | 0.2560 ms (7.0x) | 196.6 GB/s (65.5%) | 0.887 ms (7.5x) | Cold-HBM baseline (256 MB L2 flush) |
| `mamba_rms_norm_gated` | L4 | fp16/bf16 | `(4, 512, 4096)` | 0.2519 ms (7.1x) | 199.8 GB/s (66.6%) | **0.669 ms (9.89x)** | `ROWS_PER_BLOCK` + reg-accum `dw` cut training time by 23% |
| `fused_grouped_topk_router` | L4 | bf16 | `4096 × 128e (k=6)` | **0.0307 ms (10.7x)** | 43.7 GB/s (14.6%) | **0.0451 ms (8.1x)** | Latency-bound (15 kernels → 1); compile 11.1x |
| `fused_grouped_topk_router` | L4 | bf16 | `4096 × 256e (k=8)` | **0.0256 ms (16.4x)** | 97.3 GB/s (32.4%) | **0.0430 ms (10.7x)** | DeepSeek-V3 config; zero-bug first run |
| `fused_grouped_topk_router` | L4 | bf16 | `1 × 128e (decode)` | **0.0061 ms (10.3x)** | — | **0.0123 ms (7.0x)** | 6.1 µs vs 63.5 µs eager decode |
| `fused_qk_norm_rope` | L4 | bf16 | `4 × 512, 32q/8k × 128` | **0.220 ms (11.1x)** | 190.5 GB/s (63.5%) | **1.011 ms (8.2x)** | Decode 13.3x (6.1 µs); bf16 dqw needs ULP-aware tol |
| `gated_delta_net` | L4 | bf16 | `4 × 8 × 512 × 64` | **0.605 ms (269.2x)** | — | **2.406 ms (361.8x)** | SRAM-resident state `S` + init/final state; zero-bug |
| `fused_gated_attn_norm` | L4 | bf16 | `4 × 512 × 4096` | **0.225 ms (8.9x)** | **223.5 GB/s (74.5%)** | **0.658 ms (10.5x)** | Zero-bug first run; hit 74.5% L4 peak immediately |
| `fused_softcap_attention` | L4 | bf16 | `2 × 16 × 2048 × 128` | **0.995 ms (39.2x)** | 34.5 TFLOP/s | **5.002 ms (18.9x)** | Compile 44.3x (`0.881 ms`); Gemma-4 softcap |
| `fused_block_sparse_attention` | L4 | bf16 | `2 × 16 × 4096 × 64` | **0.348 ms (299.3x)** | — | **6.433 ms (39.8x)** | Compile 305.6x (`0.341 ms`); 87.5% sparse DSA/QSA |
| `fused_sliding_window_attention` | L4 | bf16 | `2 × 16 × 4096 × 128` (`W=512`) | **1.105 ms (92.4x)** | — | **6.912 ms (37.7x)** | Compile 108.8x (`0.938 ms`); Gemma-4 / gpt-oss-20b |
| `fused_window_attention_2d` | L4 | bf16 | `4 × 64 × 64`, `8h × 64`, `win=8` | **0.327 ms (8.0x)** | — | **1.057 ms (6.6x)** | SAM 2 / Florence-2; **1.40x E2E** on 12-block ViT |
| `fused_adaln_zero` | L4 | bf16 | `2 × 4096 × 3072` | **0.429 ms (9.1x)** | **78.2% L4 peak** | **1.619 ms (5.8x)** | DiT / Qwen-Image-2.1 / LTX-2.5; compile 9.1x |
| `fused_mrope_3d` | L4 | bf16 | `1 × 4096`, `32q/8k × 128` | **0.410 ms (9.0x)** | **68.3% L4 peak** | **1.532 ms (6.5x)** | Qwen4-VL / LTX-2.5 3D RoPE; compile 8.9x |
| `fused_chunked_gated_delta_net` | L4 | bf16 | `4 × 8 × 2048 × 64` | **0.318 ms (2166x)** | — | **0.543 ms (2.6x vs FLA)** | `CHUNK_SIZE=64` + bf16 Tensor Cores: **1.29x faster than FLA (`0.411 ms`)** infer; 1.20x at 32K infer; 0.99x at 32K train |
| `fused_group_norm_silu` | L4 | bf16 | `1 × 256 × 256 × 256` / `512 × 128 × 128` | **0.597 ms (3.9x)** / **0.270 ms (2.9x)** | 56.2% / 62.1% | **1.935 ms (2.8x)** / **0.857 ms (2.5x)** | Zero-bug first run; FLUX / SD3.5 / Wan2.1 / LTX-2.5 VAE |
| `fused_mla_qk_rope` | L4 | bf16 | `1 × 2048 × 32` / Decode `B=1` | **0.468 ms (1.8x)** / **0.0072 ms (6.6x)** | 65.9% (prefill) | **1.877 ms (1.4x)** / **0.0338 ms (11.1x)** | Zero-bug first run; DeepSeek-V3 MLA decoupled RoPE + concat |
| `fused_clamped_swiglu` | L4 | bf16 | `2 × 2048 × 8192` / `2 × 2048 × 2880` | **0.848 ms (14.0x)** / **0.307 ms (13.5x)** | **79.1%** / **76.8%** | **2.290 ms (13.5x)** / **0.824 ms (12.9x)** | gpt-oss-20b/120b; hit 79.1% L4 peak (237.5 GB/s) at 72W TDP |
| `fused_moe_permute` | L4 | bf16 | `4096 × 4096, K=8` / `Decode B=1` | **1.228 ms (10.7x)** / **0.0072 ms (3.4x)** | **82.0%** / — | **3.685 ms (8.3x)** / **0.0184 ms (2.6x)** | Zero-bug first run; DeepSeek-V3 / Qwen3-MoE; `reset_to_zero` prevented autotune bug |
| `fused_snake_activation` | L4 | bf16 | `1 × 256 × 65536` / `512 × 16384` | **0.324 ms (12.6x)** / **0.180 ms (8.2x)** | **69.1%** / 62.1% | **0.757 ms (19.6x)** / **0.412 ms (15.5x)** | Zero-bug first run; DAC / BigVGAN audio codecs; 19.6x training speedup |
| `fused_group_norm_silu_3d` | L4 | bf16 | `1×128×16×128×128` / `256×8×64×64` | **0.932 ms (5.2x)** / **0.184 ms (4.3x)** | **72.0%** / **91.0%** | **2.322 ms (4.7x)** / **0.452 ms (4.7x)** | Zero-bug first run; Wan2.1 / LTX-2.5 3D Video VAE; hit 91.0% L4 peak |
| `fused_moe_grouped_gemm` | L4 | bf16 | `8192 × 256e` / `128e` (`K=1024, N=512`) | **1.632 ms (7.3x)** / **0.955 ms (6.2x)** | — | **4.065 ms (305.5x)** / **2.174 ms (153.4x)** | Zero-bug first run; eliminates 256-expert Python loop in `transformers`/TRL |
| `fused_w4a16_matmul` | L4 | bf16 | `B=1` / `B=16`, `4096 × 14336` | **0.178 ms (82.2x)** / **0.485 ms (30.5x)** | **56.7%** / 21.2% | **0.532 ms (28.5x)** / **0.850 ms (17.9x)** | Single-load byte-unpack GEMV for `M<=4` (2.6x faster than `tl.dot`); Tensor Core `tl.dot` for `M>4` |
| `fused_3d_window_attention` | L4 | bf16 | `1×16×16×32×32×64` / `D=128` | **0.595 ms (10.1x)** / **0.855 ms (9.2x)** | — | **1.694 ms (8.7x)** / **2.541 ms (7.1x)** | Zero-bug first run; Wan2.1 / LTX-2.5 3D Video DiT attention |
| `fused_inkling_relative_attention` | L4 | bf16 | `2 × 16 × 2048 × 128` / `L=1024` | **0.936 ms (46.1x)** / **0.279 ms (39.9x)** | **36.7 TFLOP/s** | **5.101 ms (18.0x)** / **1.218 ms (19.7x)** | Zero-bug first run; Inkling-2 relative attention + learned sinks; compile 49.9x |
| `fused_ergo_squared_relu_norm` | L4 | bf16 | `4096 × 4096` / `4096 × 2048` | **0.293 ms (13.5x)** / **0.146 ms (9.3x)** | **76.4%** / **76.4%** | **0.864 ms (17.2x)** / **0.426 ms (14.8x)** | Zero-bug first run; Amazon-FMR/Ergo 256-expert ReLU² + RMSNorm |
| `fused_ergo_gated_residual` | L4 | bf16 | `4096 × 4096` / Decode `1 × 4096` | **0.716 ms (5.4x)** / **0.0082 ms (4.3x)** | **78.1%** / — | **2.089 ms (6.3x)** / **0.0256 ms (3.1x)** | Zero-bug first run; Amazon-FMR/Ergo gated FP32 residual + RMSNorm |
| `fused_muon_newton_schulz` | L4 | bf16 | `2048 × 4096` / `4096 × 4096` (5 steps) | **5.849 ms (1.55x)** / **26.80 ms (1.52x)** | — | — | L2-swizzled `GROUP_M=8` + `128×64` + ping-pong `addmm`: **1.55x faster than cuBLAS** (at 70.4W TDP) |
| `fused_rl_logp_entropy_kl` | L4 | bf16 | `1024 × 128K` / `512 × 152K` | **1.060 ms (26.1x)** / **0.653 ms (25.5x)** | **82.6%** / **79.4%** | **3.400 ms (22.1x)** / **2.075 ms (21.6x)** | Zero-bug first run; zero `[N, V]` HBM intermediates; hit 82.6% L4 peak at 72W TDP |
| `fused_flow_matching_loss` | L4 | bf16 | `2×16×21×64×64` / `4×16×128×128` | **0.102 ms (2.9x)** / **0.047 ms (2.8x)** | 53.8% / 44.5% | **0.197 ms (2.6x)** / **0.081 ms (2.1x)** | Zero-bug first run; Wan2.1 / FLUX LoRA velocity loss |
| `fused_lora_add` | L4 | bf16 | `4096×4096 r=32` / `4096×14336 r=64` | **0.300 ms (8.7x)** / **1.055 ms (8.6x)** | **75.1%** / **75.0%** | **0.780 ms (5.7x)** / **2.981 ms (5.5x)** | Zero-bug first-draft roofline hit; PEFT / TRL / Diffusers LoRA |
| `fused_cross_entropy_zloss` | L4 | bf16 | `512 × 256K` / `1024 × 100K` | **1.071 ms (22.9x)** / **0.858 ms (20.2x)** | **81.6%** / **79.8%** | **3.726 ms (15.7x)** / **2.993 ms (14.6x)** | Zero-bug first-draft roofline hit; Gemma / OLMo-2; zero `[N, V]` HBM |
| `fused_geglu` | L4 | bf16 | `2×2048×14336` / `2×2048×9216` | **1.466 ms (6.5x)** / **0.963 ms (6.4x)** | **80.1%** / **78.4%** | **3.988 ms (5.8x)** / **2.576 ms (5.8x)** | Zero-bug first-draft roofline hit; Gemma-3/4 / FLUX; hit 80.1% at 72.3W TDP |
| `fused_fp8_block_quant` | L4 | bf16 | `4096 × 7168` / `4096 × 4096` | **0.389 ms (12.6x)** / **0.228 ms (11.9x)** | **76.2%** / **74.2%** | — | DeepSeek-V3 / Qwen3 FP8 E4M3; use `x / scale` + `rtol=0.15` (1 FP8 ULP = 12.5%) |
| `fused_logits_processor` | L4 | bf16 | `32 × 256K` / `32 × 152K` | **0.254 ms (11.9x)** / **0.153 ms (9.6x)** | 64.5% / 63.8% | **0.532 ms (10.7x)** / **0.330 ms (7.7x)** | Zero-bug first run; fused temp + rep + freq penalty for `generate()` |
| `fused_fp8_kv_cache_write` | L4 | bf16 | `4×8×2048×128` / Decode `B=32` | **0.259 ms (8.7x)** / **0.0072 ms (8.0x)** | 65.4% / — | — | Zero-bug first run; on-the-fly FP8 E4M3 KV-cache quant + scatter (2x less KV VRAM) |
| `fused_adamw_8bit` | L4 | bf16 | `64M` / `16M` params | **2.893 ms (26.0x)** / **0.741 ms (25.2x)** | **77.3%** / **75.4%** | — | Pure-Triton 8-bit AdamW (4x less VRAM); `restore_value` required for in-place autotune |
| `fused_topk_topp_sampling` | L4 | bf16 | `32 × 256K` / `32 × 152K` (`K=64`) | **0.295 ms (20.3x)** / **0.214 ms (15.4x)** | — | — | Zero-bug first run; bit-exact top-k + top-p + Gumbel-max (eliminates full-vocab sort) |
| `fused_rope_2d_vit` | L4 | bf16 | `1×24×4096×128` / `4×16×1024×64` | **0.496 ms (9.8x)** / **0.207 ms (4.5x)** | 67.7% / 54.1% | **2.141 ms (6.9x)** / **0.476 ms (5.2x)** | Zero-bug first run; FLUX / SigLIP-2 / Pixtral 2D axial RoPE |
| `fused_mxfp4_moe` | L4 | bf16 | `32e` / `128e 2880×2880` (`GPT-OSS`) | **1.549 ms (43.9x)** / **6.444 ms (42.0x)** | — | **3.246 ms (22.4x)** / **13.702 ms (21.6x)** | On-the-fly E2M1+E8M0 register decode (fwd+bwd dX); **19.5x less VRAM** (`13.5 GB → 0.70 GB`) on L4 (no FP4 HW) |
| `zonos3_gdn` | L4 | bf16 | `4×2048` / `4×512`, `8k/16v×64` (`Zonos3`) | **0.7465 ms (475.5x)** / **0.2058 ms (425.6x)** | — | — | Zero-bug first run; **4.2x–6.5x E2E** vs real `transformers` `Zonos3MiniGatedDeltaNet` (**2.8x–3.2x** vs `torch.compile`) |
| `xlstm_mlstm` | L4 | bf16 | `4×8×2048`, `64×128` (`xLSTM-7B`) | **0.30 ms (51.3x)** / **0.09 ms (47.0x)** | — | **390.2 ms (2.66x 1.32B E2E)** | 3-mode Triton fwd+bwd; **1.75x** 1.32B infer E2E, **2.66x** 1.32B train E2E (`-1.14 GB` VRAM), `CHUNK_SIZE=32, num_stages=1` fits L4/T4 SRAM |

---

## 5. Kernel Discovery Strategies
1. **Real `torch.profiler` Bottleneck Mining**: Profile 5–10 real steps and sort by CUDA self-time & kernel launch count (>5% time or >500 tiny launches).
2. **`torch.compile` Graph-Break Mining**: Run `TORCH_LOGS="graph_breaks"` and target ops where Inductor breaks or fails to fuse.
3. **GitHub Issue Mining**: Search `transformers`, `diffusers`, `trl`, `peft`, `verl` for `"OOM"`, `"slow"`, `"bottleneck"`, `"triton"`.
4. **Diff `vLLM` / `SGLang` / `TransformerEngine` vs. HF Hub `kernels`**: Port battle-tested C++/CUDA ops missing from HF Hub into clean 3-mode Triton kernels.
5. **Day-1 arXiv / HF Daily Papers**: Ship verified 3-mode kernels in week 1 when new architectures land in eager PyTorch.
6. **Outer Training-Loop, Loss & Optimizer Auditing**: Look *outside* `modeling_*.py` into the trainer, loss, and optimizer — RL/alignment losses (PPO/GRPO/DPO log-probs + entropy + KL), next-gen optimizers (Muon Newton-Schulz, 8-bit/quantized optimizers), diffusion flow-matching objectives, and PEFT/LoRA adapter merges.

7. **Conference Award / Research-Thread Monorepos + Kernels**: Target NeurIPS/ICML/ICLR Oral & Best Paper threads whose custom ops are brutally slow in eager PyTorch (e.g., **Differentiable Logic & LUT Networks**: LGN/DiffLogic, CDLGN, DWN; **KANs**: FastKAN/ChebyKAN; **Test-Time Training**: TTT/Titans; **1.58-bit Ternary**: BitNet). Ship a clean HF-compatible monorepo for the whole thread backed by fused Triton HF Hub kernels.
8. **Repo-Specific Hook Diffing (`transformers/integrations/hub_kernels.py`)**: Diff all `@use_kernel_forward_from_hub("<name>")` decorators across `src/transformers/models/*/modeling_*.py` against `hub_kernels.py` to find **unmapped hooks** (e.g., `Zonos3SmallGatedDeltaNet`, `Zonos3MiniGatedDeltaNet`), **commented-out `# TODO` entries** (e.g., `EsmFold2TriangleMultiplication` missing backward), and **inference-only `(Mode.INFERENCE,)` mappings** missing `Mode.TRAINING` (e.g., `WeatherNext2*`).
9. **Timeline-Filtered Maintainer Issue Hunting (`transformers`, `kernels-community`, `diffusers`, `vllm`, `sglang`, `Liger-Kernel`, `fla`, `torchao`)**: Never trust `0 comments` alone — always query `repos/<owner>/<repo>/issues/<num>/timeline` to filter out issues with linked open/closed PRs, and check `author_association` + `created_at`. Prioritize **maintainer-authored Call-To-Action issues** (like `transformers#40170` MXFP4 backward) and `kernels-community` proposal issues (`<kernel>: ...`) to get vouched before opening PRs.
10. **Hardware-Fallback & `.tolist()` Graph-Break Hunting (`SM80/SM89` & `diffusers`)**: Grep `transformers`, `diffusers`, and `torchao` for `get_device_capability`, `sm90`, `_fallback`, and `.tolist()` inside forward/backward paths (e.g., `_grouped_mm_fallback` on SM80/SM89, packed varlen VLM vision attention `torch.split(..., lengths.tolist())`). Always verify **real E2E** impact before proposing an upstream PR.
