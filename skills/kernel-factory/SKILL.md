---
name: kernel-factory
description: Identify missing Hugging Face kernel operations in popular/new models, scaffold kernel-builder projects, write and optimize fast Triton/CUDA kernels, verify numerical accuracy, benchmark performance, and push to the Hugging Face Hub.
---

# Kernel Factory Skill

Use the `kf` CLI (installed from `kernel-factory`) to discover missing Hugging Face kernels, implement and optimize them, and publish verified kernels to the Hub.

> **IMPORTANT — Self-Improvement Rule:**
> 1. **Before writing any kernel**, read `skills/kernel-factory/LEARNINGS.md` to apply all proven optimization patterns, roofline rules, and hardware quirks.
> 2. **After verifying & benchmarking**, append any new findings (roofline numbers, winning configs, hardware gotchas, failed ideas) to `skills/kernel-factory/LEARNINGS.md` so future kernels improve from past experience.
> 3. **Before opening any upstream PR** (`transformers`, `diffusers`, `peft`, `trl`, `verl`), read and follow `skills/kernel-factory/PR_CHECK.md` (check open issues/PRs, respect pure-PyTorch vs. HF Kernels Hub boundaries, verify real E2E impact, and align with maintainers first).

## Workflow

### 1. Discover Missing Operations
Run gap analysis in JSON mode so you can inspect exact model coverage and priorities:

```bash
kf gaps --trending --limit 10 --json
# Or inspect a specific new model:
kf scan --model <org/model-name> --json
```

Pick the highest-priority `status: "missing"` operation (or `"hub_exists_not_wired"` if the user wants to wire an existing kernel with `@use_kernel_forward_from_hub`).
**Pre-Build Audit Gate (Mandatory before scaffolding):**
1. **Hub-wide check**: Verify across all HF Hub repos tagged `kernels` (not just `kernels-community`), plus `liger-kernel`, `fla`, and `flash-attn`.
2. **In-tree framework check**: Grep the target framework repo(s) (`transformers`, `trl`, `verl`, `peft`, `diffusers`, `torch.nn.functional`) for existing in-tree Triton/CUDA kernels or native PyTorch ops (e.g., `trl/kernels/`, `verl/workers/kernel/`, `transformers/integrations/moe.py`, `torchao.optim`). Only proceed if the op is genuinely missing **or** its in-tree fallback is a slow Python loop on common hardware/dtypes (e.g., `_grouped_mm_fallback` on SM80/SM89 or `fp16`/`fp32`).
3. **Exact Algorithmic Upgrades (Paper-to-Kernel Gap Check)**: Actively search recent publications for **exact** (mathematically equivalent up to FP rounding) algorithmic speedups or memory reductions (e.g., fused `lm_head` + online-softmax loss/CCE, SonicMoE activation recomputation, 2-pass chunk-parallel WY/mLSTM backward, Split-KV Flash-Decoding, Gram Newton-Schulz) and check whether `kernels-community`, `liger-kernel`, `fla`, `flash-attn`, or PyTorch core (`torchtitan`/`torch.optim`) already include them — and whether existing kernels actually run on `sm_80`/`sm_89` without Hopper-only passes.

### 2. Scaffold the Kernel Project
```bash
kf init <op_name> --backend triton --model <org/model-name> --repo-id <your-org/op-name>
```
This creates:
- `build.toml` (`kernel-builder` configuration)
- `torch-ext/<op_name>/__init__.py` (kernel implementation)
- `reference.py` (PyTorch reference forward + test shapes/dtypes)
- `verify.py` (accuracy harness emitting JSON)
- `bench.py` (latency benchmark harness emitting JSON)

### 3. Implement Reference & 3 Kernel Modes (First-Draft Roofline Quality)
Always prepare **3 versions** of every kernel so it works across all Hugging Face `kernels` modes, and **apply every applicable optimization from `LEARNINGS.md` Section 3 on the very first draft** (do not start with a naive un-tuned kernel):
- L2-swizzled `GROUP_M=8` + `128×64, num_stages=3` tiles for GEMMs (with `num_stages=1` safe fallback).
- Dedicated single-load GEMV path for `M <= 4` on quantized/decode matmuls; Tensor Core `tl.dot` for `M > 4`.
- `ROWS_PER_BLOCK` grid coarsening + register-accumulated `dw` + `reset_to_zero=[...]` on variable-grid partial buffers.
- `eviction_policy="evict_first"` on streaming tensors and `SAVE_STATS: tl.constexpr` so Inference skips backward writes.

1. **Inference (`Mode.INFERENCE`)**: Forward-only kernel (do not write backward state to HBM).
2. **Training (`Mode.TRAINING`)**: Forward + fused backward via `torch.autograd.Function`.
3. **Compile (`Mode.TORCH_COMPILE`)**: `torch.library.custom_op` + `register_fake` wrapper so `torch.compile(fullgraph=True)` has zero graph breaks.

Copy the exact PyTorch `forward` logic from the target model into `reference.py` and add realistic shapes from `config.json` (plus decode/edge cases across `fp16`/`bf16`/`fp32`).

### 4. Static CPU Lint, Verify & Benchmark Loop (with Roofline Check)
First run the instant CPU-side GPU performance linter (zero GPU required, <50 ms) to catch stride-N loads, SFU ops in matmul loops, redundant scale loads, SMEM overflow, empty 3D MoE grids, missing `reset_to_zero`, and `int32` stride overflows *before* spending GPU time:

```bash
kf lint ./<op_name> --gpu l4 --strict
```

Then choose the execution runner based on available hardware:
- **Local GPU (or inside Colab T4/L4/G4/A100):** `--runner local`
- **No local GPU:** `--runner hf-jobs --flavor l4x1` (requires `HF_TOKEN`)

```bash
kf verify ./<op_name> --runner local --json
kf bench ./<op_name> --runner local --json
```

Iterate until:
- `all_passed` is `true` across all 3 modes (`inference`, `training` fwd+bwd, `compile`), dtypes (`fp32`/`fp16`/`bf16`), and the **9-category production stress matrix**:
  1. Degenerate & prime/unaligned shapes (`M=0`, `M=1`, `E=1`, `17/33/65/67/131`),
  2. Adversarial MoE/varlen distributions (all-empty, single-hot, last-expert-only, sparse interleaved, Zipf),
  3. Large-scale batch/expert stress (`S>=8192`, `E>=128`, exercising `int64` pointer strides),
  4. Non-contiguous `NaN`-poisoned backing buffers with non-zero `storage_offset` (catches off-by-one mask leaks),
  5. Input & `grad_output` immutability (`torch.equal` + no `data_ptr()` aliasing),
  6. Extreme values (zeros, `-0.0`, tiny `1e-4`, large `5e1`, all quant codes/scales),
  7. Bitwise determinism across repeated fwd+bwd runs,
  8. Multi-shape `torch.compile(fullgraph=True)` re-entry,
  9. CUDA Graph capture & replay safety (zero hidden CPU syncs).
- `bench.py` reports `near_gpu_limit: true` (>=70% of GPU peak bandwidth for memory-bound ops, or >=70% peak compute for compute-bound ops) and clear speedup over eager PyTorch.
- Check `telemetry_before` / `telemetry_after` (`sm_clock_mhz`, `power_draw_w`) to ensure results aren't skewed by thermal/power throttling.
- **Conditional Triton Proton Re-Optimize Gate (1–2 rounds max)**:
  - **Skip** if the first draft already hits **>=70%** of its GPU peak BW/compute roofline.
  - **Trigger** whenever the kernel beats eager/compile *but* sits **<70% of GPU peak** (a big eager speedup like `40x+` often hides a `2x` hardware gap inside the inner loop).
  - Run CUPTI (`proton.scope(..., {"flops": ..., "bytes": ...})`) + intra-kernel instrumentation (`pl.enter_scope`/`pl.exit_scope` in a `.py` file with `proton.mode.Default(buffer_type="global", buffer_size=32768)` for zero dropped events; `pip install llnl-hatchet` for `proton-viewer`), fix the top measured cycle bottleneck(s), and **only keep changes that win a same-GPU cold-HBM + full E2E layer/model A/B benchmark** without regressing any dtype or edge case.

### 5. Build & Push (Release Gate)
Only push after:
- **All 3 modes** (`Mode.INFERENCE`, `Mode.TRAINING` fwd+bwd, `Mode.TORCH_COMPILE` `fullgraph=True`) pass verification across `fp32`/`fp16`/`bf16`.
- **All 3 modes beat `torch.compile(eager)`** by a clear margin at the kernel level, and show a meaningful **real framework E2E** speedup (or major VRAM unblock) even against `torch.compile`.

```bash
kf push ./<op_name> --repo-id <your-org/op-name> --runner hf-jobs --flavor l4x1
```
