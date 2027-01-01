# Upstream PR Pre-Flight Checklist (`PR_CHECK.md`)

**Mandatory before writing code for or opening any upstream PR** (e.g., `huggingface/transformers`, `huggingface/diffusers`, `huggingface/peft`, `huggingface/trl`, `verl-project/verl`).

## 1. Check Governance, Open Issues, Open PRs & Linked PRs First (Dogfood `oss-scout`)
- Run **`oss-scout`** first (`oss-scout governance <owner/repo>`, `oss-scout pulse <owner/repo>`, `oss-scout check-issue <owner/repo> <num>`, `oss-scout scan <owner/repo>`), then **manually cross-check** the output and log any misses or new repo quirks into `oss-scout/skills/oss-scout/LEARNINGS.md`.
- Search **both** open issues and open PRs in the target repo (and adjacent upstream repos like `Liger-Kernel`, `FLA`, `torchtitan`, `finegrained-kernels`) for the feature/op name.
- **Always check linked PRs for every candidate issue** (`gh search prs --repo <owner/repo> "<issue_number>"` across both open and closed PRs, plus timeline/cross-references) and read the **bottom of issue bodies & comments** for author self-claims **before** recommending, claiming, or writing code for it. Zero comments on an issue does **not** mean it is unclaimed.
- Follow the repo's exact AI-disclosure policy (`oss-scout governance` checks whether disclosure is required vs. explicitly forbidden like `fla/AGENTS.md`) and vouch/issue-first rules.
- Never open a duplicate PR if an existing issue/PR already tracks the feature.

## 2. Respect Maintainer Architecture Philosophy
- Large HF repos (`transformers`, `diffusers`, `peft`) intentionally keep core code **pure PyTorch** (or thin wrappers around native `torch` ops like `torch.optim.Muon`, `torch.nn.functional.grouped_mm`).
- **Do not drop custom Triton/CUDA kernels in-tree** unless maintainers explicitly asked for an in-tree kernel (e.g., `trl/kernels/` or `verl/workers/kernel/`).
- For `transformers` / `diffusers`, specialized kernels should live on the **HF Kernels Hub** and be wired via `kernels` (`get_kernel` / `@use_kernel_forward_from_hub`).

## 3. Measure Real End-to-End (E2E) Impact Against the Actual Framework Module
- Micro-kernel speedups (e.g. 5x–10x on a single op) can vanish under Amdahl's Law inside a full model (e.g. `fused_lora_add` gave 8.7x solo but only +5.2% E2E in PEFT; `fused_group_norm_silu` gave 3.9x solo but only +7% E2E in `AutoencoderKL` VAE decode).
- **Always benchmark against the actual upstream framework class** (e.g. `transformers.models.<model>.modeling_<model>.<Layer>`), **never** a hand-written naive reference loop (e.g. `Zonos3MiniGatedDeltaNet` uses chunked PyTorch `5.02 ms`, not a per-token loop `91 ms`).
- **Always profile with `torch.profiler`** (top CUDA self-time ops) whenever optimizing or verifying E2E speedups. If the full model doesn't fit on the test GPU, run a scaled-down multi-layer stack (e.g. 4–8 layers with the exact same `hidden_size` / `num_heads` / `dtype`) so the workload mirrors the full model.
- Always run the **full 8-cell benchmark matrix** on GPU before posting numbers on any issue or PR, so all benefits *and* downsides are visible upfront:
  - **Inference**: Eager vs `torch.compile(Eager)` vs Fused vs `torch.compile(Fused)` — at both **kernel level** and **real framework E2E** (latency + peak VRAM delta + `max_diff`).
  - **Training (fwd + bwd)**: Eager vs `torch.compile(Eager)` vs Fused vs `torch.compile(Fused, fullgraph=True)` — at both **kernel level** and **real framework E2E** (latency + peak VRAM delta + gradient `max_diff`). Always wire `register_autograd` on `torch.library.custom_op` (never raw `torch.autograd.Function` inside `torch.compile`) and verify **zero graph breaks** under `fullgraph=True` in both inference and training.
  - **Release / PR Gate**: Every kernel must ship **all 3 modes** (`Inference`, `Training` fwd+bwd, `torch.compile(fullgraph=True)`), and **all 3 modes must beat `torch.compile(eager)`** by a significant margin (ideally showing a clear **E2E** speedup or major VRAM unblock even against `torch.compile`) before pushing or proposing an upstream PR.

## 4. Engage on Issues Before Opening Cold PRs
- When a tracking issue exists (e.g., `diffusers#12990`, `transformers#48622`), **comment on the issue first** with:
  - The HF Hub kernel link
  - Cold-HBM micro-benchmark + E2E benchmark numbers (honest, no cherry-picking)
  - A brief proposal asking how maintainers prefer to wire it
- Wait for maintainer signal before investing time in a full PR.

## 5. Quality, Edge-Case Hardening & Style Gates (When Opening a PR)
- **Edge-case test sweep** (must pass before opening any PR, and document any shape/dtype tradeoffs upfront):
  - Non-multiple / boundary lengths: `L = 1` (decode), `L = 17`, `L = 63`, `L = 65` (not divisible by `CHUNK_SIZE`); for MoE: `S = 0` and empty experts (`offs[e] == offs[e-1]`).
  - Batch sizes (`B = 1`, odd `B = 3`) and **non-contiguous** transposed/sliced views.
  - All dtypes (`fp32`, `fp16`, `bf16`) + `torch.autocast` mixed dtypes.
  - Clean fallback / `can_be_kernelized` guard for CPU, unsupported head dims, or SRAM-limited GPUs (no silent `OutOfResources` crashes).
  - Run `torch.library.opcheck(op, args)` on every custom op to verify `register_fake`, `register_autograd`, and strides.
- Run the repo's linter/formatter (`ruff check` / `ruff format --check`), license header checks, and unit tests (CPU + CUDA).
- Keep the diff minimal, focused, and well-tested with a clean fallback when CUDA/Triton/`kernels` is unavailable.
