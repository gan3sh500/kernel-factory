# Kernel Factory — Upstream PR Roadmap

## Completed / Closed Out
- [x] **`huggingface/transformers` (`optim="muon"`)**: PR open → https://github.com/huggingface/transformers/pull/52506 (`1.51x` on `4096×4096`, `1.40x` on `4096×14336` vs cuBLAS on L4).
- [x] **`huggingface/peft` (`fused_lora_add`)**: Benchmarked on L4 (+5.2% E2E due to `base_layer` cuBLAS); skipped PR and upgraded HF Hub kernel with `inplace=True`.
- [x] **`volcengine/verl` & `huggingface/trl` (`fused_rl_logp_entropy_kl`)**: Audited — both already ship in-tree fused Triton logprob+entropy kernels (`trl/kernels/logprob_entropy.py`, `verl/.../lce_cuda.py`).
- [x] **`huggingface/transformers` (`fused_adamw_8bit`)**: Audited — already covered by `adamw_8bit` (`bitsandbytes`) and `adamw_torch_8bit` (`torchao.optim.AdamW8bit`).

## Remaining Upstream Opportunities
- [ ] **`huggingface/transformers` (`_grouped_mm_fallback`)**: Replace the SM80/SM89 & non-bf16 Python `for`-loop + `offs.tolist()` CPU↔GPU sync fallback in `src/transformers/integrations/moe.py` with `fused_moe_grouped_gemm` (**7.3x** infer / **305.5x** train on L4).
- [ ] **Strategy 7 (Longer-term)**: Paper-to-HF-Hub monorepo + custom Triton kernels for novel-op papers (CDLGN / LGN / DWN / LUT-based models).
