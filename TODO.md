# Kernel Factory — Upstream PR Roadmap

## Completed / Closed Out
- [x] **`huggingface/transformers` (`optim="muon"`)**: PR open → https://github.com/huggingface/transformers/pull/52506 (`1.51x` on `4096×4096`, `1.40x` on `4096×14336` vs cuBLAS on L4).
- [x] **`huggingface/peft` (`fused_lora_add`)**: Benchmarked on L4 (+5.2% E2E due to `base_layer` cuBLAS); skipped PR and upgraded HF Hub kernel with `inplace=True`.
- [x] **`volcengine/verl` & `huggingface/trl` (`fused_rl_logp_entropy_kl`)**: Audited — both already ship in-tree fused Triton logprob+entropy kernels (`trl/kernels/logprob_entropy.py`, `verl/.../lce_cuda.py`).
- [x] **`huggingface/transformers` (`fused_adamw_8bit`)**: Audited — already covered by `adamw_8bit` (`bitsandbytes`) and `adamw_torch_8bit` (`torchao.optim.AdamW8bit`).

## Remaining Upstream Opportunities
- [ ] **`huggingface/transformers#40170` (`fused_mxfp4_moe`)**: Published & commented — waiting on `@Rocketknight1` / `@ArthurZucker` for PR placement (`kernels-community/triton_kernels` vs `transformers/integrations/mxfp4.py`).
- [ ] **`Zonos3SmallGatedDeltaNet` & `Zonos3MiniGatedDeltaNet`** (`huggingface/kernels-community` + `transformers/integrations/hub_kernels.py`): Unmapped `@use_kernel_forward_from_hub` hooks on newly merged Zonos3 models (0 issues, 0 PRs).
- [ ] **`EsmFold2TriangleMultiplication`** (`hub_kernels.py#L154`): Commented out due to missing backward (`# TODO: No raise on bwd attempts`); 0 open PRs.
- [ ] **`WeatherNext2*` (6 layers)**: Mapped only to `Mode.INFERENCE` in `hub_kernels.py` — no `Mode.TRAINING` kernels yet.
- [ ] **Strategy 7 (Longer-term)**: Paper-to-HF-Hub monorepo + custom Triton kernels for novel-op papers (CDLGN / LGN / DWN / LUT-based models).
