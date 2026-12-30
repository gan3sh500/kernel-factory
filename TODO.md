# Kernel Factory — Upstream PR Roadmap

## Planned Upstream PRs

- [ ] **`huggingface/peft`**: Wire `thinkpadganesh/fused-lora-add` into `LoraLayer` (`Linear.forward`) as an optional kernel backend (`use_kernels` / `get_kernel`) to fuse `base_out + scaling * (h @ B^T)`.
- [ ] **`volcengine/verl` & `huggingface/trl`**: Wire `thinkpadganesh/fused-rl-logp-entropy-kl` into FSDP/FSDP2 actor log-prob + entropy + Schulman KL computation (26.1x infer, 22.1x train, zero `[N, V]` HBM intermediates).
- [ ] **`huggingface/transformers` & `huggingface/trl`**: Wire `thinkpadganesh/fused-moe-grouped-gemm` + `thinkpadganesh/fused-moe-permute` to replace the eager Python expert loop on MoE models (27.7x E2E prefill, 117.3x E2E train).
- [ ] **Optimizers (`trl` / `transformers` / `accelerate`)**: Wire `thinkpadganesh/fused-adamw-8bit` (26.0x, 4x less optimizer VRAM, zero `bitsandbytes`) and `thinkpadganesh/fused-muon-newton-schulz` (1.55x faster than cuBLAS).
