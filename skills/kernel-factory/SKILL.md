---
name: kernel-factory
description: Identify missing Hugging Face kernel operations in popular/new models, scaffold kernel-builder projects, write and optimize fast Triton/CUDA kernels, verify numerical accuracy, benchmark performance, and push to the Hugging Face Hub.
---

# Kernel Factory Skill

Use the `kf` CLI (installed from `kernel-factory`) to discover missing Hugging Face kernels, implement and optimize them, and publish verified kernels to the Hub.

## Workflow

### 1. Discover Missing Operations
Run gap analysis in JSON mode so you can inspect exact model coverage and priorities:

```bash
kf gaps --trending --limit 10 --json
# Or inspect a specific new model:
kf scan --model <org/model-name> --json
```

Pick the highest-priority `status: "missing"` operation (or `"hub_exists_not_wired"` if the user wants to wire an existing kernel with `@use_kernel_forward_from_hub`).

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

### 3. Implement Reference & Kernel
1. Copy the exact PyTorch `forward` logic from the target model into `reference.py` and add realistic shapes from `config.json` (plus edge cases: non-power-of-2 hidden dims, odd sequence lengths, `fp16`/`bf16`/`fp32`).
2. Implement the optimized kernel in `torch-ext/<op_name>/__init__.py` (Triton) or `csrc/<op_name>.cu` (CUDA).

### 4. Verify & Benchmark Loop
Choose the runner based on available hardware:
- **Local GPU (or inside Colab):** `--runner local`
- **No local GPU:** `--runner hf-jobs --flavor l4x1` (requires `HF_TOKEN`)

```bash
kf verify ./<op_name> --runner hf-jobs --flavor l4x1 --json
kf bench ./<op_name> --runner hf-jobs --flavor l4x1 --json
```

Iterate until:
- `all_passed` is `true` across all dtypes and shapes (`fp16`, `bf16`, `fp32`).
- `speedup > 1.0` against eager PyTorch (and ideally beats `torch.compile`).

### 5. Build & Push (Release Gate)
Only push after verification passes and benchmarks show a clear speedup:

```bash
kf push ./<op_name> --repo-id <your-org/op-name> --runner hf-jobs --flavor l4x1
```
