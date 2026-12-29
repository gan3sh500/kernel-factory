# kernel-factory

A CLI (`kf`) and Agent Skill (`skills/kernel-factory/SKILL.md`) for quickly identifying missing operations in Hugging Face `kernels` for popular or newly released models, scaffolding `kernel-builder` projects, verifying numerical accuracy, benchmarking performance, and pushing fast kernels to the Hugging Face Hub.

## Features

- **Discover & Diff (`kf scan`, `kf gaps`)**: Inspect trending or specific Hugging Face models, extract candidate `nn.Module` operations via AST, and cross-reference against `@use_kernel_forward_from_hub` and `kernels-community`.
- **Scaffold (`kf init`)**: Generate a `kernel-builder`-compatible kernel project (`build.toml`, `torch-ext/`, CUDA/Triton source, PyTorch reference, `verify.py`, `bench.py`).
- **Verify & Benchmark (`kf verify`, `kf bench`)**: Run accuracy and performance harnesses either locally (`--runner local`, including inside Colab) or remotely on Hugging Face Jobs GPUs (`--runner hf-jobs`).
- **Build & Push (`kf push`)**: Package via `kernel-builder` and upload to the Hugging Face Hub.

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
