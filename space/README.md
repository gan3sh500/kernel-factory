---
title: Kernel Factory — HF Model Kernel Scanner & Roofline Explorer
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Scan any HF model for missing Triton kernels & explore 37 L4 benchmarks
---

# ⚡ Kernel Factory — Model Kernel Scanner & Roofline Explorer

1. **Live Model Kernel Scanner**: Paste any Hugging Face model ID to inspect its `config.json`, see which ops are covered vs. missing in `kernels-community`, and get verified 3-mode Triton kernels + Colab L4 reproduction snippets.
2. **37-Kernel Roofline & E2E Leaderboard**: Filterable NVIDIA L4 cold-HBM benchmarks (Inference, Training fwd+bwd, `torch.compile(fullgraph=True)`, and Peak VRAM).
3. **Methodology & Honest Caveats**: Cold-HBM L2 cache flushing, `torch.profiler` E2E verification, and honest negative results.

- **GitHub**: https://github.com/gan3sh500/kernel-factory
- **Blog**: https://gan3sh500.github.io/posts/kernel-factory.html
