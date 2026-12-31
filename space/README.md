---
title: Kernel Factory — HF Model Kernel Scanner & Roofline Explorer
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
short_description: Scan any HF model for missing Triton kernels & explore L4 benchmarks
---

# ⚡ Kernel Factory — Model Kernel Scanner & Roofline Explorer

100% static, instant-load Hugging Face Space:
1. **Live Model Kernel Scanner**: Paste any HF model ID to fetch `config.json` live, detect ops, and see covered vs. missing Triton kernels.
2. **Roofline & E2E Leaderboard (NVIDIA L4)**: Filterable cold-HBM benchmarks (Inference, Training, `torch.compile`, VRAM).
3. **Methodology & Honest Caveats**: Cold-HBM L2 flushing and honest negative results.
