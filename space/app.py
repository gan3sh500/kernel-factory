import json
import gradio as gr
import pandas as pd
import plotly.express as px
from huggingface_hub import hf_hub_download

# Verified NVIDIA L4 (300 GB/s DRAM peak, 72W TDP) cold-HBM benchmarks
KERNEL_DATA = [
    {"Kernel": "fused_mxfp4_moe", "Category": "MoE / Quant", "Target Models": "GPT-OSS-20B / 120B", "Infer Speedup": 43.9, "Train Speedup": 22.4, "VRAM / Notes": "19.5x less VRAM (13.5GB → 0.7GB) on L4 (no FP4 HW)", "Hub": "https://huggingface.co/thinkpadganesh/fused-mxfp4-moe"},
    {"Kernel": "xlstm_mlstm", "Category": "Linear / RNN", "Target Models": "NX-AI/xLSTM-7b", "Infer Speedup": 51.3, "Train Speedup": 3.35, "VRAM / Notes": "1.75x 1.32B infer E2E; 1.11x vs torch.compile train (-990MB VRAM)", "Hub": "https://huggingface.co/thinkpadganesh/xlstm-mlstm"},
    {"Kernel": "zonos3_gdn", "Category": "Linear / RNN", "Target Models": "Zonos3-Mini / Small", "Infer Speedup": 6.5, "Train Speedup": 7.1, "VRAM / Notes": "Real transformers E2E: 2.8x-3.2x vs compile infer, 1.8x-4.5x vs compile train", "Hub": "https://huggingface.co/thinkpadganesh/zonos3-gdn"},
    {"Kernel": "fused_chunked_gated_delta_net", "Category": "Linear / RNN", "Target Models": "Qwen3-Next / GDN", "Infer Speedup": 2166.0, "Train Speedup": 2.6, "VRAM / Notes": "1.29x faster than FLA infer, 2.6x faster than FLA train on L4", "Hub": "https://huggingface.co/thinkpadganesh/fused-chunked-gated-delta-net"},
    {"Kernel": "fused_moe_grouped_gemm", "Category": "MoE / Quant", "Target Models": "DeepSeek-V3 / Qwen3-MoE", "Infer Speedup": 7.3, "Train Speedup": 305.5, "VRAM / Notes": "27.7x E2E prefill / 117.3x E2E train on 128e MoE (SM89)", "Hub": "https://huggingface.co/thinkpadganesh/fused-moe-grouped-gemm"},
    {"Kernel": "fused_w4a16_matmul", "Category": "MoE / Quant", "Target Models": "INT4 / AWQ Decode", "Infer Speedup": 82.2, "Train Speedup": 28.5, "VRAM / Notes": "Dedicated M<=4 single-load GEMV decode + Tensor Core prefill", "Hub": "https://huggingface.co/thinkpadganesh/fused-w4a16-matmul"},
    {"Kernel": "fused_rl_logp_entropy_kl", "Category": "RL / Loss", "Target Models": "GRPO / PPO / DPO", "Infer Speedup": 26.1, "Train Speedup": 22.1, "VRAM / Notes": "82.6% L4 peak BW; zero [N, V] HBM intermediates", "Hub": "https://huggingface.co/thinkpadganesh/fused-rl-logp-entropy-kl"},
    {"Kernel": "fused_adamw_8bit", "Category": "Optimizer", "Target Models": "All LLMs", "Infer Speedup": 26.0, "Train Speedup": 26.0, "VRAM / Notes": "77.3% L4 peak BW; 4x less optimizer VRAM, zero bitsandbytes", "Hub": "https://huggingface.co/thinkpadganesh/fused-adamw-8bit"},
    {"Kernel": "fused_cross_entropy_zloss", "Category": "RL / Loss", "Target Models": "Gemma / OLMo-2", "Infer Speedup": 22.9, "Train Speedup": 15.7, "VRAM / Notes": "81.6% L4 peak BW; fused CE + router/logit z-loss", "Hub": "https://huggingface.co/thinkpadganesh/fused-cross-entropy-zloss"},
    {"Kernel": "fused_topk_topp_sampling", "Category": "Sampling", "Target Models": "Qwen3 / Gemma", "Infer Speedup": 20.5, "Train Speedup": 1.0, "VRAM / Notes": "Eliminates full-vocab sort on 152K-256K vocabs", "Hub": "https://huggingface.co/thinkpadganesh/fused-topk-topp-sampling"},
    {"Kernel": "fused_block_sparse_attention", "Category": "Attention", "Target Models": "DeepSeek-V3.2 / DSA", "Infer Speedup": 299.3, "Train Speedup": 39.8, "VRAM / Notes": "87.5% sparse block attention; fullgraph=True", "Hub": "https://huggingface.co/thinkpadganesh/fused-block-sparse-attention"},
    {"Kernel": "fused_sliding_window_attention", "Category": "Attention", "Target Models": "Gemma-4 / GPT-OSS", "Infer Speedup": 92.4, "Train Speedup": 37.7, "VRAM / Notes": "W=512 sliding window FlashAttention; 108.8x compile", "Hub": "https://huggingface.co/thinkpadganesh/fused-sliding-window-attention"},
    {"Kernel": "fused_softcap_attention", "Category": "Attention", "Target Models": "Gemma-2 / Gemma-4", "Infer Speedup": 39.2, "Train Speedup": 18.9, "VRAM / Notes": "34.5 TFLOP/s on L4; fused tanh logit softcapping", "Hub": "https://huggingface.co/thinkpadganesh/fused-softcap-attention"},
    {"Kernel": "fused_clamped_swiglu", "Category": "Activation / Norm", "Target Models": "GPT-OSS-20B / 120B", "Infer Speedup": 14.0, "Train Speedup": 13.5, "VRAM / Notes": "79.1% L4 peak BW (237.5 GB/s)", "Hub": "https://huggingface.co/thinkpadganesh/fused-clamped-swiglu"},
    {"Kernel": "fused_fp8_block_quant", "Category": "MoE / Quant", "Target Models": "DeepSeek-V3 / Qwen3", "Infer Speedup": 12.6, "Train Speedup": 1.0, "VRAM / Notes": "76.2% L4 peak BW; 1x128 FP8 E4M3 block quant", "Hub": "https://huggingface.co/thinkpadganesh/fused-fp8-block-quant"},
    {"Kernel": "fused_snake_activation", "Category": "Audio / Vision", "Target Models": "BigVGAN / DAC", "Infer Speedup": 12.6, "Train Speedup": 19.6, "VRAM / Notes": "3.52x E2E audio vocoder inference on L4", "Hub": "https://huggingface.co/thinkpadganesh/fused-snake-activation"},
    {"Kernel": "fused_moe_permute", "Category": "MoE / Quant", "Target Models": "DeepSeek-V3 / Qwen3-MoE", "Infer Speedup": 10.7, "Train Speedup": 8.3, "VRAM / Notes": "82.0% L4 peak BW; fused token scatter/gather", "Hub": "https://huggingface.co/thinkpadganesh/fused-moe-permute"},
    {"Kernel": "fused_rope_2d_vit", "Category": "Audio / Vision", "Target Models": "FLUX / SigLIP-2 / Pixtral", "Infer Speedup": 9.8, "Train Speedup": 6.9, "VRAM / Notes": "67.7% L4 peak BW; 2D axial ViT RoPE", "Hub": "https://huggingface.co/thinkpadganesh/fused-rope-2d-vit"},
    {"Kernel": "fused_adaln_zero", "Category": "Audio / Vision", "Target Models": "FLUX / SD3.5 / Wan2.1", "Infer Speedup": 9.1, "Train Speedup": 5.8, "VRAM / Notes": "78.2% L4 peak BW; 2.02x on diffusers AdaLayerNormZero", "Hub": "https://huggingface.co/thinkpadganesh/fused-adaln-zero"},
    {"Kernel": "fused_group_norm_silu_3d", "Category": "Audio / Vision", "Target Models": "Wan2.1 / LTX-2.5 VAE", "Infer Speedup": 5.2, "Train Speedup": 4.7, "VRAM / Notes": "91.0% L4 peak BW; 1.31x E2E video DiT", "Hub": "https://huggingface.co/thinkpadganesh/fused-group-norm-silu-3d"},
    {"Kernel": "fused_muon_newton_schulz", "Category": "Optimizer", "Target Models": "Muon / Moonlight", "Infer Speedup": 1.55, "Train Speedup": 1.55, "VRAM / Notes": "1.51x-1.55x faster than cuBLAS via symmetric-Gram Triton", "Hub": "https://huggingface.co/thinkpadganesh/fused-muon-newton-schulz"},
]

DF = pd.DataFrame(KERNEL_DATA)


def scan_model(model_id: str):
    model_id = (model_id or "").strip()
    if not model_id:
        return "Enter a Hugging Face model ID (e.g. `openai/gpt-oss-20b`).", ""
    try:
        cfg_path = hf_hub_download(repo_id=model_id, filename="config.json")
        with open(cfg_path) as f:
            cfg = json.load(f)
    except Exception as e:
        return f"Could not load `config.json` for `{model_id}`: `{e}`", ""

    model_type = str(cfg.get("model_type", "unknown")).lower()
    archs = ", ".join(cfg.get("architectures", [])) or "N/A"
    findings = []

    # Detect ops from config.json
    if "num_local_experts" in cfg or "num_experts" in cfg or "n_routed_experts" in cfg:
        ne = cfg.get("num_local_experts") or cfg.get("num_experts") or cfg.get("n_routed_experts")
        findings.append(("MoE Grouped GEMM + Permute", f"{ne} experts", "SM90 native `grouped_mm`; SM80/SM89 falls back to Python loop", "`thinkpadganesh/fused-moe-grouped-gemm` (27.7x E2E prefill / 117.3x train on L4)"))
    if "mxfp4" in json.dumps(cfg).lower() or "gpt_oss" in model_type:
        findings.append(("MXFP4 MoE Backward", "4-bit E2M1 + E8M0", "Missing backward in `kernels-community/triton_kernels` (transformers#40170)", "`thinkpadganesh/fused-mxfp4-moe` (43.9x infer, 22.4x train, 19.5x less VRAM on L4)"))
    if "xlstm" in model_type:
        findings.append(("Chunked mLSTM", f"heads={cfg.get('num_heads')}", "No hub kernel in `transformers` (kernels-community#1461)", "`thinkpadganesh/xlstm-mlstm` (51.3x op, 1.75x 1.32B infer, 3.35x eager / 1.11x compile train)"))
    if "zonos" in model_type or "linear_num_value_heads" in cfg:
        findings.append(("GatedDeltaNet (GDN)", f"v_heads={cfg.get('linear_num_value_heads')}", "Unmapped `@use_kernel_forward_from_hub` hook (kernels-community#1460)", "`thinkpadganesh/zonos3-gdn` (4.2x-6.5x infer E2E, 4.6x-7.1x train, 1.8x-4.5x vs compile)"))
    if cfg.get("attn_logit_softcapping") or "gemma" in model_type:
        findings.append(("Softcap Attention", f"softcap={cfg.get('attn_logit_softcapping')}", "Often unfused in eager / non-FA2 setups", "`thinkpadganesh/fused-softcap-attention` (39.2x infer, 18.9x train)"))
    if cfg.get("sliding_window"):
        findings.append(("Sliding Window Attention", f"window={cfg.get('sliding_window')}", "Covered by FA2; slow in eager", "`thinkpadganesh/fused-sliding-window-attention` (92.4x infer, 37.7x train)"))
    if cfg.get("kv_lora_rank") or "deepseek" in model_type:
        findings.append(("MLA Decoupled QK-RoPE", f"kv_lora_rank={cfg.get('kv_lora_rank')}", "Unfused split/concat + RoPE in eager", "`thinkpadganesh/fused-mla-qk-rope` (6.6x decode, 1.8x prefill)"))
    if not findings:
        findings.append(("Standard Transformer Ops", f"hidden={cfg.get('hidden_size')}", "RMSNorm / RoPE / SwiGLU covered by `liger-kernels` & `kernels-community`", "For training/RL: `fused_adamw_8bit` (26x), `fused_muon_newton_schulz` (1.55x vs cuBLAS)"))

    md = f"### `{model_id}`\n- **Model Type**: `{model_type}` | **Architectures**: `{archs}`\n\n"
    md += "| Detected Op | Config Detail | Upstream Status | Kernel Factory Match |\n| :--- | :--- | :--- | :--- |\n"
    for op, detail, status, match in findings:
        md += f"| **{op}** | {detail} | {status} | {match} |\n"

    snippet = f"""# Reproduce on Google Colab (NVIDIA L4)
git clone --depth 1 https://github.com/gan3sh500/kernel-factory.git
cd kernel-factory
# Inspect config & run 3-mode verification + cold-HBM benchmark:
python3 kernels/xlstm_mlstm/verify.py  # replace with detected kernel above"""
    return md, snippet


def filter_table(category: str):
    sub = DF if category == "All" else DF[DF["Category"] == category]
    fig = px.bar(
        sub.sort_values("Infer Speedup", ascending=True),
        x="Infer Speedup",
        y="Kernel",
        color="Category",
        orientation="h",
        log_x=True,
        title="Verified NVIDIA L4 Cold-HBM Inference Speedup (log scale)",
        height=520,
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return sub[["Kernel", "Category", "Target Models", "Infer Speedup", "Train Speedup", "VRAM / Notes"]], fig


with gr.Blocks(title="Kernel Factory — Model Kernel Scanner & Roofline Explorer", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# ⚡ Kernel Factory — HF Model Kernel Scanner & Roofline Explorer\n"
        "Scan any Hugging Face model's `config.json` for missing Triton kernels, explore verified **NVIDIA L4 cold-HBM** benchmarks "
        "(Inference, Training fwd+bwd, `torch.compile(fullgraph=True)`, and Peak VRAM), and read our honest negative results.\n\n"
        "[GitHub](https://github.com/gan3sh500/kernel-factory) · "
        "[HF Kernels (`thinkpadganesh`)](https://huggingface.co/thinkpadganesh) · "
        "[Blog Post](https://gan3sh500.github.io/posts/kernel-factory.html)"
    )

    with gr.Tab("1. Live Model Kernel Scanner"):
        with gr.Row():
            model_in = gr.Textbox(label="Hugging Face Model ID", value="openai/gpt-oss-20b", placeholder="e.g. NX-AI/xLSTM-7b")
            scan_btn = gr.Button("Scan config.json", variant="primary")
        gr.Examples(
            examples=[["openai/gpt-oss-20b"], ["NX-AI/xLSTM-7b"], ["Qwen/Qwen3-30B-A3B"], ["deepseek-ai/DeepSeek-V3"]],
            inputs=model_in,
        )
        scan_out = gr.Markdown()
        code_out = gr.Code(label="Colab (L4) Verification Snippet", language="shell")
        scan_btn.click(scan_model, inputs=model_in, outputs=[scan_out, code_out])
        demo.load(scan_model, inputs=model_in, outputs=[scan_out, code_out])

    with gr.Tab("2. Roofline & E2E Leaderboard (L4)"):
        cat_dd = gr.Dropdown(
            choices=["All"] + sorted(DF["Category"].unique().tolist()),
            value="All",
            label="Filter by Category",
        )
        plot_out = gr.Plot()
        table_out = gr.Dataframe(interactive=False, wrap=True)
        cat_dd.change(filter_table, inputs=cat_dd, outputs=[table_out, plot_out])
        demo.load(filter_table, inputs=cat_dd, outputs=[table_out, plot_out])

    with gr.Tab("3. Methodology & Honest Caveats"):
        gr.Markdown(
            "### Benchmarking Methodology\n"
            "- **Cold-HBM L2 Cache Flushing**: Every timed iteration flushes L2 (`64–256 MB` buffer) before `torch.cuda.Event` timing so tensors don't stay hot in L4's 48 MB L2 cache.\n"
            "- **Full 8-Cell Matrix**: Every upstream-bound kernel is tested across **Inference & Training** × **Eager & `torch.compile(fullgraph=True)`** × **Kernel-level & Real Framework E2E** (latency + peak VRAM delta + `max_diff`).\n"
            "- **Edge-Case Hardening**: Tested on `L ∈ {1, 17, 63, 65}`, odd batch sizes `B ∈ {1, 3}`, non-contiguous transposed inputs, empty experts, and `fp32`/`fp16`/`bf16`.\n\n"
            "### Honest Negative Results (Where We *Skipped* Upstream PRs)\n"
            "Micro-kernel speedups don't always survive Amdahl's Law inside a full model. We explicitly benchmarked and **declined** to open PRs on:\n"
            "1. **PEFT `fused_lora_add`**: **8.7x** solo, but only **+5.2% E2E** (`156.6 ms → 148.9 ms`) on a 4-layer Llama-8B-width stack because `base_layer` cuBLAS matmuls dominate.\n"
            "2. **Diffusers `AutoencoderKL` VAE Decode (`fused_group_norm_silu`)**: **3.9x** solo, but only **+7% E2E** (`419.8 ms → 391.8 ms`) because cuDNN 3×3 convolutions dominate ~90% of VAE decode.\n"
            "3. **ESMFold-2 `esmfold2_trimul`**: Passed all 3 modes on the first run, but **0.92x** vs cuBLAS `torch.einsum` at `N=512` (`9.54 ms` vs `8.78 ms`) due to strided scatter stores.\n"
        )

if __name__ == "__main__":
    demo.launch()
