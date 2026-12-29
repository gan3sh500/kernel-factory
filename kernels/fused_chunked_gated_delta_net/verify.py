"""Standalone 3-mode verification for fused_chunked_gated_delta_net."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
import torch.nn.functional as F
from fused_chunked_gated_delta_net import (
    fused_chunked_gated_delta_net_compile,
    fused_chunked_gated_delta_net_inference,
    fused_chunked_gated_delta_net_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_chunked_gated_delta_net_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_chunked_gated_delta_net_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, H, L, D = tc["B"], tc["H"], tc["L"], tc["D"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)

        torch.manual_seed(0)
        q = F.normalize(torch.randn((B, H, L, D), device=device, dtype=dtype), dim=-1)
        k = F.normalize(torch.randn((B, H, L, D), device=device, dtype=dtype), dim=-1)
        v = torch.randn((B, H, L, D), device=device, dtype=dtype) * 0.5
        g = -F.softplus(torch.randn((B, H, L), device=device, dtype=dtype)) * 0.2
        beta = torch.sigmoid(torch.randn((B, H, L), device=device, dtype=dtype))

        ref_o = reference_forward(q, k, v, g, beta)
        inf_o = fused_chunked_gated_delta_net_inference(q, k, v, g, beta)
        inf_pass = bool(torch.allclose(inf_o, ref_o, atol=atol, rtol=rtol))

        q_r, k_r, v_r = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        g_r, b_r = g.clone().requires_grad_(True), beta.clone().requires_grad_(True)
        do = torch.randn_like(q) * 0.5
        (reference_forward(q_r, k_r, v_r, g_r, b_r) * do).sum().backward()

        q_t, k_t, v_t = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        g_t, b_t = g.clone().requires_grad_(True), beta.clone().requires_grad_(True)
        (fused_chunked_gated_delta_net_training(q_t, k_t, v_t, g_t, b_t) * do).sum().backward()

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 5e-3)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 5e-3
        bwd_diffs = {
            "dq": float((q_t.grad - q_r.grad).abs().max().item()),
            "dk": float((k_t.grad - k_r.grad).abs().max().item()),
            "dv": float((v_t.grad - v_r.grad).abs().max().item()),
            "dg": float((g_t.grad - g_r.grad).abs().max().item()),
            "dbeta": float((b_t.grad - b_r.grad).abs().max().item()),
        }
        tr_pass = (
            bool(torch.allclose(q_t.grad, q_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(k_t.grad, k_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(v_t.grad, v_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(g_t.grad, g_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(b_t.grad, b_r.grad, atol=bwd_atol, rtol=bwd_rtol))
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_o = compiled_fn(q, k, v, g, beta)
            comp_mode = "fullgraph"
        else:
            comp_o = fused_chunked_gated_delta_net_compile(q, k, v, g, beta)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_o, ref_o, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append({**tc, "inference_passed": inf_pass, "training_passed": tr_pass, "bwd_max_diffs": bwd_diffs, "compile_passed": comp_pass, "compile_mode": comp_mode, "passed": passed})

    print(json.dumps({"op": "fused_chunked_gated_delta_net", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
