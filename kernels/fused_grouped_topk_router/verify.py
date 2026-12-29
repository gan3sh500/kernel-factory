"""Standalone 3-mode (inference, training, compile) verification for fused_grouped_topk_router."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_grouped_topk_router import (
    fused_grouped_topk_router_compile,
    fused_grouped_topk_router_inference,
    fused_grouped_topk_router_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []
    all_passed = True

    compiled_fn = (
        torch.compile(fused_grouped_topk_router_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_grouped_topk_router_compile
    )

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue

        n_tokens = tc["n_tokens"]
        n_experts = tc["n_experts"]
        n_group = tc["n_group"]
        topk_group = tc["topk_group"]
        top_k = tc["top_k"]

        torch.manual_seed(42)
        logits = torch.randn((n_tokens, n_experts), device=device, dtype=dtype)
        bias = torch.randn((n_experts,), device=device, dtype=torch.float32) * 0.1

        # 1. Inference mode
        ref_idx, ref_w = reference_forward(logits, bias, top_k=top_k, n_group=n_group, topk_group=topk_group)
        inf_idx, inf_w = fused_grouped_topk_router_inference(
            logits, bias, top_k=top_k, n_group=n_group, topk_group=topk_group
        )
        inf_pass = bool(torch.equal(inf_idx, ref_idx)) and bool(
            torch.allclose(inf_w, ref_w, atol=1e-4, rtol=1e-4)
        )

        # 2. Training mode (forward + backward)
        l_ref = logits.clone().detach().requires_grad_(True)
        _, ref_w_tr = reference_forward(l_ref, bias, top_k=top_k, n_group=n_group, topk_group=topk_group)
        dw = torch.randn_like(ref_w_tr)
        ref_w_tr.backward(dw)

        l_tr = logits.clone().detach().requires_grad_(True)
        tr_idx, tr_w = fused_grouped_topk_router_training(
            l_tr, bias, top_k=top_k, n_group=n_group, topk_group=topk_group
        )
        tr_w.backward(dw)

        bwd_atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        bwd_rtol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        tr_pass = (
            bool(torch.equal(tr_idx, ref_idx))
            and bool(torch.allclose(tr_w, ref_w, atol=1e-4, rtol=1e-4))
            and bool(torch.allclose(l_tr.grad, l_ref.grad, atol=bwd_atol, rtol=bwd_rtol))
        )

        # 3. Compile mode (fullgraph=True when GPU SM >= 8.0 for bf16)
        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_idx, comp_w = compiled_fn(
                logits, bias, top_k=top_k, n_group=n_group, topk_group=topk_group
            )
            comp_mode = "fullgraph"
        else:
            comp_idx, comp_w = fused_grouped_topk_router_compile(
                logits, bias, top_k=top_k, n_group=n_group, topk_group=topk_group
            )
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"

        comp_pass = bool(torch.equal(comp_idx, ref_idx)) and bool(
            torch.allclose(comp_w, ref_w, atol=1e-4, rtol=1e-4)
        )

        case_passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and case_passed
        results.append(
            {
                **tc,
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": case_passed,
            }
        )

    payload = {
        "op": "fused_grouped_topk_router",
        "device": device,
        "all_passed": all_passed,
        "cases": results,
    }
    print(json.dumps(payload, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
