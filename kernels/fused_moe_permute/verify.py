"""Standalone 3-mode verification for fused_moe_permute."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_moe_permute import (
    fused_moe_permute_compile,
    fused_moe_permute_inference,
    fused_moe_permute_training,
)
from reference import get_test_cases, make_moe_routing, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_moe_permute_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_moe_permute_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        N, D, K, E = tc["N"], tc["D"], tc["K"], tc["E"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        expert_out = torch.randn((N * K, D), device=device, dtype=dtype)
        inv_perm, topk_weights = make_moe_routing(N, K, E, device, dtype)

        ref_y = reference_forward(expert_out, inv_perm, topk_weights)
        inf_y = fused_moe_permute_inference(expert_out, inv_perm, topk_weights)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        e_r, w_r = expert_out.clone().requires_grad_(True), topk_weights.clone().requires_grad_(True)
        dy = torch.randn_like(ref_y)
        reference_forward(e_r, inv_perm, w_r).backward(dy)

        e_t, w_t = expert_out.clone().requires_grad_(True), topk_weights.clone().requires_grad_(True)
        fused_moe_permute_training(e_t, inv_perm, w_t).backward(dy)

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 1e-3)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        tr_pass = bool(torch.allclose(e_t.grad, e_r.grad, atol=bwd_atol, rtol=bwd_rtol)) and bool(
            torch.allclose(w_t.grad, w_r.grad, atol=bwd_atol, rtol=bwd_rtol)
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(expert_out, inv_perm, topk_weights)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_moe_permute_compile(expert_out, inv_perm, topk_weights)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "N": N,
                "D": D,
                "K": K,
                "E": E,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_moe_permute", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
