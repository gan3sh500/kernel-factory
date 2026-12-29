"""Standalone 3-mode verification for fused_mrope_3d."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_mrope_3d import (
    fused_mrope_3d_compile,
    fused_mrope_3d_inference,
    fused_mrope_3d_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_mrope_3d_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_mrope_3d_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, L, H_q, H_k, D, sec = tc["B"], tc["L"], tc["H_q"], tc["H_k"], tc["D"], tc["section"]
        atol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        q = torch.randn((B, L, H_q, D), device=device, dtype=dtype)
        k = torch.randn((B, L, H_k, D), device=device, dtype=dtype)
        angles = torch.randn((3, B, L, D // 2), device=device, dtype=torch.float32)
        cos, sin = angles.cos(), angles.sin()

        ref_q, ref_k = reference_forward(q, k, cos, sin, sec)
        inf_q, inf_k = fused_mrope_3d_inference(q, k, cos, sin, sec)
        inf_pass = bool(torch.allclose(inf_q, ref_q, atol=atol, rtol=rtol)) and bool(
            torch.allclose(inf_k, ref_k, atol=atol, rtol=rtol)
        )

        q_r, k_r = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        dqo, dko = torch.randn_like(q), torch.randn_like(k)
        rq, rk = reference_forward(q_r, k_r, cos, sin, sec)
        ((rq * dqo).sum() + (rk * dko).sum()).backward()

        q_t, k_t = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        tq, tk = fused_mrope_3d_training(q_t, k_t, cos, sin, sec)
        ((tq * dqo).sum() + (tk * dko).sum()).backward()

        tr_pass = bool(torch.allclose(q_t.grad, q_r.grad, atol=atol, rtol=rtol)) and bool(
            torch.allclose(k_t.grad, k_r.grad, atol=atol, rtol=rtol)
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            cq, ck = compiled_fn(q, k, cos, sin, sec)
            comp_mode = "fullgraph"
        else:
            cq, ck = fused_mrope_3d_compile(q, k, cos, sin, sec)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(cq, ref_q, atol=atol, rtol=rtol)) and bool(
            torch.allclose(ck, ref_k, atol=atol, rtol=rtol)
        )

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append({**tc, "section": list(sec), "inference_passed": inf_pass, "training_passed": tr_pass, "compile_passed": comp_pass, "compile_mode": comp_mode, "passed": passed})

    print(json.dumps({"op": "fused_mrope_3d", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
