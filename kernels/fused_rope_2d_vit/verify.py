"""Standalone 3-mode verification for fused_rope_2d_vit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_rope_2d_vit import (
    fused_rope_2d_vit_compile,
    fused_rope_2d_vit_inference,
    fused_rope_2d_vit_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_rope_2d_vit_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_rope_2d_vit_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, H, gh, gw, D = tc["B"], tc["H"], tc["gh"], tc["gw"], tc["D"]
        L = gh * gw
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        q = torch.randn((B, H, L, D), device=device, dtype=dtype)
        k = torch.randn((B, H, L, D), device=device, dtype=dtype)
        th = torch.randn((gh, D // 4), device=device, dtype=torch.float32)
        tw = torch.randn((gw, D // 4), device=device, dtype=torch.float32)
        ch, sh = torch.cos(th).to(dtype), torch.sin(th).to(dtype)
        cw, sw = torch.cos(tw).to(dtype), torch.sin(tw).to(dtype)

        rq, rk = reference_forward(q, k, ch, sh, cw, sw, gh, gw)
        iq, ik = fused_rope_2d_vit_inference(q, k, ch, sh, cw, sw, gh, gw)
        inf_pass = bool(torch.allclose(iq, rq, atol=atol, rtol=rtol)) and bool(torch.allclose(ik, rk, atol=atol, rtol=rtol))

        q_r, k_r = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        dqo, dko = torch.randn_like(q), torch.randn_like(k)
        oq_r, ok_r = reference_forward(q_r, k_r, ch, sh, cw, sw, gh, gw)
        (oq_r * dqo + ok_r * dko).sum().backward()

        q_t, k_t = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        oq_t, ok_t = fused_rope_2d_vit_training(q_t, k_t, ch, sh, cw, sw, gh, gw)
        (oq_t * dqo + ok_t * dko).sum().backward()

        bwd_atol = 5e-2 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 1e-4)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        tr_pass = bool(torch.allclose(q_t.grad, q_r.grad, atol=bwd_atol, rtol=bwd_rtol)) and bool(
            torch.allclose(k_t.grad, k_r.grad, atol=bwd_atol, rtol=bwd_rtol)
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            cq, ck = compiled_fn(q, k, ch, sh, cw, sw, gh, gw)
            comp_mode = "fullgraph"
        else:
            cq, ck = fused_rope_2d_vit_compile(q, k, ch, sh, cw, sw, gh, gw)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(cq, rq, atol=atol, rtol=rtol)) and bool(torch.allclose(ck, rk, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "shape": [B, H, L, D],
                "grid": [gh, gw],
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_rope_2d_vit", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
