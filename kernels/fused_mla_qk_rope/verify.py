"""Standalone 3-mode verification for fused_mla_qk_rope."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_mla_qk_rope import (
    fused_mla_qk_rope_compile,
    fused_mla_qk_rope_inference,
    fused_mla_qk_rope_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_mla_qk_rope_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_mla_qk_rope_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, L, H, Dn, Dp = tc["B"], tc["L"], tc["H"], tc["D_nope"], tc["D_pe"]
        atol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        qn = torch.randn((B, L, H, Dn), device=device, dtype=dtype)
        qp = torch.randn((B, L, H, Dp), device=device, dtype=dtype)
        kn = torch.randn((B, L, H, Dn), device=device, dtype=dtype)
        kp = torch.randn((B, L, 1, Dp), device=device, dtype=dtype)
        angles = torch.randn((L, Dp // 2), device=device, dtype=torch.float32)
        cos, sin = angles.cos(), angles.sin()

        ref_q, ref_k = reference_forward(qn, qp, kn, kp, cos, sin)
        inf_q, inf_k = fused_mla_qk_rope_inference(qn, qp, kn, kp, cos, sin)
        inf_pass = bool(torch.allclose(inf_q, ref_q, atol=atol, rtol=rtol)) and bool(
            torch.allclose(inf_k, ref_k, atol=atol, rtol=rtol)
        )

        qn_r, qp_r, kn_r, kp_r = [t.clone().requires_grad_(True) for t in (qn, qp, kn, kp)]
        dqo, dko = torch.randn_like(ref_q), torch.randn_like(ref_k)
        rq, rk = reference_forward(qn_r, qp_r, kn_r, kp_r, cos, sin)
        ((rq * dqo).sum() + (rk * dko).sum()).backward()

        qn_t, qp_t, kn_t, kp_t = [t.clone().requires_grad_(True) for t in (qn, qp, kn, kp)]
        tq, tk = fused_mla_qk_rope_training(qn_t, qp_t, kn_t, kp_t, cos, sin)
        ((tq * dqo).sum() + (tk * dko).sum()).backward()

        kp_atol = 2e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 1e-4)
        tr_pass = (
            bool(torch.allclose(qn_t.grad, qn_r.grad, atol=atol, rtol=rtol))
            and bool(torch.allclose(qp_t.grad, qp_r.grad, atol=atol, rtol=rtol))
            and bool(torch.allclose(kn_t.grad, kn_r.grad, atol=atol, rtol=rtol))
            and bool(torch.allclose(kp_t.grad, kp_r.grad, atol=kp_atol, rtol=5e-2))
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            cq, ck = compiled_fn(qn, qp, kn, kp, cos, sin)
            comp_mode = "fullgraph"
        else:
            cq, ck = fused_mla_qk_rope_compile(qn, qp, kn, kp, cos, sin)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(cq, ref_q, atol=atol, rtol=rtol)) and bool(
            torch.allclose(ck, ref_k, atol=atol, rtol=rtol)
        )

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append({**tc, "inference_passed": inf_pass, "training_passed": tr_pass, "compile_passed": comp_pass, "compile_mode": comp_mode, "passed": passed})

    print(json.dumps({"op": "fused_mla_qk_rope", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
