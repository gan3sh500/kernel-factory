"""Standalone 3-mode (inference, training, compile) accuracy verification for mamba_rms_norm_gated."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from mamba_rms_norm_gated import (
    mamba_rms_norm_gated_compile,
    mamba_rms_norm_gated_inference,
    mamba_rms_norm_gated_training,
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
        torch.compile(mamba_rms_norm_gated_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else mamba_rms_norm_gated_compile
    )

    for shape, group_size, use_gate, dtype_name in get_test_cases():
        dtype = DTYPE_MAP[dtype_name]
        if device == "cpu" and dtype == torch.float16:
            continue

        atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
        rtol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4

        x = torch.randn(shape, device=device, dtype=dtype)
        weight = torch.randn(shape[-1], device=device, dtype=dtype)
        gate = torch.randn(shape, device=device, dtype=dtype) if use_gate else None

        # 1. Inference mode
        ref_y = reference_forward(x, weight, gate=gate, group_size=group_size)
        inf_y = mamba_rms_norm_gated_inference(x, weight, gate=gate, group_size=group_size)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        # 2. Training mode (forward + backward)
        x_ref = x.clone().detach().requires_grad_(True)
        w_ref = weight.clone().detach().requires_grad_(True)
        g_ref = gate.clone().detach().requires_grad_(True) if use_gate else None
        dy = torch.randn_like(x)
        reference_forward(x_ref, w_ref, gate=g_ref, group_size=group_size).backward(dy)

        x_tr = x.clone().detach().requires_grad_(True)
        w_tr = weight.clone().detach().requires_grad_(True)
        g_tr = gate.clone().detach().requires_grad_(True) if use_gate else None
        tr_y = mamba_rms_norm_gated_training(x_tr, w_tr, gate=g_tr, group_size=group_size)
        tr_y.backward(dy)

        bwd_atol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        tr_pass = (
            bool(torch.allclose(tr_y, ref_y, atol=atol, rtol=rtol))
            and bool(torch.allclose(x_tr.grad, x_ref.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(w_tr.grad, w_ref.grad, atol=bwd_atol, rtol=bwd_rtol))
            and (
                not use_gate
                or bool(torch.allclose(g_tr.grad, g_ref.grad, atol=bwd_atol, rtol=bwd_rtol))
            )
        )

        # 3. Compile mode (fullgraph=True when GPU supports native bf16, i.e., SM >= 8.0)
        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(x, weight, gate=gate, group_size=group_size)
            comp_note = "fullgraph"
        else:
            comp_y = mamba_rms_norm_gated_compile(x, weight, gate=gate, group_size=group_size)
            comp_note = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        case_passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and case_passed
        results.append(
            {
                "shape": list(shape),
                "group_size": group_size,
                "use_gate": use_gate,
                "dtype": dtype_name,
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_note,
                "passed": case_passed,
            }
        )

    payload = {
        "op": "mamba_rms_norm_gated",
        "device": device,
        "all_passed": all_passed,
        "cases": results,
    }
    print(json.dumps(payload, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
