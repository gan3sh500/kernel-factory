"""Standalone numerical accuracy verification harness for mamba_rms_norm_gated."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from mamba_rms_norm_gated import mamba_rms_norm_gated as kernel_fn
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

    for shape, group_size, use_gate, dtype_name in get_test_cases():
        dtype = DTYPE_MAP[dtype_name]
        if device == "cpu" and dtype == torch.float16:
            continue
        x = torch.randn(shape, device=device, dtype=dtype)
        weight = torch.randn(shape[-1], device=device, dtype=dtype)
        gate = torch.randn(shape, device=device, dtype=dtype) if use_gate else None

        ref = reference_forward(x, weight, gate=gate, group_size=group_size)
        out = kernel_fn(x, weight, gate=gate, group_size=group_size)

        atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
        rtol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        max_diff = float((out - ref).abs().max().item())
        passed = bool(torch.allclose(out, ref, atol=atol, rtol=rtol))
        all_passed = all_passed and passed
        results.append(
            {
                "shape": list(shape),
                "group_size": group_size,
                "use_gate": use_gate,
                "dtype": dtype_name,
                "device": device,
                "max_abs_diff": max_diff,
                "passed": passed,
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
