"""Standalone 3-mode verification for fused_adamw_8bit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_adamw_8bit import (
    fused_adamw_8bit_compile,
    fused_adamw_8bit_inference,
    fused_adamw_8bit_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_adamw_8bit_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_adamw_8bit_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        n = tc["n_elems"]
        bs = 256
        nb = n // bs
        atol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
        rtol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)

        p0 = torch.randn((n,), device=device, dtype=dtype)
        g = torch.randn((n,), device=device, dtype=dtype) * 0.1
        mq0 = torch.randint(-100, 100, (n,), device=device, dtype=torch.int8)
        ms0 = torch.rand((nb,), device=device, dtype=torch.float32) * 1e-3 + 1e-5
        vq0 = torch.randint(0, 200, (n,), device=device, dtype=torch.uint8)
        vs0 = torch.rand((nb,), device=device, dtype=torch.float32) * 1e-5 + 1e-7

        rp, rmq, rms, rvq, rvs = reference_forward(p0.clone(), g, mq0.clone(), ms0.clone(), vq0.clone(), vs0.clone(), step=5)
        ip, imq, ims, ivq, ivs = fused_adamw_8bit_inference(p0.clone(), g, mq0.clone(), ms0.clone(), vq0.clone(), vs0.clone(), step=5)
        inf_pass = (
            bool(torch.allclose(ip, rp, atol=atol, rtol=rtol))
            and bool(torch.allclose(ims, rms, atol=1e-5, rtol=1e-4))
            and bool(torch.allclose(ivs, rvs, atol=1e-6, rtol=1e-4))
        )

        tp, *_ = fused_adamw_8bit_training(p0.clone(), g, mq0.clone(), ms0.clone(), vq0.clone(), vs0.clone(), step=5)
        tr_pass = bool(torch.allclose(tp, rp, atol=atol, rtol=rtol))

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            cp, *_ = compiled_fn(p0.clone(), g, mq0.clone(), ms0.clone(), vq0.clone(), vs0.clone(), step=5)
            comp_mode = "fullgraph"
        else:
            cp, *_ = fused_adamw_8bit_compile(p0.clone(), g, mq0.clone(), ms0.clone(), vq0.clone(), vs0.clone(), step=5)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(cp, rp, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "n_elems": n,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_adamw_8bit", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
