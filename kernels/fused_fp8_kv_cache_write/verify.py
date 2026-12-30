"""Standalone 3-mode verification for fused_fp8_kv_cache_write."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_fp8_kv_cache_write import (
    fused_fp8_kv_cache_write_compile,
    fused_fp8_kv_cache_write_inference,
    fused_fp8_kv_cache_write_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_fp8_kv_cache_write_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_fp8_kv_cache_write_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, H, L_new, MAX_L, D = tc["B"], tc["H"], tc["L_new"], tc["MAX_L"], tc["D"]

        k = torch.randn((B, H, L_new, D), device=device, dtype=dtype)
        v = torch.randn((B, H, L_new, D), device=device, dtype=dtype)
        slots = torch.arange(10, 10 + L_new, device=device, dtype=torch.int64)

        def make_caches():
            return (
                torch.zeros((B, H, MAX_L, D), device=device, dtype=torch.float8_e4m3fn),
                torch.zeros((B, H, MAX_L, D), device=device, dtype=torch.float8_e4m3fn),
                torch.zeros((B, H, MAX_L), device=device, dtype=torch.float32),
                torch.zeros((B, H, MAX_L), device=device, dtype=torch.float32),
            )

        rkc, rvc, rks, rvs = reference_forward(k, v, *make_caches(), slots)
        ikc, ivc, iks, ivs = fused_fp8_kv_cache_write_inference(k, v, *make_caches(), slots)
        # 1 ULP in float8_e4m3fn (3 mantissa bits) is 12.5% (rtol=0.15)
        inf_pass = (
            bool(torch.allclose(iks, rks, atol=1e-5, rtol=1e-4))
            and bool(torch.allclose(ivs, rvs, atol=1e-5, rtol=1e-4))
            and bool(torch.allclose(ikc.float(), rkc.float(), atol=1.0, rtol=0.15))
            and bool(torch.allclose(ivc.float(), rvc.float(), atol=1.0, rtol=0.15))
        )

        tkc, tvc, tks, tvs = fused_fp8_kv_cache_write_training(k, v, *make_caches(), slots)
        tr_pass = bool(torch.allclose(tks, rks, atol=1e-5, rtol=1e-4))

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            ckc, cvc, cks, cvs = compiled_fn(k, v, *make_caches(), slots)
            comp_mode = "fullgraph"
        else:
            ckc, cvc, cks, cvs = fused_fp8_kv_cache_write_compile(k, v, *make_caches(), slots)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = (
            bool(torch.allclose(cks, rks, atol=1e-5, rtol=1e-4))
            and bool(torch.allclose(cvs, rvs, atol=1e-5, rtol=1e-4))
            and bool(torch.allclose(ckc.float(), rkc.float(), atol=1.0, rtol=0.15))
        )

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "B": B,
                "H": H,
                "L_new": L_new,
                "MAX_L": MAX_L,
                "D": D,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_fp8_kv_cache_write", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
