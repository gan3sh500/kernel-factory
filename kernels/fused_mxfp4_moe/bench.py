import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT))

from fused_mxfp4_moe import (
    fused_mxfp4_moe_inference,
    fused_mxfp4_moe_training,
    fused_mxfp4_moe_compile,
)
from reference import reference_mxfp4_moe, make_mxfp4_inputs


def time_cold(fn, warmup=5, iters=20):
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int8, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        flush.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2], torch.cuda.max_memory_allocated() / 1e6


def main():
    configs = [
        {"label": "gpt_oss_32e_2880x2880_S1024", "E": 32, "S": 1024, "N": 2880, "K": 2880},
        {"label": "gpt_oss_128e_2880x2880_S2048", "E": 128, "S": 2048, "N": 2880, "K": 2880},
    ]
    benchmarks = []
    for cfg in configs:
        x, wb, ws, offs = make_mxfp4_inputs(cfg["E"], cfg["S"], cfg["N"], cfg["K"], torch.bfloat16, "cuda")
        dy = torch.randn((cfg["S"], cfg["N"]), device="cuda", dtype=torch.bfloat16)

        with torch.no_grad():
            ref_inf_ms, ref_inf_mb = time_cold(lambda: reference_mxfp4_moe(x, wb, ws, offs))
            kern_inf_ms, kern_inf_mb = time_cold(lambda: fused_mxfp4_moe_inference(x, wb, ws, offs))
            comp_fn = torch.compile(fused_mxfp4_moe_compile, fullgraph=True)
            comp_inf_ms, _ = time_cold(lambda: comp_fn(x, wb, ws, offs))

        def ref_train():
            xr = x.detach().requires_grad_(True)
            y = reference_mxfp4_moe(xr, wb, ws, offs)
            y.backward(dy)

        def kern_train():
            xk = x.detach().requires_grad_(True)
            y = fused_mxfp4_moe_training(xk, wb, ws, offs)
            y.backward(dy)

        ref_tr_ms, ref_tr_mb = time_cold(ref_train)
        kern_tr_ms, kern_tr_mb = time_cold(kern_train)

        benchmarks.append({
            "label": cfg["label"],
            "dtype": "bfloat16",
            "shape": [cfg["E"], cfg["S"], cfg["N"], cfg["K"]],
            "inference": {
                "reference_ms": round(ref_inf_ms, 4),
                "kernel_ms": round(kern_inf_ms, 4),
                "speedup": round(ref_inf_ms / kern_inf_ms, 3),
                "reference_peak_mb": round(ref_inf_mb, 1),
                "kernel_peak_mb": round(kern_inf_mb, 1),
            },
            "compile": {
                "kernel_ms": round(comp_inf_ms, 4),
                "speedup_vs_eager": round(ref_inf_ms / comp_inf_ms, 3),
            },
            "training_fwd_bwd": {
                "reference_ms": round(ref_tr_ms, 4),
                "kernel_ms": round(kern_tr_ms, 4),
                "speedup": round(ref_tr_ms / kern_tr_ms, 3),
                "reference_peak_mb": round(ref_tr_mb, 1),
                "kernel_peak_mb": round(kern_tr_mb, 1),
            },
        })

    print(json.dumps({"op": "fused_mxfp4_moe", "device": "cuda", "benchmarks": benchmarks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
