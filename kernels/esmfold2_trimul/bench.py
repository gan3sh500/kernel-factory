import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT))

from esmfold2_trimul import (
    esmfold2_trimul_core_inference,
    esmfold2_trimul_core_training,
    esmfold2_trimul_core_compile,
)
from reference import reference_trimul_core, make_trimul_inputs


def time_cold(fn, warmup=5, iters=15):
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int8, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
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
    return times[len(times) // 2]


def main():
    configs = [
        {"label": "esmfold2_N256_D128_out", "B": 1, "N": 256, "D": 128, "outgoing": True},
        {"label": "esmfold2_N512_D128_out", "B": 1, "N": 512, "D": 128, "outgoing": True},
    ]
    benchmarks = []
    for cfg in configs:
        bundled, vis = make_trimul_inputs(cfg["B"], cfg["N"], cfg["D"], torch.bfloat16, "cuda")
        dy = torch.randn((cfg["B"], cfg["N"], cfg["N"], cfg["D"]), device="cuda", dtype=torch.bfloat16) * 0.25

        with torch.no_grad():
            ref_ms = time_cold(lambda: reference_trimul_core(bundled, vis, cfg["outgoing"]))
            kern_ms = time_cold(lambda: esmfold2_trimul_core_inference(bundled, vis, cfg["outgoing"]))
            comp_fn = torch.compile(esmfold2_trimul_core_compile, fullgraph=True)
            comp_ms = time_cold(lambda: comp_fn(bundled, vis, cfg["outgoing"]))

        def ref_tr():
            br = bundled.detach().requires_grad_(True)
            reference_trimul_core(br, vis, cfg["outgoing"]).backward(dy)

        def kern_tr():
            bk = bundled.detach().requires_grad_(True)
            esmfold2_trimul_core_training(bk, vis, cfg["outgoing"]).backward(dy)

        ref_tr_ms = time_cold(ref_tr)
        kern_tr_ms = time_cold(kern_tr)

        benchmarks.append({
            "label": cfg["label"],
            "dtype": "bfloat16",
            "inference": {"reference_ms": round(ref_ms, 3), "kernel_ms": round(kern_ms, 3), "speedup": round(ref_ms / kern_ms, 2)},
            "compile": {"kernel_ms": round(comp_ms, 3), "speedup_vs_eager": round(ref_ms / comp_ms, 2)},
            "training_fwd_bwd": {"reference_ms": round(ref_tr_ms, 3), "kernel_ms": round(kern_tr_ms, 3), "speedup": round(ref_tr_ms / kern_tr_ms, 2)},
        })

    print(json.dumps({"op": "esmfold2_trimul", "device": "cuda", "benchmarks": benchmarks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
