import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT))

from zonos3_gdn import zonos3_gdn_forward_triton, zonos3_gdn_compile
from reference import reference_zonos3_gdn_core, make_zonos3_inputs


def time_cold(fn, warmup=5, iters=20):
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
        {"label": "zonos3_L512_HK8_HV16_D64", "B": 4, "L": 512, "HK": 8, "HV": 16, "DK": 64, "DV": 64},
        {"label": "zonos3_L2048_HK8_HV16_D64", "B": 4, "L": 2048, "HK": 8, "HV": 16, "DK": 64, "DV": 64},
    ]
    benchmarks = []
    for cfg in configs:
        args = make_zonos3_inputs(cfg["B"], cfg["L"], cfg["HK"], cfg["HV"], cfg["DK"], cfg["DV"], torch.bfloat16, "cuda")
        with torch.no_grad():
            ref_ms = time_cold(lambda: reference_zonos3_gdn_core(*args), warmup=2, iters=5)
            kern_ms = time_cold(lambda: zonos3_gdn_forward_triton(*args))
            comp_fn = torch.compile(zonos3_gdn_compile, fullgraph=True)
            comp_ms = time_cold(lambda: comp_fn(*args))

        benchmarks.append({
            "label": cfg["label"],
            "dtype": "bfloat16",
            "inference": {
                "reference_ms": round(ref_ms, 4),
                "kernel_ms": round(kern_ms, 4),
                "speedup": round(ref_ms / kern_ms, 2),
            },
            "compile": {
                "kernel_ms": round(comp_ms, 4),
                "speedup_vs_eager": round(ref_ms / comp_ms, 2),
            },
        })

    print(json.dumps({"op": "zonos3_gdn", "device": "cuda", "benchmarks": benchmarks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
