import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT))

from xlstm_mlstm import xlstm_mlstm_forward_triton, xlstm_mlstm_compile
from reference import reference_xlstm_mlstm, make_mlstm_inputs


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
        {"label": "xlstm_7b_L512_H8_D64x128", "B": 4, "H": 8, "L": 512, "DK": 64, "DV": 128},
        {"label": "xlstm_7b_L2048_H8_D64x128", "B": 4, "H": 8, "L": 2048, "DK": 64, "DV": 128},
    ]
    benchmarks = []
    for cfg in configs:
        q, k, v, ig, fg = make_mlstm_inputs(cfg["B"], cfg["H"], cfg["L"], cfg["DK"], cfg["DV"], torch.bfloat16, "cuda")
        with torch.no_grad():
            kern_ms = time_cold(lambda: xlstm_mlstm_forward_triton(q, k, v, ig, fg))
            comp_fn = torch.compile(xlstm_mlstm_compile, fullgraph=True)
            comp_ms = time_cold(lambda: comp_fn(q, k, v, ig, fg))
        benchmarks.append({
            "label": cfg["label"],
            "dtype": "bfloat16",
            "kernel_ms": round(kern_ms, 4),
            "compile_ms": round(comp_ms, 4),
        })

    print(json.dumps({"op": "xlstm_mlstm", "device": "cuda", "benchmarks": benchmarks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
