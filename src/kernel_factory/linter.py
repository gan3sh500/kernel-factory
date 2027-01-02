"""CPU-side static GPU performance linter, occupancy estimator, and PTX auditor for Triton kernels.

Runs in <50 ms on CPU-only machines with zero GPU/PyTorch/Triton dependencies, catching
common Triton performance cliffs (stride-N loads, SFU ops in matmul loops, redundant scale
loads, runtime inner strides, SMEM overflow, empty 3D MoE grids, missing reset_to_zero,
int32 expert-stride overflow, and CPU-GPU syncs) before ever launching a GPU run.
"""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from kernel_factory.models import ConfigEstimate, LintFinding, LintReport, PtxAuditResult


@dataclass(frozen=True)
class GPUSpec:
    name: str
    arch: str
    sm_count: int
    smem_per_sm_kb: int
    regs_per_sm: int
    max_warps_per_sm: int
    hbm_bw_gbs: float
    bf16_tflops: float
    fp8_tflops: float | None
    l2_cache_mb: float
    tdp_watts: int

    @property
    def bf16_ridge_point(self) -> float:
        return round((self.bf16_tflops * 1000.0) / self.hbm_bw_gbs, 1)

    def to_summary(self) -> dict[str, Any]:
        d = asdict(self)
        d["bf16_ridge_flop_per_byte"] = self.bf16_ridge_point
        return d


GPU_SPECS: dict[str, GPUSpec] = {
    "t4": GPUSpec("NVIDIA T4", "sm_75", 40, 64, 65536, 32, 320.0, 65.0, None, 4.0, 70),
    "l4": GPUSpec("NVIDIA L4", "sm_89", 58, 99, 65536, 48, 300.0, 121.0, 242.0, 48.0, 72),
    "l40s": GPUSpec("NVIDIA L40S", "sm_89", 142, 99, 65536, 48, 864.0, 362.0, 733.0, 96.0, 350),
    "a100": GPUSpec("NVIDIA A100-80GB", "sm_80", 108, 164, 65536, 64, 2039.0, 312.0, None, 40.0, 400),
    "h100": GPUSpec("NVIDIA H100-SXM", "sm_90", 132, 228, 65536, 64, 3350.0, 989.0, 1979.0, 50.0, 700),
    "b200": GPUSpec("NVIDIA B200", "sm_100", 148, 228, 65536, 64, 8000.0, 2250.0, 4500.0, 126.0, 1000),
}

SFU_OPS = {"exp2", "exp", "sin", "cos", "log", "log2", "rsqrt"}
SYNC_METHODS = {"item", "tolist", "cpu", "numpy"}


def get_gpu_spec(gpu: str) -> GPUSpec:
    key = gpu.strip().lower()
    if key not in GPU_SPECS:
        valid = ", ".join(sorted(GPU_SPECS))
        raise ValueError(f"Unknown GPU '{gpu}'. Supported GPUs: {valid}")
    return GPU_SPECS[key]


def _attr_chain(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _attr_chain(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _is_triton_jit(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        name = _attr_chain(dec.func if isinstance(dec, ast.Call) else dec)
        if name.endswith("triton.jit") or name == "jit":
            return True
    return False


def _get_autotune_call(fn: ast.FunctionDef) -> ast.Call | None:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Call):
            name = _attr_chain(dec.func)
            if name.endswith("triton.autotune") or name == "autotune":
                return dec
    return None


def _const_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    return None


def _parse_autotune_configs(auto_call: ast.Call) -> list[tuple[dict[str, int], int, int]]:
    """Extract (block_dict, num_warps, num_stages) from @triton.autotune(configs=[...])."""
    configs_node = None
    for kw in auto_call.keywords:
        if kw.arg == "configs":
            configs_node = kw.value
            break
    if configs_node is None and auto_call.args:
        configs_node = auto_call.args[0]
    if not isinstance(configs_node, (ast.List, ast.Tuple)):
        return []

    parsed: list[tuple[dict[str, int], int, int]] = []
    for item in configs_node.elts:
        if not isinstance(item, ast.Call):
            continue
        cname = _attr_chain(item.func)
        if not (cname.endswith("Config") or cname == "Config"):
            continue
        block_dict: dict[str, int] = {}
        num_warps = 4
        num_stages = 2
        if item.args and isinstance(item.args[0], ast.Dict):
            for k, v in zip(item.args[0].keys, item.args[0].values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    iv = _const_int(v)
                    if iv is not None:
                        block_dict[k.value] = iv
        for kw in item.keywords:
            iv = _const_int(kw.value)
            if kw.arg == "num_warps" and iv is not None:
                num_warps = iv
            elif kw.arg == "num_stages" and iv is not None:
                num_stages = iv
        parsed.append((block_dict, num_warps, num_stages))
    return parsed


def _estimate_config(
    kernel_name: str,
    block_dict: dict[str, int],
    num_warps: int,
    num_stages: int,
    is_quantized: bool,
    gpu_spec: GPUSpec,
) -> ConfigEstimate | None:
    bm = block_dict.get("BLOCK_M") or block_dict.get("BLOCK_SIZE_M")
    bn = block_dict.get("BLOCK_N") or block_dict.get("BLOCK_SIZE_N")
    bk = block_dict.get("BLOCK_K") or block_dict.get("BLOCK_SIZE_K")
    if not (bm and bn and bk):
        return None

    if is_quantized:
        # Activations in bf16/fp16 (2B), packed 4-bit weights (0.5B), block-32 scales (~1/32 B)
        stage_bytes = (bm * bk * 2) + (bn * (bk // 2)) + (bn * max(1, bk // 32))
    else:
        stage_bytes = (bm * bk + bn * bk) * 2

    est_smem_bytes = stage_bytes * max(1, num_stages)
    est_smem_kb = round(est_smem_bytes / 1024.0, 2)
    smem_limit_bytes = gpu_spec.smem_per_sm_kb * 1024
    fits = est_smem_bytes <= smem_limit_bytes

    if not fits or est_smem_bytes == 0:
        ctas_per_sm = 0
    else:
        by_smem = smem_limit_bytes // est_smem_bytes
        by_warps = gpu_spec.max_warps_per_sm // max(1, num_warps)
        ctas_per_sm = max(0, min(by_smem, by_warps))

    occ = round(min(100.0, (ctas_per_sm * num_warps / gpu_spec.max_warps_per_sm) * 100.0), 1)
    return ConfigEstimate(
        kernel=kernel_name,
        config={"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
        num_warps=num_warps,
        num_stages=num_stages,
        est_smem_kb=est_smem_kb,
        fits_smem=fits,
        est_ctas_per_sm=ctas_per_sm,
        est_occupancy_pct=occ,
    )


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _has_call(node: ast.AST, suffixes: set[str]) -> list[ast.Call]:
    found: list[ast.Call] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            name = _attr_chain(sub.func)
            tail = name.split(".")[-1]
            if name in suffixes or tail in suffixes:
                found.append(sub)
    return found


def _collect_arange_lineage(fn: ast.FunctionDef) -> tuple[set[str], dict[str, int], dict[str, int]]:
    """Track variables derived from tl.arange, non-unit stride multipliers, and floor-div divisors."""
    arange_vars: set[str] = set()
    strided_vars: dict[str, int] = {}
    floordiv_vars: dict[str, int] = {}

    # Two passes handle simple forward assignments (e.g. offs_kb = arange; offs_k_even = k0 + offs_kb * 2)
    for _ in range(3):
        for node in ast.walk(fn):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                continue
            target = node.targets[0].id
            val = node.value

            # Direct tl.arange(...)
            for sub in ast.walk(val):
                if isinstance(sub, ast.Call) and _attr_chain(sub.func).endswith("arange"):
                    arange_vars.add(target)

            used = _names_in(val)
            # Propagate arange lineage through simple offsets (k0 + offs_k)
            if used & arange_vars:
                # Check for non-unit integer multiplier (offs * 2) or floor-div (offs // 16)
                found_stride = None
                found_div = None
                for sub in ast.walk(val):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                        l_int, r_int = _const_int(sub.left), _const_int(sub.right)
                        if l_int is not None and l_int > 1 and (_names_in(sub.right) & arange_vars):
                            found_stride = l_int
                        elif r_int is not None and r_int > 1 and (_names_in(sub.left) & arange_vars):
                            found_stride = r_int
                    elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.FloorDiv):
                        r_int = _const_int(sub.right)
                        if r_int is not None and r_int >= 4 and (_names_in(sub.left) & arange_vars):
                            found_div = r_int
                if found_stride is not None:
                    strided_vars[target] = found_stride
                elif found_div is not None:
                    floordiv_vars[target] = found_div
                else:
                    # Inherit strided/floordiv if derived from one (e.g., offs_k_odd = offs_k_even + 1)
                    inherited_s = [strided_vars[u] for u in used if u in strided_vars]
                    inherited_d = [floordiv_vars[u] for u in used if u in floordiv_vars]
                    if inherited_s:
                        strided_vars[target] = inherited_s[0]
                    elif inherited_d:
                        floordiv_vars[target] = inherited_d[0]
                    else:
                        arange_vars.add(target)

    return arange_vars, strided_vars, floordiv_vars


def _is_inner_slice_with_runtime_stride(ptr_expr: ast.AST, arange_vars: set[str], stride_params: set[str]) -> str | None:
    """Detect `arange_var[None, :] * stride_foo` inside a pointer expression."""
    for sub in ast.walk(ptr_expr):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
            pairs = [(sub.left, sub.right), (sub.right, sub.left)]
            for idx_side, stride_side in pairs:
                if not (isinstance(stride_side, ast.Name) and stride_side.id in stride_params):
                    continue
                # Check if idx_side is `var[None, :]` (inner/last dim broadcast)
                if isinstance(idx_side, ast.Subscript) and isinstance(idx_side.slice, ast.Tuple):
                    elts = idx_side.slice.elts
                    if (
                        len(elts) == 2
                        and isinstance(elts[0], ast.Constant)
                        and elts[0].value is None
                        and isinstance(elts[1], ast.Slice)
                        and (_names_in(idx_side.value) & arange_vars)
                    ):
                        return stride_side.id
    return None


def _lint_triton_kernel(
    fn: ast.FunctionDef,
    all_jit_fns: dict[str, ast.FunctionDef],
    file_path: str,
    gpu_spec: GPUSpec,
) -> tuple[list[LintFinding], list[ConfigEstimate]]:
    findings: list[LintFinding] = []
    estimates: list[ConfigEstimate] = []
    kname = fn.name

    param_names = {a.arg for a in fn.args.args}
    stride_params = {p for p in param_names if p.startswith("stride_")}
    is_quantized = any(
        any(tok in p.lower() for tok in ("w_blocks", "packed", "qweight", "w_q", "w_scales", "mxfp4"))
        for p in param_names
    )

    dot_calls = _has_call(fn, {"tl.dot", "dot"})
    has_dot = len(dot_calls) > 0
    arange_vars, strided_vars, floordiv_vars = _collect_arange_lineage(fn)

    # 1. Autotune config checks (KF004, KF005, KF011)
    auto_call = _get_autotune_call(fn)
    if auto_call is not None:
        configs = _parse_autotune_configs(auto_call)
        if has_dot and configs:
            if all(stages >= 2 for _, _, stages in configs):
                sev = "high" if gpu_spec.smem_per_sm_kb <= 99 else "medium"
                findings.append(
                    LintFinding(
                        rule_id="KF004",
                        severity=sev,
                        file=file_path,
                        line=auto_call.lineno,
                        kernel=kname,
                        message="No conservative num_stages=1 fallback in @triton.autotune on a tl.dot kernel.",
                        suggestion="Include at least one num_stages=1 config to avoid OutOfResources on T4 (64 KB) / L4 (99 KB).",
                    )
                )

            for block_dict, nw, ns in configs:
                for dim_key in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"):
                    if dim_key in block_dict and block_dict[dim_key] < 16:
                        findings.append(
                            LintFinding(
                                rule_id="KF005",
                                severity="high",
                                file=file_path,
                                line=auto_call.lineno,
                                kernel=kname,
                                message=f"Invalid Tensor Core tile {dim_key}={block_dict[dim_key]} (< 16) for tl.dot.",
                                suggestion="Ensure BLOCK_M, BLOCK_N, BLOCK_K are >= 16 for tl.dot MMA instructions.",
                            )
                        )
                est = _estimate_config(kname, block_dict, nw, ns, is_quantized, gpu_spec)
                if est is not None:
                    estimates.append(est)
                    if not est.fits_smem:
                        findings.append(
                            LintFinding(
                                rule_id="KF005",
                                severity="high",
                                file=file_path,
                                line=auto_call.lineno,
                                kernel=kname,
                                message=(
                                    f"Config {est.config} (stages={ns}) estimates {est.est_smem_kb} KB SMEM "
                                    f"> {gpu_spec.smem_per_sm_kb} KB limit on {gpu_spec.name}."
                                ),
                                suggestion="Reduce num_stages or tile dimensions for this target GPU.",
                            )
                        )

        # KF011: atomic_add inside @triton.autotune without reset_to_zero
        atomic_calls = _has_call(fn, {"tl.atomic_add", "atomic_add"})
        has_reset = any(kw.arg == "reset_to_zero" for kw in auto_call.keywords)
        if atomic_calls and not has_reset:
            findings.append(
                LintFinding(
                    rule_id="KF011",
                    severity="high",
                    file=file_path,
                    line=atomic_calls[0].lineno,
                    kernel=kname,
                    message="tl.atomic_add used inside @triton.autotune without reset_to_zero=[...].",
                    suggestion="Pass reset_to_zero=['out_ptr'] to @triton.autotune so repeated benchmark trials don't accumulate stale values.",
                )
            )

    # 2. Strided loads/stores (KF001) & redundant floor-div scale loads (KF007)
    seen_kf001: set[str] = set()
    seen_kf007: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            cname = _attr_chain(node.func)
            if cname in ("tl.load", "tl.store") and node.args:
                ptr_names = _names_in(node.args[0])
                for sv, mult in strided_vars.items():
                    if sv in ptr_names and sv not in seen_kf001:
                        seen_kf001.add(sv)
                        findings.append(
                            LintFinding(
                                rule_id="KF001",
                                severity="high",
                                file=file_path,
                                line=node.lineno,
                                kernel=kname,
                                message=f"Non-unit stride-{mult} index '{sv}' in {cname} kills 128-bit coalesced loads/cp.async.",
                                suggestion="Load/store contiguously (stride 1) and unpack/interleave elements in registers with tl.interleave.",
                            )
                        )
                for dv, divisor in floordiv_vars.items():
                    if dv in ptr_names and dv not in seen_kf007 and cname == "tl.load":
                        seen_kf007.add(dv)
                        findings.append(
                            LintFinding(
                                rule_id="KF007",
                                severity="high",
                                file=file_path,
                                line=node.lineno,
                                kernel=kname,
                                message=f"Index '{dv}' divides tl.arange by {divisor} inside tl.load ({divisor}x redundant memory loads).",
                                suggestion=f"Load only (BLOCK_N, BLOCK_K // group_size) values and expand in registers via tl.broadcast_to.",
                            )
                        )

    # 3. Inner loop analysis (KF002, KF003, KF006, KF012)
    for loop in [n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While))]:
        loop_dots = _has_call(loop, {"tl.dot", "dot"})
        if not loop_dots:
            continue

        # KF002: SFU ops inside tl.dot loop (direct or 1-hop @triton.jit helper)
        has_softmax_max = bool(_has_call(loop, {"tl.max", "max"}))
        seen_kf002_helpers: set[str] = set()
        seen_kf002_direct = False
        for call in [n for n in ast.walk(loop) if isinstance(n, ast.Call)]:
            cname = _attr_chain(call.func)
            tail = cname.split(".")[-1]
            # 1-hop @triton.jit helper call (e.g. _decode_e2m1 calling tl.exp2) -> HIGH
            if cname in all_jit_fns and cname != kname and cname not in seen_kf002_helpers:
                helper = all_jit_fns[cname]
                for hcall in [n for n in ast.walk(helper) if isinstance(n, ast.Call)]:
                    hname = _attr_chain(hcall.func)
                    htail = hname.split(".")[-1]
                    if htail in SFU_OPS:
                        seen_kf002_helpers.add(cname)
                        findings.append(
                            LintFinding(
                                rule_id="KF002",
                                severity="high",
                                file=file_path,
                                line=call.lineno,
                                kernel=kname,
                                message=(
                                    f"Helper '{cname}' called inside tl.dot loop invokes SFU op '{hname}' "
                                    f"(line {hcall.lineno}; 1/4 ALU throughput on SM80/SM89)."
                                ),
                                suggestion="Replace SFU decode with pure-integer bit-manipulation / bitcast.",
                            )
                        )
                        break
            # Direct SFU call in quantized GEMM loop -> HIGH; in general non-softmax loop -> INFO (once per loop)
            elif tail in SFU_OPS and not (tail in ("exp", "exp2") and has_softmax_max):
                if is_quantized:
                    findings.append(
                        LintFinding(
                            rule_id="KF002",
                            severity="high",
                            file=file_path,
                            line=call.lineno,
                            kernel=kname,
                            message=f"SFU transcendental '{cname}' inside quantized tl.dot loop (1/4 ALU throughput on SM80/SM89).",
                            suggestion="Replace with pure-integer bit-packing or hoist outside the inner K-loop.",
                        )
                    )
                elif not seen_kf002_direct:
                    seen_kf002_direct = True
                    findings.append(
                        LintFinding(
                            rule_id="KF002",
                            severity="info",
                            file=file_path,
                            line=call.lineno,
                            kernel=kname,
                            message=f"SFU op '{cname}' inside tl.dot loop (1/4 ALU rate; ignore if mathematically intrinsic like decay/softmax).",
                            suggestion="Verify via Proton whether SFU throughput bottlenecks the loop; use tl.exp2(x * log2e) over tl.exp(x) where possible.",
                        )
                    )

        # KF003 & KF006: Inner-loop tl.load checks
        loop_loads = _has_call(loop, {"tl.load"})
        has_eviction = any(
            any(kw.arg == "eviction_policy" for kw in ld.keywords)
            for ld in loop_loads
        )
        if len(loop_loads) >= 2 and not has_eviction:
            findings.append(
                LintFinding(
                    rule_id="KF006",
                    severity="medium",
                    file=file_path,
                    line=loop.lineno,
                    kernel=kname,
                    message="No eviction_policy cache hints on tl.load calls inside tl.dot loop.",
                    suggestion="Use eviction_policy='evict_first' on streaming weights and 'evict_last' on L2-reused activations.",
                )
            )

        reported_strides: set[str] = set()
        for ld in loop_loads:
            if not ld.args:
                continue
            bad_stride = _is_inner_slice_with_runtime_stride(ld.args[0], arange_vars, stride_params)
            if bad_stride and bad_stride not in reported_strides:
                reported_strides.add(bad_stride)
                findings.append(
                    LintFinding(
                        rule_id="KF003",
                        severity="medium",
                        file=file_path,
                        line=ld.lineno,
                        kernel=kname,
                        message=f"Runtime inner-axis stride '{bad_stride}' in tl.load inside tl.dot loop.",
                        suggestion=f"Enforce .contiguous() in the launcher and hardcode unit stride 1 instead of '* {bad_stride}' for guaranteed 128-bit cp.async.",
                    )
                )

        # KF012: Two tl.dot calls accumulating into the same acc inside one K-loop
        if len(loop_dots) >= 2:
            acc_targets = []
            for stmt in loop.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.Call)
                    and _attr_chain(stmt.value.func) in ("tl.dot", "dot")
                    and len(stmt.value.args) >= 3
                    and isinstance(stmt.value.args[2], ast.Name)
                    and stmt.value.args[2].id == stmt.targets[0].id
                ):
                    acc_targets.append(stmt.targets[0].id)
            if len(acc_targets) >= 2 and len(set(acc_targets)) < len(acc_targets):
                findings.append(
                    LintFinding(
                        rule_id="KF012",
                        severity="medium",
                        file=file_path,
                        line=loop_dots[0].lineno,
                        kernel=kname,
                        message="Multiple half-K tl.dot calls accumulating into the same accumulator per loop iteration.",
                        suggestion="Interleave operands in registers (tl.interleave) to issue a single full-K tl.dot.",
                    )
                )

    # 4. KF008: Potential int32 expert/3D stride overflow
    i64_vars: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Call) and _attr_chain(sub.func).endswith(".to"):
                    if any(_attr_chain(a) == "tl.int64" for a in sub.args):
                        i64_vars.add(node.targets[0].id)

    expert_strides = {p for p in stride_params if re.search(r"stride_(?:d?w|s)?e$|stride_expert", p)}
    if expert_strides:
        seen_kf008: set[str] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                for s_side, i_side in ((node.left, node.right), (node.right, node.left)):
                    if isinstance(s_side, ast.Name) and s_side.id in expert_strides:
                        idx_is_i64 = (
                            (isinstance(i_side, ast.Name) and i_side.id in i64_vars)
                            or (
                                isinstance(i_side, ast.Call)
                                and _attr_chain(i_side.func).endswith(".to")
                                and any(_attr_chain(a) == "tl.int64" for a in i_side.args)
                            )
                        )
                        if not idx_is_i64 and s_side.id not in seen_kf008:
                            seen_kf008.add(s_side.id)
                            findings.append(
                                LintFinding(
                                    rule_id="KF008",
                                    severity="high",
                                    file=file_path,
                                    line=node.lineno,
                                    kernel=kname,
                                    message=f"3D/expert pointer offset multiplies by '{s_side.id}' without casting index to tl.int64.",
                                    suggestion="Cast expert index via e.to(tl.int64) before multiplying by 3D weight strides to prevent int32 overflow on large E.",
                                )
                            )

    return findings, estimates


def _iter_module_functions(stmts: list[ast.stmt]) -> list[ast.FunctionDef]:
    """Collect module-level FunctionDefs, including those guarded by `if HAS_TRITON:` / `try:`."""
    fns: list[ast.FunctionDef] = []
    for node in stmts:
        if isinstance(node, ast.FunctionDef):
            fns.append(node)
        elif isinstance(node, ast.If):
            fns.extend(_iter_module_functions(node.body))
            fns.extend(_iter_module_functions(node.orelse))
        elif isinstance(node, ast.Try):
            fns.extend(_iter_module_functions(node.body))
            fns.extend(_iter_module_functions(node.orelse))
            for h in node.handlers:
                fns.extend(_iter_module_functions(h.body))
    return fns


def _lint_host_launchers(tree: ast.Module, file_path: str) -> list[LintFinding]:
    """Check non-@triton.jit host launcher code for CPU syncs (KF010) and sparse 3D MoE grids (KF009)."""
    findings: list[LintFinding] = []
    for node in _iter_module_functions(tree.body):
        if _is_triton_jit(node):
            continue
        fname = node.name
        if "fallback" in fname.lower() or "reference" in fname.lower():
            continue

        # KF010: CPU-GPU sync in launcher/custom_op
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in SYNC_METHODS:
                findings.append(
                    LintFinding(
                        rule_id="KF010",
                        severity="high",
                        file=file_path,
                        line=sub.lineno,
                        kernel=fname,
                        message=f"Host-device sync '.{sub.func.attr}()' inside launcher breaks CUDA Graphs and torch.compile(fullgraph=True).",
                        suggestion="Compute bounds/grids purely from tensor shapes or GPU tensors without synchronizing to CPU.",
                    )
                )

        # KF009: Sparse 3D MoE grid (..., cdiv(S, BLOCK_M), E)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Lambda) and isinstance(sub.body, ast.Tuple) and len(sub.body.elts) == 3:
                elt_strs = [ast.unparse(e) for e in sub.body.elts]
                has_cdiv_s = any("cdiv(S," in s or "cdiv(M," in s or "cdiv(num_tokens," in s for s in elt_strs)
                has_e = any(s.strip() in ("E", "num_experts", "n_experts") for s in elt_strs)
                if has_cdiv_s and has_e:
                    findings.append(
                        LintFinding(
                            rule_id="KF009",
                            severity="medium",
                            file=file_path,
                            line=sub.lineno,
                            kernel=fname,
                            message=f"Sparse 3D MoE grid ({', '.join(elt_strs)}) launches 90-98% empty CTAs at E>=32.",
                            suggestion="Use a compact 2D M-tile grid (cdiv(N, BLOCK_N), S // BLOCK_M + E) with in-kernel offset lookup (zero CPU sync).",
                        )
                    )
    return findings


def audit_ptx(ptx_path: Path, gpu: str = "l4") -> tuple[PtxAuditResult, list[LintFinding]]:
    """Parse a PTX file for vectorization, SFU ops, MMA ops, and local-memory register spills."""
    gpu_spec = get_gpu_spec(gpu)
    text = ptx_path.read_text(encoding="utf-8", errors="replace")

    vec128 = len(re.findall(r"\bld\.global(?:\.\w+)*\.v4\.", text))
    cp_async = len(re.findall(r"\bcp\.async\.(?:cg|ca)\.shared\.global\b", text))
    narrow = len(re.findall(r"\bld\.global(?:\.\w+)*\.(?:u8|s8|b8|u16|s16|b16)\b", text))
    mma = len(re.findall(r"\b(?:mma\.sync|wgmma\.mma_async)\b", text))
    sfu = len(re.findall(r"\b(?:ex2|rcp|rsqrt|sin|cos|lg2)\.approx\b", text))
    lmem = len(re.findall(r"\b(?:ld|st)\.local\.", text))

    result = PtxAuditResult(
        ptx_file=str(ptx_path),
        gpu=gpu_spec.name,
        vec128_loads=vec128,
        narrow_loads=narrow,
        cp_async_ops=cp_async,
        mma_ops=mma,
        sfu_ops=sfu,
        local_mem_ops=lmem,
    )
    findings: list[LintFinding] = []

    if lmem > 0:
        findings.append(
            LintFinding(
                rule_id="PTX001",
                severity="high",
                file=str(ptx_path),
                line=1,
                kernel=ptx_path.stem,
                message=f"Detected {lmem} ld.local/st.local instructions (register spilling to local memory!).",
                suggestion="Reduce tile size, num_stages, or live fp32 intermediates to eliminate register spills.",
            )
        )
    if narrow > 0 and (vec128 + cp_async) == 0:
        findings.append(
            LintFinding(
                rule_id="PTX002",
                severity="high",
                file=str(ptx_path),
                line=1,
                kernel=ptx_path.stem,
                message=f"Detected {narrow} narrow global loads (8/16-bit) with 0 128-bit vectorized/cp.async loads.",
                suggestion="Ensure inner stride is compile-time 1 and contiguous so Triton emits 128-bit vector loads.",
            )
        )

    ptxas = shutil.which("ptxas")
    if ptxas:
        proc = subprocess.run(
            [ptxas, f"--gpu-name={gpu_spec.arch}", "-v", str(ptx_path), "-o", "/dev/null"],
            capture_output=True,
            text=True,
            check=False,
        )
        log = proc.stdout + "\n" + proc.stderr
        m_reg = re.search(r"Used\s+(\d+)\s+registers", log)
        m_smem = re.search(r"(\d+)\s+bytes\s+smem", log)
        m_spill = re.search(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", log)
        if m_reg:
            result.ptxas_registers = int(m_reg.group(1))
        if m_smem:
            result.ptxas_smem_bytes = int(m_smem.group(1))
        if m_spill:
            result.ptxas_spill_bytes = int(m_spill.group(1))

    return result, findings


def _discover_kernel_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files: list[Path] = []
    for p in sorted(target.rglob("*.py")):
        if any(part in {"__pycache__", ".venv", ".git", "tests"} for part in p.parts):
            continue
        if p.name in {"verify.py", "bench.py", "reference.py"}:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if "triton.jit" in text or "@jit" in text:
            files.append(p)
    return files


def lint_source(source: str, file_path: str = "<string>", gpu: str = "l4") -> LintReport:
    """Lint a single Triton Python source string for a target GPU."""
    gpu_spec = get_gpu_spec(gpu)
    tree = ast.parse(source, filename=file_path)
    all_jit_fns = {
        n.name: n
        for n in _iter_module_functions(tree.body)
        if _is_triton_jit(n)
    }

    findings: list[LintFinding] = []
    estimates: list[ConfigEstimate] = []
    for fn in all_jit_fns.values():
        f_list, e_list = _lint_triton_kernel(fn, all_jit_fns, file_path, gpu_spec)
        findings.extend(f_list)
        estimates.extend(e_list)
    findings.extend(_lint_host_launchers(tree, file_path))

    high = sum(1 for f in findings if f.severity == "high")
    med = sum(1 for f in findings if f.severity == "medium")
    info = sum(1 for f in findings if f.severity == "info")
    return LintReport(
        gpu=gpu_spec.name,
        gpu_summary=gpu_spec.to_summary(),
        files_scanned=[file_path],
        kernels_analyzed=len(all_jit_fns),
        findings=findings,
        config_estimates=estimates,
        high_count=high,
        medium_count=med,
        info_count=info,
        passed=(high == 0),
    )


def lint_path(target: Path, gpu: str = "l4", ptx_file: Path | None = None) -> LintReport:
    """Lint a Triton kernel file or directory for a target GPU (plus optional PTX audit)."""
    gpu_spec = get_gpu_spec(gpu)
    files = _discover_kernel_files(target)
    all_findings: list[LintFinding] = []
    all_estimates: list[ConfigEstimate] = []
    total_kernels = 0

    for fpath in files:
        src = fpath.read_text(encoding="utf-8", errors="replace")
        sub = lint_source(src, file_path=str(fpath), gpu=gpu)
        all_findings.extend(sub.findings)
        all_estimates.extend(sub.config_estimates)
        total_kernels += sub.kernels_analyzed

    ptx_res = None
    if ptx_file is not None:
        ptx_res, ptx_findings = audit_ptx(ptx_file, gpu=gpu)
        all_findings.extend(ptx_findings)

    high = sum(1 for f in all_findings if f.severity == "high")
    med = sum(1 for f in all_findings if f.severity == "medium")
    info = sum(1 for f in all_findings if f.severity == "info")
    return LintReport(
        gpu=gpu_spec.name,
        gpu_summary=gpu_spec.to_summary(),
        files_scanned=[str(f) for f in files],
        kernels_analyzed=total_kernels,
        findings=all_findings,
        config_estimates=all_estimates,
        ptx_audit=ptx_res,
        high_count=high,
        medium_count=med,
        info_count=info,
        passed=(high == 0),
    )
