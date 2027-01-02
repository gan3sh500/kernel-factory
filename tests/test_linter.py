"""Unit tests for the CPU-side GPU performance linter (`kf lint`)."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from kernel_factory.cli import app
from kernel_factory.linter import audit_ptx, lint_path, lint_source
from kernel_factory.stress import make_skewed_moe_counts

BAD_ROUND0_KERNEL = '''
import torch
import triton
import triton.language as tl

@triton.jit
def _decode_e2m1(nibble):
    exp_bits = (nibble & 7) >> 1
    return tl.exp2((exp_bits - 1).to(tl.float32))

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=4, num_stages=3),
    ],
    key=["N", "K"],
)
@triton.jit
def _bad_moe_kernel(
    x_ptr, w_blocks_ptr, w_scales_ptr, out_ptr,
    S, N, K, E,
    stride_xm, stride_xk, stride_we, stride_wn, stride_wk,
    stride_se, stride_sn, stride_sk, stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    e = tl.program_id(2)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_kb = tl.arange(0, BLOCK_K // 2)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k_even = k0 + offs_kb * 2
        offs_k_odd = offs_k_even + 1
        x_e = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k_even[None, :] * stride_xk)
        x_o = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k_odd[None, :] * stride_xk)
        kb_idx = (k0 // 2) + offs_kb
        packed = tl.load(w_blocks_ptr + e * stride_we + offs_n[:, None] * stride_wn + kb_idx[None, :] * stride_wk)
        sg_idx = (k0 // 32) + (offs_kb // 16)
        s = tl.load(w_scales_ptr + e * stride_se + offs_n[:, None] * stride_sn + sg_idx[None, :] * stride_sk)
        w_e = _decode_e2m1(packed & 0x0F) * s
        w_o = _decode_e2m1(packed >> 4) * s
        acc = tl.dot(x_e, tl.trans(w_e), acc)
        acc = tl.dot(x_o, tl.trans(w_o), acc)
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc)

def launch(x, wb, ws, offs, S, N, E):
    _ = offs.max().item()
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(S, meta["BLOCK_M"]), E)
    _bad_moe_kernel[grid](x, wb, ws, x, S, N, 64, E, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
'''


def test_linter_catches_all_round0_bugs_on_l4() -> None:
    report = lint_source(BAD_ROUND0_KERNEL, file_path="bad_moe.py", gpu="l4")
    rule_ids = {f.rule_id for f in report.findings}
    assert "KF001" in rule_ids  # stride-2 load_x
    assert "KF002" in rule_ids  # SFU tl.exp2 inside helper called from tl.dot loop
    assert "KF003" in rule_ids  # runtime inner stride multiplier
    assert "KF004" in rule_ids  # missing num_stages=1 fallback
    assert "KF006" in rule_ids  # missing eviction_policy
    assert "KF007" in rule_ids  # offs_kb // 16 redundant scale loads
    assert "KF008" in rule_ids  # int32 e * stride_we
    assert "KF009" in rule_ids  # sparse 3D MoE grid
    assert "KF010" in rule_ids  # .item() host-device sync
    assert "KF012" in rule_ids  # split even/odd tl.dot
    assert report.passed is False


def test_linter_passes_optimized_fused_mxfp4_moe_on_l4() -> None:
    kernel_file = Path("kernels/fused_mxfp4_moe/torch-ext/fused_mxfp4_moe/__init__.py")
    if not kernel_file.is_file():
        return
    report = lint_path(kernel_file, gpu="l4")
    assert report.kernels_analyzed >= 2
    assert report.high_count == 0
    assert report.passed is True
    assert len(report.config_estimates) > 0


def test_linter_catches_t4_smem_overflow_and_atomic_reset() -> None:
    src = '''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
    ],
    key=["N"],
)
@triton.jit
def _heavy_atomic(x_ptr, y_ptr, out_ptr, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    acc = tl.dot(x_ptr, y_ptr)
    tl.atomic_add(out_ptr, acc)
'''
    report = lint_source(src, "heavy.py", gpu="t4")
    rule_ids = {f.rule_id for f in report.findings}
    assert "KF005" in rule_ids  # 96 KB > 64 KB T4 SMEM
    assert "KF011" in rule_ids  # atomic_add without reset_to_zero


def test_ptx_audit_detects_spills_and_narrow_loads(tmp_path: Path) -> None:
    ptx = tmp_path / "sample.ptx"
    ptx.write_text(
        """
        ld.global.b16 %r1, [%rd1];
        ld.global.b16 %r2, [%rd2];
        ex2.approx.f32 %f1, %f2;
        st.local.f32 [%rd3], %f1;
        ld.local.f32 %f3, [%rd3];
        """,
        encoding="utf-8",
    )
    res, findings = audit_ptx(ptx, gpu="l4")
    assert res.narrow_loads == 2
    assert res.vec128_loads == 0
    assert res.sfu_ops == 1
    assert res.local_mem_ops == 2
    assert {f.rule_id for f in findings} == {"PTX001", "PTX002"}


def test_cli_lint_json_and_strict(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.py"
    bad_file.write_text(BAD_ROUND0_KERNEL, encoding="utf-8")
    runner = CliRunner()
    res = runner.invoke(app, ["lint", str(bad_file), "--gpu", "l4", "--strict", "--json"])
    assert res.exit_code == 1
    assert '"rule_id": "KF001"' in res.stdout


def test_all_repo_kernels_pass_strict_lint_on_l4() -> None:
    kernels_dir = Path("kernels")
    if not kernels_dir.is_dir():
        return
    report = lint_path(kernels_dir, gpu="l4")
    assert report.kernels_analyzed >= 50
    assert report.high_count == 0
    assert report.passed is True


def test_skewed_moe_count_patterns() -> None:
    for pattern in ("uniform", "single_hot", "last_expert_only", "sparse_interleaved", "zipf"):
        counts = make_skewed_moe_counts(16, 257, pattern)
        assert len(counts) == 16
        assert sum(counts) == 257
        assert all(c >= 0 for c in counts)
    assert make_skewed_moe_counts(8, 100, "all_empty") == [0] * 8
