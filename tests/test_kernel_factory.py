"""Unit tests for kernel-factory analyzer, scaffolder, runners, and CLI."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from kernel_factory.analyzer import build_gap_report, extract_ops_from_source
from kernel_factory.cli import app
from kernel_factory.models import ModelScanResult
from kernel_factory.runners import get_runner
from kernel_factory.scaffold import scaffold_kernel

SAMPLE_MODELING_SOURCE = '''
import torch.nn as nn

@use_kernel_forward_from_hub("RMSNorm")
class DemoRMSNorm(nn.Module):
    def forward(self, x):
        return x

class DemoRotaryEmbedding(nn.Module):
    def forward(self, x):
        return x

class DemoSwiGLUMLP(nn.Module):
    def forward(self, x):
        return x
'''


def test_extract_ops_from_source() -> None:
    ops = extract_ops_from_source(SAMPLE_MODELING_SOURCE, "modeling_demo.py")
    names = {op.class_name: op for op in ops}
    assert "DemoRMSNorm" in names
    assert names["DemoRMSNorm"].has_hub_kernel_decorator is True
    assert names["DemoRMSNorm"].hub_kernel_name == "RMSNorm"
    assert names["DemoRMSNorm"].op_family == "rms_norm"

    assert "DemoRotaryEmbedding" in names
    assert names["DemoRotaryEmbedding"].has_hub_kernel_decorator is False
    assert names["DemoRotaryEmbedding"].op_family == "rotary_embedding"

    assert "DemoSwiGLUMLP" in names
    assert names["DemoSwiGLUMLP"].op_family == "fused_mlp"


def test_build_gap_report_ranking() -> None:
    ops = extract_ops_from_source(SAMPLE_MODELING_SOURCE, "modeling_demo.py")
    scanned = [
        ModelScanResult(
            repo_id="org/demo-7b",
            downloads=100_000,
            likes=500,
            model_type="demo",
            ops=ops,
        )
    ]
    report = build_gap_report(
        scanned,
        known_kernel_repos=["kernels-community/rotary-embedding"],
        missing_only=False,
    )
    by_family = {g.op_family: g for g in report.gaps}

    assert by_family["rms_norm"].status == "wired"
    assert by_family["rotary_embedding"].status == "hub_exists_not_wired"
    assert by_family["fused_mlp"].status == "missing"
    # Missing high-bottleneck op should outrank wired op
    assert by_family["fused_mlp"].priority_score > by_family["rms_norm"].priority_score

    # missing_only=True should filter out wired and hub_exists_not_wired
    missing_report = build_gap_report(
        scanned,
        known_kernel_repos=["kernels-community/rotary-embedding", "kernels-community/liger-kernels"],
        missing_only=True,
    )
    # liger-kernels covers fused_mlp, so nothing should remain missing
    assert missing_report.gaps == []


def test_scaffold_kernel_triton(tmp_path: Path) -> None:
    out = scaffold_kernel(
        op_name="swiglu_mlp",
        output_dir=tmp_path / "swiglu_mlp",
        backend="triton",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        repo_id="my-org/swiglu-mlp",
    )
    assert (out / "build.toml").is_file()
    assert (out / "torch-ext" / "swiglu_mlp" / "__init__.py").is_file()
    assert (out / "reference.py").is_file()
    assert (out / "verify.py").is_file()
    assert (out / "bench.py").is_file()
    assert 'repo-id = "my-org/swiglu-mlp"' in (out / "build.toml").read_text(encoding="utf-8")


def test_hf_jobs_runner_dry_run(tmp_path: Path) -> None:
    out = scaffold_kernel("rms_norm", tmp_path / "rms_norm")
    runner = get_runner("hf-jobs", flavor="l4x1")
    res = runner.run_push(out, repo_id="my-org/rms-norm", dry_run=True)
    assert res.success is True
    assert "dry-run" in res.stdout


def test_cli_init_and_push_dry_run(tmp_path: Path) -> None:
    cli_runner = CliRunner()
    target = tmp_path / "my_norm"
    res = cli_runner.invoke(app, ["init", "my_norm", "--dir", str(target), "--backend", "cuda"])
    assert res.exit_code == 0
    assert (target / "csrc" / "my_norm.cu").is_file()

    push_res = cli_runner.invoke(
        app,
        ["push", str(target), "--runner", "hf-jobs", "--dry-run", "--json"],
    )
    assert push_res.exit_code == 0
    assert '"success": true' in push_res.stdout
