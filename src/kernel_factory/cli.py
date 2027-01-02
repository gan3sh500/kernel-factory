"""Typer CLI entrypoint for kernel-factory (`kf`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from kernel_factory.analyzer import build_gap_report, scan_model
from kernel_factory.hub import (
    fetch_existing_kernels,
    fetch_model_metadata,
    fetch_trending_models,
)
from kernel_factory.linter import GPU_SPECS, lint_path
from kernel_factory.runners import get_runner
from kernel_factory.scaffold import scaffold_kernel

app = typer.Typer(
    name="kf",
    help="Discover missing Hugging Face kernels, scaffold, verify, benchmark, and push fast kernels.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def scan(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Specific HF model repo ID to scan."),
    trending: bool = typer.Option(False, "--trending", help="Scan trending models on HF Hub."),
    limit: int = typer.Option(5, "--limit", "-n", help="Number of trending models to scan."),
    json_output: bool = typer.Option(False, "--json", help="Output structured JSON."),
) -> None:
    """Scan one or more Hugging Face models for kernelizable PyTorch operations."""
    if not model and not trending:
        raise typer.BadParameter("Provide either --model <repo_id> or --trending.")

    targets = [fetch_model_metadata(model)] if model else fetch_trending_models(limit=limit)
    results = [scan_model(t) for t in targets]

    if json_output:
        typer.echo(json.dumps([r.model_dump() for r in results], indent=2))
        return

    for r in results:
        console.print(f"\n[bold cyan]{r.repo_id}[/bold cyan] (type={r.model_type}, downloads={r.downloads:,})")
        if r.error:
            console.print(f"  [yellow]Warning:[/yellow] {r.error}")
            continue
        table = Table(show_header=True, header_style="bold")
        table.add_column("Class")
        table.add_column("Op Family")
        table.add_column("Hub Decorated")
        table.add_column("Location")
        for op in r.ops:
            dec = f"yes ({op.hub_kernel_name})" if op.has_hub_kernel_decorator else "no"
            table.add_row(op.class_name, op.op_family, dec, f"{op.source_file}:{op.line_number}")
        console.print(table)


@app.command()
def gaps(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Specific HF model repo ID."),
    trending: bool = typer.Option(True, "--trending/--no-trending", help="Scan trending models on HF Hub."),
    limit: int = typer.Option(10, "--limit", "-n", help="Number of trending models to scan."),
    org: str = typer.Option("kernels-community", "--org", help="HF kernel org to check for existing kernels."),
    missing_only: bool = typer.Option(True, "--missing-only/--all", help="Show only ops with no existing Hub kernel."),
    min_downloads: int = typer.Option(10_000, "--min-downloads", help="Ignore models with fewer downloads than this."),
    json_output: bool = typer.Option(False, "--json", help="Output structured JSON."),
) -> None:
    """Identify and rank genuinely missing, high-bottleneck kernel ops in popular HF models."""
    targets = [fetch_model_metadata(model)] if model else fetch_trending_models(limit=limit)
    effective_min_dl = 0 if model else min_downloads
    scanned = [scan_model(t) for t in targets]
    known = fetch_existing_kernels(orgs=(org,))
    report = build_gap_report(scanned, known, missing_only=missing_only, min_downloads=effective_min_dl)

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        return

    table = Table(title="Kernel Gap Report (Missing × Bottleneck × Popularity)", show_header=True, header_style="bold")
    table.add_column("Score", justify="right")
    table.add_column("Op Family")
    table.add_column("Impact")
    table.add_column("Status")
    table.add_column("Models", justify="right")
    table.add_column("Downloads", justify="right")
    table.add_column("Existing Hub Repos")

    for g in report.gaps:
        style = "red" if g.status == "missing" else ("yellow" if g.status == "hub_exists_not_wired" else "green")
        tier_style = "bold red" if g.bottleneck_tier == "high" else ("yellow" if g.bottleneck_tier == "medium" else "dim")
        table.add_row(
            f"{g.priority_score:.2f}",
            g.op_family,
            f"[{tier_style}]{g.bottleneck_tier} ({g.est_time_pct})[/{tier_style}]",
            f"[{style}]{g.status}[/{style}]",
            str(g.model_count),
            f"{g.total_downloads:,}",
            ", ".join(g.existing_hub_repos) or "-",
        )
    console.print(table)


@app.command()
def init(
    op_name: str = typer.Argument(..., help="Operation name to scaffold (e.g. rms_norm, swiglu)."),
    directory: Optional[Path] = typer.Option(None, "--dir", "-d", help="Output directory (defaults to ./<op_name>)."),
    backend: str = typer.Option("triton", "--backend", "-b", help="Kernel backend: triton or cuda."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target HF model repo ID."),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", help="Target HF Hub repo ID for publishing."),
) -> None:
    """Scaffold a kernel-builder project with reference, verify, and bench harnesses."""
    out = directory or Path(op_name)
    created = scaffold_kernel(
        op_name=op_name,
        output_dir=out,
        backend=backend,
        model_id=model,
        repo_id=repo_id,
    )
    console.print(f"[green]Scaffolded kernel project at[/green] {created}")


@app.command()
def verify(
    kernel_dir: Path = typer.Argument(Path("."), help="Path to the kernel project directory."),
    runner: str = typer.Option("local", "--runner", "-r", help="Execution runner: local or hf-jobs."),
    flavor: str = typer.Option("l4x1", "--flavor", help="HF Jobs GPU flavor (when --runner hf-jobs)."),
    json_output: bool = typer.Option(False, "--json", help="Output structured JSON."),
) -> None:
    """Verify numerical accuracy of a kernel against its PyTorch reference."""
    r = get_runner(runner, flavor=flavor)
    res = r.run_verify(kernel_dir.resolve())
    if json_output:
        typer.echo(res.model_dump_json(indent=2))
    else:
        if res.stdout:
            console.print(res.stdout)
        if res.stderr:
            console.print(f"[red]{res.stderr}[/red]")
    if not res.success:
        raise typer.Exit(code=res.exit_code or 1)


@app.command()
def bench(
    kernel_dir: Path = typer.Argument(Path("."), help="Path to the kernel project directory."),
    runner: str = typer.Option("local", "--runner", "-r", help="Execution runner: local or hf-jobs."),
    flavor: str = typer.Option("l4x1", "--flavor", help="HF Jobs GPU flavor (when --runner hf-jobs)."),
    json_output: bool = typer.Option(False, "--json", help="Output structured JSON."),
) -> None:
    """Benchmark kernel latency against the PyTorch reference."""
    r = get_runner(runner, flavor=flavor)
    res = r.run_bench(kernel_dir.resolve())
    if json_output:
        typer.echo(res.model_dump_json(indent=2))
    else:
        if res.stdout:
            console.print(res.stdout)
        if res.stderr:
            console.print(f"[red]{res.stderr}[/red]")
    if not res.success:
        raise typer.Exit(code=res.exit_code or 1)


@app.command()
def lint(
    target: Path = typer.Argument(Path("."), help="Triton kernel file or directory to audit."),
    gpu: str = typer.Option("l4", "--gpu", "-g", help=f"Target GPU ({', '.join(sorted(GPU_SPECS))})."),
    ptx: Optional[Path] = typer.Option(None, "--ptx", help="Optional .ptx file to audit for vector loads/SFU/spills."),
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero if any HIGH findings are detected."),
    json_output: bool = typer.Option(False, "--json", help="Output structured JSON."),
) -> None:
    """Static CPU-side GPU performance linter, SMEM/occupancy estimator, and PTX auditor."""
    try:
        report = lint_path(target, gpu=gpu, ptx_file=ptx)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        if strict and not report.passed:
            raise typer.Exit(code=1)
        return

    g = report.gpu_summary
    console.print(
        f"\n[bold cyan]{report.gpu}[/bold cyan] ({g['arch']}) · "
        f"{g['sm_count']} SMs · {g['smem_per_sm_kb']} KB SMEM · "
        f"{g['hbm_bw_gbs']:.0f} GB/s HBM · {g['bf16_tflops']:.0f} TFLOP/s BF16 "
        f"(ridge {g['bf16_ridge_flop_per_byte']} FLOP/B) · {g['l2_cache_mb']:.0f} MB L2 · {g['tdp_watts']}W TDP"
    )
    console.print(
        f"Scanned [bold]{len(report.files_scanned)}[/bold] file(s), "
        f"[bold]{report.kernels_analyzed}[/bold] @triton.jit kernel(s) — "
        f"[red]{report.high_count} high[/red], [yellow]{report.medium_count} medium[/yellow], "
        f"[dim]{report.info_count} info[/dim]"
    )

    if report.findings:
        table = Table(title="GPU Perf Lint Findings", show_header=True, header_style="bold")
        table.add_column("Rule")
        table.add_column("Sev")
        table.add_column("Location")
        table.add_column("Issue & Fix")
        for f in report.findings:
            sev_style = "bold red" if f.severity == "high" else ("yellow" if f.severity == "medium" else "dim")
            loc = f"{Path(f.file).name}:{f.line} ({f.kernel})"
            table.add_row(
                f.rule_id,
                f"[{sev_style}]{f.severity.upper()}[/{sev_style}]",
                loc,
                f"{f.message}\n[dim]Fix: {f.suggestion}[/dim]",
            )
        console.print(table)
    else:
        console.print("[bold green]No performance issues found![/bold green]")

    if report.config_estimates:
        ctable = Table(title=f"Autotune Tile Estimates ({report.gpu})", show_header=True, header_style="bold")
        ctable.add_column("Kernel")
        ctable.add_column("Tile (M×N×K)")
        ctable.add_column("W/S", justify="right")
        ctable.add_column("Est SMEM", justify="right")
        ctable.add_column("CTAs/SM", justify="right")
        ctable.add_column("Occ %", justify="right")
        for c in report.config_estimates:
            tile = f"{c.config['BLOCK_M']}×{c.config['BLOCK_N']}×{c.config['BLOCK_K']}"
            smem_s = f"{c.est_smem_kb:.1f} KB" if c.fits_smem else f"[bold red]{c.est_smem_kb:.1f} KB (OOM)[/bold red]"
            ctable.add_row(
                c.kernel,
                tile,
                f"{c.num_warps}w/{c.num_stages}s",
                smem_s,
                str(c.est_ctas_per_sm),
                f"{c.est_occupancy_pct:.0f}%",
            )
        console.print(ctable)

    if report.ptx_audit:
        p = report.ptx_audit
        console.print(
            f"\n[bold]PTX Audit[/bold] ({p.ptx_file}): "
            f"128b_loads={p.vec128_loads}, cp.async={p.cp_async_ops}, narrow_loads={p.narrow_loads}, "
            f"mma={p.mma_ops}, sfu={p.sfu_ops}, local_spills={p.local_mem_ops}"
        )
        if p.ptxas_registers is not None:
            console.print(
                f"  ptxas ({g['arch']}): regs={p.ptxas_registers}, "
                f"smem={p.ptxas_smem_bytes}B, spills={p.ptxas_spill_bytes}B"
            )

    if strict and not report.passed:
        raise typer.Exit(code=1)


@app.command()
def push(
    kernel_dir: Path = typer.Argument(Path("."), help="Path to the kernel project directory."),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", help="Override HF Hub repo ID."),
    runner: str = typer.Option("local", "--runner", "-r", help="Execution runner: local or hf-jobs."),
    flavor: str = typer.Option("l4x1", "--flavor", help="HF Jobs GPU flavor (when --runner hf-jobs)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the push command without executing."),
    json_output: bool = typer.Option(False, "--json", help="Output structured JSON."),
) -> None:
    """Build with kernel-builder and push the kernel to the Hugging Face Hub."""
    r = get_runner(runner, flavor=flavor)
    res = r.run_push(kernel_dir.resolve(), repo_id=repo_id, dry_run=dry_run)
    if json_output:
        typer.echo(res.model_dump_json(indent=2))
    else:
        if res.stdout:
            console.print(res.stdout)
        if res.stderr:
            console.print(f"[red]{res.stderr}[/red]")
    if not res.success:
        raise typer.Exit(code=res.exit_code or 1)


if __name__ == "__main__":
    app()
