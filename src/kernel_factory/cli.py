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
