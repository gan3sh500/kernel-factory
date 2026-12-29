"""Local execution runner (works on local GPUs, CPU smoke tests, and Colab)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from kernel_factory.models import RunnerResult
from kernel_factory.runners.base import BaseRunner


def _parse_json_stdout(stdout: str) -> dict | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try last JSON object if there were leading logs
        start = text.rfind("{")
        if start != -1:
            try:
                return json.loads(text[start:])
            except json.JSONDecodeError:
                return None
        return None


class LocalRunner(BaseRunner):
    """Run kernel scripts directly in the local Python environment."""

    def _run_script(self, kernel_dir: Path, script_name: str) -> RunnerResult:
        script_path = kernel_dir / script_name
        if not script_path.is_file():
            return RunnerResult(
                runner="local",
                command=f"{sys.executable} {script_path}",
                success=False,
                exit_code=1,
                stderr=f"Script not found: {script_path}",
            )

        cmd = [sys.executable, str(script_path)]
        proc = subprocess.run(
            cmd,
            cwd=str(kernel_dir),
            capture_output=True,
            text=True,
        )
        return RunnerResult(
            runner="local",
            command=" ".join(cmd),
            success=proc.returncode == 0,
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            payload=_parse_json_stdout(proc.stdout),
        )

    def run_verify(self, kernel_dir: Path) -> RunnerResult:
        return self._run_script(kernel_dir, "verify.py")

    def run_bench(self, kernel_dir: Path) -> RunnerResult:
        return self._run_script(kernel_dir, "bench.py")

    def run_push(
        self,
        kernel_dir: Path,
        repo_id: str | None = None,
        dry_run: bool = False,
    ) -> RunnerResult:
        cmd = ["kernel-builder", "build-and-upload"]
        if repo_id:
            cmd.extend(["--repo-id", repo_id])
        if dry_run:
            return RunnerResult(
                runner="local",
                command=" ".join(cmd),
                success=True,
                exit_code=0,
                stdout=f"[dry-run] Would run: {' '.join(cmd)} in {kernel_dir}",
            )
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(kernel_dir),
                capture_output=True,
                text=True,
            )
            return RunnerResult(
                runner="local",
                command=" ".join(cmd),
                success=proc.returncode == 0,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except FileNotFoundError:
            return RunnerResult(
                runner="local",
                command=" ".join(cmd),
                success=False,
                exit_code=127,
                stderr="kernel-builder not found in PATH. Install kernel-builder or use --runner hf-jobs.",
            )
