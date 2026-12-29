"""Hugging Face Jobs GPU execution runner."""

from __future__ import annotations

import base64
import io
import os
import tarfile
from pathlib import Path

from huggingface_hub import HfApi

from kernel_factory.models import RunnerResult
from kernel_factory.runners.base import BaseRunner

DEFAULT_GPU_IMAGE = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"


def _archive_kernel_dir_b64(kernel_dir: Path) -> str:
    """Create a base64-encoded tar.gz archive of kernel_dir for single-shot job upload."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for item in sorted(kernel_dir.rglob("*")):
            if "__pycache__" in item.parts or item.name.endswith(".pyc"):
                continue
            tar.add(item, arcname=item.relative_to(kernel_dir))
    return base64.b64encode(buf.getvalue()).decode("ascii")


class HFJobsRunner(BaseRunner):
    """Submit verify, bench, and push workloads to Hugging Face Jobs GPUs."""

    def __init__(
        self,
        flavor: str = "l4x1",
        image: str | None = None,
        token: str | None = None,
    ) -> None:
        self.flavor = flavor
        self.image = image or DEFAULT_GPU_IMAGE
        self.token = token or os.environ.get("HF_TOKEN")

    def _submit_job(
        self,
        kernel_dir: Path,
        shell_cmd: str,
        dry_run: bool = False,
    ) -> RunnerResult:
        archive_b64 = _archive_kernel_dir_b64(kernel_dir)
        wrapped_cmd = (
            "mkdir -p /tmp/kf_work && "
            f"echo '{archive_b64}' | base64 -d | tar -xz -C /tmp/kf_work && "
            f"cd /tmp/kf_work && {shell_cmd}"
        )

        if dry_run:
            return RunnerResult(
                runner="hf-jobs",
                command=f"hf-jobs ({self.flavor}, {self.image}): {shell_cmd}",
                success=True,
                exit_code=0,
                stdout=f"[dry-run] Would submit HF Job on flavor={self.flavor} image={self.image}: {shell_cmd}",
            )

        api = HfApi(token=self.token)
        if not hasattr(api, "run_job"):
            return RunnerResult(
                runner="hf-jobs",
                command=shell_cmd,
                success=False,
                exit_code=1,
                stderr=(
                    "Installed huggingface_hub does not expose HfApi.run_job(). "
                    "Upgrade huggingface_hub (>=0.34) to submit HF Jobs."
                ),
            )

        env = {}
        if self.token:
            env["HF_TOKEN"] = self.token

        try:
            job = api.run_job(
                image=self.image,
                command=["bash", "-lc", wrapped_cmd],
                flavor=self.flavor,
                env=env,
            )
            job_id = getattr(job, "id", None)
            job_url = getattr(job, "url", None)
            return RunnerResult(
                runner="hf-jobs",
                command=shell_cmd,
                success=True,
                exit_code=0,
                stdout=f"Submitted HF Job {job_id or ''} ({job_url or ''})".strip(),
                job_id=job_id,
                job_url=job_url,
            )
        except Exception as exc:
            return RunnerResult(
                runner="hf-jobs",
                command=shell_cmd,
                success=False,
                exit_code=1,
                stderr=f"Failed to submit HF Job: {exc}",
            )

    def run_verify(self, kernel_dir: Path) -> RunnerResult:
        return self._submit_job(kernel_dir, "python3 verify.py")

    def run_bench(self, kernel_dir: Path) -> RunnerResult:
        return self._submit_job(kernel_dir, "python3 bench.py")

    def run_push(
        self,
        kernel_dir: Path,
        repo_id: str | None = None,
        dry_run: bool = False,
    ) -> RunnerResult:
        repo_flag = f" --repo-id {repo_id}" if repo_id else ""
        cmd = f"pip install -q kernel-builder && kernel-builder build-and-upload{repo_flag}"
        return self._submit_job(kernel_dir, cmd, dry_run=dry_run)
