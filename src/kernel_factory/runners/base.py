"""Base runner protocol for kernel verification, benchmarking, and publishing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from kernel_factory.models import RunnerResult


class BaseRunner(ABC):
    """Abstract interface for running kernel tasks locally or remotely."""

    @abstractmethod
    def run_verify(self, kernel_dir: Path) -> RunnerResult:
        """Run verify.py in kernel_dir."""

    @abstractmethod
    def run_bench(self, kernel_dir: Path) -> RunnerResult:
        """Run bench.py in kernel_dir."""

    @abstractmethod
    def run_push(
        self,
        kernel_dir: Path,
        repo_id: str | None = None,
        dry_run: bool = False,
    ) -> RunnerResult:
        """Build with kernel-builder and push to the Hugging Face Hub."""
