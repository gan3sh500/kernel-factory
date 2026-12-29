"""Execution runners (local and hf-jobs)."""

from kernel_factory.runners.base import BaseRunner
from kernel_factory.runners.hf_jobs import HFJobsRunner
from kernel_factory.runners.local import LocalRunner

__all__ = ["BaseRunner", "LocalRunner", "HFJobsRunner", "get_runner"]


def get_runner(name: str, flavor: str = "l4x1", image: str | None = None) -> BaseRunner:
    """Instantiate a runner by name."""
    if name == "local":
        return LocalRunner()
    if name == "hf-jobs":
        return HFJobsRunner(flavor=flavor, image=image)
    raise ValueError(f"Unsupported runner: {name!r}. Choose 'local' or 'hf-jobs'.")
