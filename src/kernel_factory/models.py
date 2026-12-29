"""Pydantic data models for kernel-factory."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class OpCandidate(BaseModel):
    """A candidate nn.Module operation discovered in a model definition."""

    class_name: str
    op_family: str
    normalized_name: str
    source_file: str
    line_number: int
    has_hub_kernel_decorator: bool = False
    hub_kernel_name: str | None = None


class ModelScanResult(BaseModel):
    """Result of scanning a single Hugging Face model."""

    repo_id: str
    downloads: int = 0
    likes: int = 0
    model_type: str | None = None
    architectures: list[str] = Field(default_factory=list)
    source_files: list[str] = Field(default_factory=list)
    ops: list[OpCandidate] = Field(default_factory=list)
    error: str | None = None


class GapItem(BaseModel):
    """A missing or partially-covered kernel operation ranked by impact."""

    op_family: str
    normalized_name: str
    models: list[str] = Field(default_factory=list)
    model_count: int = 0
    total_downloads: int = 0
    total_likes: int = 0
    existing_hub_repos: list[str] = Field(default_factory=list)
    status: Literal["missing", "hub_exists_not_wired", "wired"] = "missing"
    bottleneck_tier: Literal["high", "medium", "low"] = "medium"
    est_time_pct: str = "5-15%"
    priority_score: float = 0.0


class GapReport(BaseModel):
    """Aggregated gap analysis across scanned models."""

    scanned_models: list[ModelScanResult] = Field(default_factory=list)
    known_kernel_repos: list[str] = Field(default_factory=list)
    gaps: list[GapItem] = Field(default_factory=list)


class RunnerResult(BaseModel):
    """Structured result from a local or remote (HF Jobs) execution."""

    runner: Literal["local", "hf-jobs"]
    command: str
    success: bool
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    payload: dict[str, Any] | None = None
    job_id: str | None = None
    job_url: str | None = None
