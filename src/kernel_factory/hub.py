"""Hugging Face Hub client helpers for models, configs, and existing kernels."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


@dataclass
class HubModelSummary:
    repo_id: str
    downloads: int
    likes: int


def fetch_trending_models(
    limit: int = 10,
    pipeline_tag: str | None = "text-generation",
    token: str | None = None,
) -> list[HubModelSummary]:
    """Fetch trending models from the Hugging Face Hub."""
    api = HfApi(token=token)
    models = api.list_models(
        sort="trendingScore",
        limit=limit,
        filter=pipeline_tag,
    )
    results: list[HubModelSummary] = []
    for m in models:
        results.append(
            HubModelSummary(
                repo_id=m.id,
                downloads=getattr(m, "downloads", 0) or 0,
                likes=getattr(m, "likes", 0) or 0,
            )
        )
    return results


def fetch_model_metadata(repo_id: str, token: str | None = None) -> HubModelSummary:
    """Fetch basic popularity metadata for a single model repo."""
    api = HfApi(token=token)
    info = api.model_info(repo_id)
    return HubModelSummary(
        repo_id=info.id,
        downloads=getattr(info, "downloads", 0) or 0,
        likes=getattr(info, "likes", 0) or 0,
    )


def fetch_model_config(repo_id: str, token: str | None = None) -> dict[str, Any]:
    """Download and parse config.json from a Hub model repo."""
    path = hf_hub_download(repo_id=repo_id, filename="config.json", token=token)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fetch_remote_modeling_files(
    repo_id: str, token: str | None = None
) -> list[tuple[str, str]]:
    """Fetch custom modeling_*.py files hosted directly in a Hub model repo."""
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id)
    modeling_files = [f for f in files if f.endswith(".py") and "modeling" in f]
    results: list[tuple[str, str]] = []
    for filename in modeling_files:
        local_path = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
        with open(local_path, "r", encoding="utf-8") as f:
            results.append((f"hf://{repo_id}/{filename}", f.read()))
    return results


def fetch_existing_kernels(
    orgs: tuple[str, ...] = ("kernels-community",),
    include_hub_wide: bool = True,
    token: str | None = None,
) -> list[str]:
    """List existing kernel repos Hub-wide (tag='kernels') and from kernel orgs."""
    api = HfApi(token=token)
    repos: list[str] = []
    if include_hub_wide:
        try:
            for model in api.list_models(filter="kernels", sort="downloads", limit=500):
                repos.append(model.id)
        except Exception:
            pass
    for org in orgs:
        try:
            for model in api.list_models(author=org, limit=200):
                repos.append(model.id)
        except Exception:
            continue
    return sorted(set(repos))
