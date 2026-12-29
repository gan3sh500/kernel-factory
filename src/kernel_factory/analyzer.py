"""AST-based PyTorch module extractor and kernel gap ranker."""

from __future__ import annotations

import ast
import importlib.util
import math
import re
import urllib.error
import urllib.request
from pathlib import Path

from kernel_factory.hub import (
    HubModelSummary,
    fetch_model_config,
    fetch_remote_modeling_files,
)
from kernel_factory.models import GapItem, GapReport, ModelScanResult, OpCandidate

# Ordered pattern table mapping class names to canonical kernelizable op families.
OP_FAMILY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("gated_delta_net", re.compile(r"gateddeltanet|deltanet|linearattention|gla", re.IGNORECASE)),
    ("sparse_attention", re.compile(r"sparse.*attention|qsa|nsa|dsa", re.IGNORECASE)),
    ("grouped_topk_router", re.compile(r"topkrouter|moegate|router", re.IGNORECASE)),
    ("qk_norm_rope", re.compile(r"qknorm", re.IGNORECASE)),
    ("gated_attn_norm", re.compile(r"gatedattention|gated.*norm", re.IGNORECASE)),
    ("rms_norm", re.compile(r"rmsnorm|rms_norm", re.IGNORECASE)),
    ("layer_norm", re.compile(r"layernorm|layer_norm|groupnorm", re.IGNORECASE)),
    ("rotary_embedding", re.compile(r"rotary|rope", re.IGNORECASE)),
    ("moe", re.compile(r"moe|sparse.*block|expert", re.IGNORECASE)),
    ("ssm_mamba", re.compile(r"mamba|ssm", re.IGNORECASE)),
    ("flash_attention", re.compile(r"attention|mla|sdpa", re.IGNORECASE)),
    ("fused_mlp", re.compile(r"mlp|swiglu|geglu|ffn|feedforward", re.IGNORECASE)),
    ("activation", re.compile(r"silu|gelu|act|activation", re.IGNORECASE)),
]

# Estimated fraction of end-to-end model time & bottleneck weight (tier, est_time_pct, weight).
OP_FAMILY_BOTTLENECK: dict[str, tuple[str, str, float]] = {
    "gated_delta_net": ("high", "35-55%", 3.0),
    "sparse_attention": ("high", "30-50%", 3.0),
    "flash_attention": ("high", "30-50%", 3.0),
    "moe": ("high", "40-60%", 3.0),
    "ssm_mamba": ("high", "35-55%", 3.0),
    "fused_mlp": ("high", "25-35%", 2.5),
    "grouped_topk_router": ("medium", "5-12%", 1.5),
    "qk_norm_rope": ("medium", "5-10%", 1.5),
    "gated_attn_norm": ("medium", "4-8%", 1.2),
    "rms_norm": ("low", "2-5%", 0.8),
    "layer_norm": ("low", "2-5%", 0.8),
    "rotary_embedding": ("low", "2-5%", 0.8),
    "activation": ("low", "1-3%", 0.5),
}

# Known multi-op Hub kernel bundles so we don't report already-bundled ops as missing.
BUNDLE_COVERAGE: dict[str, set[str]] = {
    "liger_kernels": {"rms_norm", "layer_norm", "rotary_embedding", "fused_mlp"},
    "mamba_ssm": {"ssm_mamba"},
    "flash_attn2": {"flash_attention"},
    "flash_attn3": {"flash_attention"},
    "flash_attn4": {"flash_attention"},
    "megablocks": {"moe"},
    "scattermoe": {"moe"},
    "sonic_moe": {"moe"},
    "triton_moe": {"moe"},
    "moe_new_models": {"moe"},
    "rotary": {"rotary_embedding"},
    "rmsnorm": {"rms_norm"},
    "layer_norm": {"layer_norm"},
    "triton_layer_norm": {"layer_norm"},
    "activation": {"activation"},
}


def normalize_op_name(name: str) -> str:
    """Normalize a class or repo name into snake_case for matching."""
    s = name.split("/")[-1]
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s)
    return s.strip("_").lower()


def classify_op_family(class_name: str) -> str | None:
    """Return the canonical op family if the class looks like a kernelizable op."""
    for family, pattern in OP_FAMILY_PATTERNS:
        if pattern.search(class_name):
            return family
    return None


def _is_nn_module_base(base: ast.expr) -> bool:
    if isinstance(base, ast.Name):
        return base.id in {"Module", "GradientCheckpointingLayer"}
    if isinstance(base, ast.Attribute):
        return base.attr in {"Module", "GradientCheckpointingLayer"}
    return False


def _extract_hub_kernel_decorator(node: ast.ClassDef) -> tuple[bool, str | None]:
    for dec in node.decorator_list:
        func = dec.func if isinstance(dec, ast.Call) else dec
        name = ""
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        if name == "use_kernel_forward_from_hub":
            kernel_name = None
            if isinstance(dec, ast.Call) and dec.args:
                arg0 = dec.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    kernel_name = arg0.value
            return True, kernel_name
    return False, None


def extract_ops_from_source(source: str, source_file: str) -> list[OpCandidate]:
    """Parse Python source with AST and extract kernelizable nn.Module subclasses."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    ops: list[OpCandidate] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        if not any(_is_nn_module_base(b) for b in node.bases):
            continue

        family = classify_op_family(node.name)
        has_dec, hub_name = _extract_hub_kernel_decorator(node)
        if family is None and not has_dec:
            continue

        ops.append(
            OpCandidate(
                class_name=node.name,
                op_family=family or normalize_op_name(hub_name or node.name),
                normalized_name=normalize_op_name(node.name),
                source_file=source_file,
                line_number=node.lineno,
                has_hub_kernel_decorator=has_dec,
                hub_kernel_name=hub_name,
            )
        )
    return ops


def _find_local_transformers_modeling_file(model_type: str | None) -> tuple[str, str] | None:
    """Locate modeling_<model_type>.py in an installed transformers package if available."""
    if not model_type:
        return None
    spec = importlib.util.find_spec("transformers")
    if spec is None or not spec.submodule_search_locations:
        return None

    tf_root = Path(spec.submodule_search_locations[0])
    normalized = model_type.replace("-", "_")
    candidate = tf_root / "models" / normalized / f"modeling_{normalized}.py"
    if candidate.is_file():
        return str(candidate), candidate.read_text(encoding="utf-8")
    return None


def _fetch_github_transformers_modeling_file(model_type: str | None) -> tuple[str, str] | None:
    """Fallback: fetch modeling_<model_type>.py from huggingface/transformers on GitHub."""
    if not model_type:
        return None
    normalized = model_type.replace("-", "_")
    url = (
        f"https://raw.githubusercontent.com/huggingface/transformers/main/"
        f"src/transformers/models/{normalized}/modeling_{normalized}.py"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "kernel-factory"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                return f"github://huggingface/transformers/{normalized}/modeling_{normalized}.py", resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    return None


def scan_model(model: HubModelSummary, token: str | None = None) -> ModelScanResult:
    """Scan a single Hugging Face model for candidate kernelizable ops."""
    result = ModelScanResult(
        repo_id=model.repo_id,
        downloads=model.downloads,
        likes=model.likes,
    )
    try:
        config = fetch_model_config(model.repo_id, token=token)
        result.model_type = config.get("model_type")
        result.architectures = config.get("architectures") or []
    except Exception as exc:
        result.error = f"Failed to fetch config.json: {exc}"
        return result

    sources: list[tuple[str, str]] = []
    try:
        sources.extend(fetch_remote_modeling_files(model.repo_id, token=token))
    except Exception:
        pass

    if not sources:
        local_src = _find_local_transformers_modeling_file(result.model_type)
        if local_src is not None:
            sources.append(local_src)

    if not sources:
        gh_src = _fetch_github_transformers_modeling_file(result.model_type)
        if gh_src is not None:
            sources.append(gh_src)

    if not sources:
        result.error = (
            f"No remote modeling_*.py found and local transformers modeling file for "
            f"model_type={result.model_type!r} was not found."
        )
        return result

    for src_name, content in sources:
        result.source_files.append(src_name)
        result.ops.extend(extract_ops_from_source(content, src_name))

    return result


def _match_existing_hub_repos(op_family: str, known_repos: list[str]) -> list[str]:
    """Find existing Hub kernel repos (including multi-op bundles) that cover an op family."""
    tokens = set(op_family.split("_"))
    matches: list[str] = []
    for repo in known_repos:
        repo_norm = normalize_op_name(repo)
        repo_tokens = set(repo_norm.split("_"))
        if op_family in repo_norm or (tokens and tokens.issubset(repo_tokens)):
            matches.append(repo)
            continue
        for bundle_key, covered_ops in BUNDLE_COVERAGE.items():
            if bundle_key in repo_norm and op_family in covered_ops:
                matches.append(repo)
                break
    return matches


def build_gap_report(
    scanned_models: list[ModelScanResult],
    known_kernel_repos: list[str],
    missing_only: bool = True,
    min_downloads: int = 0,
) -> GapReport:
    """Aggregate scanned models into a prioritized kernel gap report.

    Prioritizes:
    1. Genuinely missing kernels (no existing Hub repo or bundle)
    2. High-bottleneck ops (large % of model training/inference time)
    3. Popular models (high downloads/likes)
    """
    filtered_models = [m for m in scanned_models if m.downloads >= min_downloads]
    grouped: dict[str, dict] = {}
    for m in filtered_models:
        seen_in_model: set[str] = set()
        for op in m.ops:
            key = op.op_family
            entry = grouped.setdefault(
                key,
                {
                    "op_family": op.op_family,
                    "normalized_name": op.op_family,
                    "models": [],
                    "total_downloads": 0,
                    "total_likes": 0,
                    "any_wired": False,
                    "all_wired": True,
                },
            )
            if key not in seen_in_model:
                seen_in_model.add(key)
                entry["models"].append(m.repo_id)
                entry["total_downloads"] += m.downloads
                entry["total_likes"] += m.likes
            if op.has_hub_kernel_decorator:
                entry["any_wired"] = True
            else:
                entry["all_wired"] = False

    gaps: list[GapItem] = []
    for entry in grouped.values():
        existing = _match_existing_hub_repos(entry["op_family"], known_kernel_repos)
        if entry["all_wired"] and entry["any_wired"]:
            status = "wired"
        elif existing:
            status = "hub_exists_not_wired"
        else:
            status = "missing"

        if missing_only and status != "missing":
            continue

        tier, est_pct, bottleneck_weight = OP_FAMILY_BOTTLENECK.get(
            entry["op_family"], ("medium", "5-15%", 1.0)
        )
        model_count = len(entry["models"])
        # Priority = (1) Missingness * (2) Bottleneck impact * (3) Popularity
        status_weight = 5.0 if status == "missing" else (0.5 if status == "hub_exists_not_wired" else 0.05)
        popularity = math.log10(entry["total_downloads"] + 10) + 0.5 * math.log10(entry["total_likes"] + 10)
        score = round(status_weight * bottleneck_weight * model_count * popularity, 2)

        gaps.append(
            GapItem(
                op_family=entry["op_family"],
                normalized_name=entry["normalized_name"],
                models=entry["models"],
                model_count=model_count,
                total_downloads=entry["total_downloads"],
                total_likes=entry["total_likes"],
                existing_hub_repos=existing,
                status=status,
                bottleneck_tier=tier,
                est_time_pct=est_pct,
                priority_score=score,
            )
        )

    gaps.sort(key=lambda g: g.priority_score, reverse=True)
    return GapReport(
        scanned_models=filtered_models,
        known_kernel_repos=known_kernel_repos,
        gaps=gaps,
    )
