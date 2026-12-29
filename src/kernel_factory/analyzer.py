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
    ("rms_norm", re.compile(r"rmsnorm|rms_norm", re.IGNORECASE)),
    ("layer_norm", re.compile(r"layernorm|layer_norm|groupnorm", re.IGNORECASE)),
    ("rotary_embedding", re.compile(r"rotary|rope", re.IGNORECASE)),
    ("moe", re.compile(r"moe|sparse.*block|router|expert", re.IGNORECASE)),
    ("ssm_mamba", re.compile(r"mamba|ssm|gateddeltanet|linearattention|gla", re.IGNORECASE)),
    ("flash_attention", re.compile(r"attention|mla|sdpa", re.IGNORECASE)),
    ("fused_mlp", re.compile(r"mlp|swiglu|geglu|ffn|feedforward", re.IGNORECASE)),
    ("activation", re.compile(r"silu|gelu|act|activation", re.IGNORECASE)),
]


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
    """Find existing Hub kernel repos that likely match an op family."""
    tokens = set(op_family.split("_"))
    matches: list[str] = []
    for repo in known_repos:
        repo_norm = normalize_op_name(repo)
        repo_tokens = set(repo_norm.split("_"))
        if op_family in repo_norm or (tokens and tokens.issubset(repo_tokens)):
            matches.append(repo)
    return matches


def build_gap_report(
    scanned_models: list[ModelScanResult],
    known_kernel_repos: list[str],
) -> GapReport:
    """Aggregate scanned models into a prioritized kernel gap report."""
    grouped: dict[str, dict] = {}
    for m in scanned_models:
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

        model_count = len(entry["models"])
        # Prioritize missing ops that appear across many popular models.
        status_weight = 2.0 if status == "missing" else (1.0 if status == "hub_exists_not_wired" else 0.1)
        popularity = math.log10(entry["total_downloads"] + 10) + 0.5 * math.log10(entry["total_likes"] + 10)
        score = round(status_weight * model_count * popularity, 2)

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
                priority_score=score,
            )
        )

    gaps.sort(key=lambda g: g.priority_score, reverse=True)
    return GapReport(
        scanned_models=scanned_models,
        known_kernel_repos=known_kernel_repos,
        gaps=gaps,
    )
