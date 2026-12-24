"""Uniform public contracts for all independently executable phases."""
from __future__ import annotations

import functools
import importlib.util
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypedDict, runtime_checkable

from p0_core.artifact_contract import ArtifactManifest
from p0_core.gates import GateReport
from p0_core.io_utils import canonical_json_hash, sha256_bytes, sha256_file, sha256_text
from p0_core.page_selection import parse_page_selection
from p0_core.redaction import is_secret_key
from p0_core.usage_tracker import DEFAULT_MAX_WORKERS

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

@dataclass(frozen=True)
class PhaseSpec:
    """Authoritative per-phase metadata: implementation version, dependencies, and wave group."""

    version: int = 1
    dependencies: tuple[str, ...] = ()
    parallel_group: str | None = None


PHASE_SPECS: dict[str, PhaseSpec] = {
    "p1_extract": PhaseSpec(version=4, dependencies=()),
    "p2_vision": PhaseSpec(version=4, dependencies=("p1_extract",)),
    "p3_document": PhaseSpec(version=5, dependencies=("p1_extract", "p2_vision")),
    "p4_reconstruct": PhaseSpec(version=5, dependencies=("p3_document",)),
    "p5_verify": PhaseSpec(version=4, dependencies=("p3_document", "p4_reconstruct")),
    "p6_translate": PhaseSpec(version=6, dependencies=("p3_document",)),
    "p7_figures": PhaseSpec(
        version=5,
        dependencies=("p1_extract", "p5_verify", "p6_translate"),
        parallel_group="post_translate",
    ),
    "p8_proofread": PhaseSpec(
        version=2,
        dependencies=("p6_translate",),
        parallel_group="post_translate",
    ),
    "p9_export": PhaseSpec(version=4, dependencies=("p5_verify", "p7_figures", "p8_proofread")),
}

# Derived backwards-compatible authoritative constants.
CONTRACT_PHASES: tuple[str, ...] = tuple(PHASE_SPECS.keys())
PHASE_VERSIONS: dict[str, int] = {name: spec.version for name, spec in PHASE_SPECS.items()}
PHASE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    name: spec.dependencies for name, spec in PHASE_SPECS.items()
}


def parallel_wave_groups() -> tuple[frozenset[str], ...]:
    """Derive independent multi-phase wave sets from PHASE_SPECS."""
    grouped: dict[str, list[str]] = {}
    for name, spec in PHASE_SPECS.items():
        if spec.parallel_group:
            grouped.setdefault(spec.parallel_group, []).append(name)
    return tuple(frozenset(members) for members in grouped.values() if len(members) > 1)


def phase_ancestors(phase_name: str) -> set[str]:
    """Return all transitive dependency phase names for a phase."""
    ancestors: set[str] = set()
    stack = list(PHASE_DEPENDENCIES.get(phase_name, ()))
    while stack:
        dep = stack.pop()
        if dep in ancestors:
            continue
        ancestors.add(dep)
        stack.extend(PHASE_DEPENDENCIES.get(dep, ()))
    return ancestors


class PipelineConfig(TypedDict, total=False):
    source_pdf: str
    source_language: str
    target_language: str
    pdf_mode: str
    mock_mode: bool
    llm_model: str
    llm_base_url: str
    llm_provider: str
    llm_api: str
    llm_service_tier: str
    llm_effort: str
    llm_max_output_tokens: int
    provider_max_workers: int
    cpu_max_workers: int
    gpu_max_workers: int
    provider_max_retries: int
    provider_timeout_s: float
    budget_usd: float
    max_expansion_ratio: float
    max_repair_attempts: int
    decisions_path: str
    review_tsv_path: str
    glossary: Mapping[str, Any]
    style: Mapping[str, Any]


# Configuration keys whose values can change a phase's outputs. Each phase
# declares its own CONFIG_KEYS in <phase>.contracts; this registry dynamically
# composes those declarations for resume fingerprinting.
@functools.lru_cache(maxsize=None)
def phase_config_keys(phase_name: str) -> tuple[str, ...]:
    """Load and deduplicate declared CONFIG_KEYS from <phase>.contracts."""
    contracts_path = Path(__file__).resolve().parent.parent / phase_name / "contracts.py"
    if not contracts_path.is_file():
        raise ValueError(f"Missing contracts module for phase {phase_name!r}")
    spec = importlib.util.spec_from_file_location(f"_phase_contracts_{phase_name}", contracts_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load contracts module for phase {phase_name!r}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    raw = getattr(mod, "CONFIG_KEYS", None)
    if not isinstance(raw, (tuple, list)) or not all(isinstance(k, str) and k for k in raw):
        raise ValueError(f"{phase_name}.contracts must define CONFIG_KEYS as a tuple of strings")
    keys = list(dict.fromkeys(raw))
    if "pages" not in keys:
        keys.append("pages")
    return tuple(keys)


PHASE_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    phase_name: phase_config_keys(phase_name) for phase_name in CONTRACT_PHASES
}


def _fingerprint_value(key: str, value: Any, _seen: set[int] | None = None, _depth: int = 0) -> Any:
    import types
    if is_secret_key(key):
        # Never persist the secret itself; a digest still detects changes.
        return {"kind": "secret", "sha256": sha256_text(str(value))}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if _depth > 6:
        return {"kind": "depth_limit"}
    seen = _seen if _seen is not None else set()
    identity = id(value)
    if identity in seen:
        return {"kind": "cycle"}
    seen.add(identity)
    try:
        if isinstance(value, Path):
            return {"kind": "path", "path": str(value)}
        if isinstance(value, functools.partial):
            return {
                "kind": "partial",
                "func": _fingerprint_value(key, value.func, seen, _depth + 1),
                "args": [_fingerprint_value(key, item, seen, _depth + 1) for item in value.args],
                "keywords": {
                    str(k): _fingerprint_value(str(k), v, seen, _depth + 1)
                    for k, v in sorted((value.keywords or {}).items(), key=lambda kv: str(kv[0]))
                },
            }
        if isinstance(value, types.CodeType):
            return {
                "kind": "code",
                "name": str(value.co_name),
                "code": sha256_bytes(value.co_code)[:16],
                "consts": [_fingerprint_value(key, item, seen, _depth + 1) for item in value.co_consts],
                "names": list(value.co_names),
            }
        if callable(value):
            code = getattr(value, "__code__", None)
            defaults = getattr(value, "__defaults__", None) or ()
            kwdefaults = getattr(value, "__kwdefaults__", None) or {}
            closure_items: dict[str, Any] = {}
            closure = getattr(value, "__closure__", None)
            if closure:
                freevars = list(getattr(code, "co_freevars", ()) or ())
                for index, cell in enumerate(closure):
                    try:
                        content = cell.cell_contents
                    except ValueError:
                        content = None
                    name = freevars[index] if index < len(freevars) else str(index)
                    closure_items[name] = _fingerprint_value(name, content, seen, _depth + 1)
            base: dict[str, Any] = {
                "kind": "callable",
                "name": f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', type(value).__qualname__)}",
                "defaults": [_fingerprint_value(key, item, seen, _depth + 1) for item in defaults],
                "kwdefaults": {str(k): _fingerprint_value(str(k), v, seen, _depth + 1) for k, v in sorted(kwdefaults.items(), key=lambda kv: str(kv[0]))},
                "closure": closure_items,
            }
            if code is not None:
                base["code"] = _fingerprint_value(key, code, seen, _depth + 1)
            else:
                call_method = getattr(type(value), "__call__", None)
                base["call"] = _fingerprint_value(key, call_method, seen, _depth + 1) if callable(call_method) else ""
                state = getattr(value, "__dict__", None)
                base["state"] = _fingerprint_value(key, state, seen, _depth + 1) if isinstance(state, Mapping) else None
                version = getattr(value, "__version__", None)
                if version is not None:
                    base["version"] = _fingerprint_value(key, version, seen, _depth + 1)
            return base
        if isinstance(value, Mapping):
            return {str(k): _fingerprint_value(str(k), v, seen, _depth + 1) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
        if isinstance(value, (list, tuple)):
            return [_fingerprint_value(key, item, seen, _depth + 1) for item in value]
        if isinstance(value, (set, frozenset)):
            return sorted((_fingerprint_value(key, item, seen, _depth + 1) for item in value), key=repr)
        return {"kind": "type", "name": f"{type(value).__module__}.{type(value).__qualname__}"}
    finally:
        seen.discard(identity)


def config_fingerprint(config: Mapping[str, Any], keys: tuple[str, ...] | list[str] | None = None) -> str:
    """Return a stable, secret-safe digest of the selected configuration keys."""
    selected = list(keys) if keys is not None else sorted(str(k) for k in config if str(k) not in {"run_id", "gate_path"})
    payload = {
        "phase_keys": sorted(selected),
        "values": {str(k): _fingerprint_value(str(k), config[k]) if k in config else None for k in selected},
    }
    return canonical_json_hash(payload)


def phase_config_fingerprint(phase: str, config: Mapping[str, Any]) -> str:
    keys = PHASE_CONFIG_KEYS.get(phase, ())
    config_digest = config_fingerprint(config, keys)
    return canonical_json_hash({
        "config": config_digest,
        "implementation_version": int(PHASE_VERSIONS.get(phase, 1)),
    })


@dataclass(frozen=True)
class ArtifactRef:
    name: str
    path: Path | str
    sha256: str = ""
    version: int = 1
    required: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def resolved_path(self, root: Path | str | None = None) -> Path:
        candidate = Path(self.path)
        if not candidate.is_absolute() and root is not None:
            candidate = Path(root) / candidate
        return candidate.resolve()


@dataclass(frozen=True)
class PhaseRequest:
    phase: str
    project: Path
    inputs: Mapping[str, ArtifactRef | Path | str] = field(default_factory=dict)
    config: Mapping[str, Any] = field(default_factory=dict)
    request_id: str = ""

    def __init__(
        self,
        phase: str,
        project: Path | str,
        inputs: Mapping[str, ArtifactRef | Path | str] | None = None,
        config: Mapping[str, Any] | None = None,
        request_id: str = "",
    ) -> None:
        object.__setattr__(self, "phase", str(phase))
        object.__setattr__(self, "project", Path(project))
        object.__setattr__(self, "inputs", dict(inputs) if inputs is not None else {})
        object.__setattr__(self, "config", dict(config) if config is not None else {})
        object.__setattr__(self, "request_id", str(request_id))

    def input_ref(self, name: str) -> ArtifactRef | None:
        value = self.inputs.get(name)
        if value is None:
            return None
        if isinstance(value, ArtifactRef):
            return value
        return ArtifactRef(name=name, path=value)

    def input_path(self, name: str, *, default: Path | str | None = None) -> Path | None:
        ref = self.input_ref(name)
        if ref is not None:
            return ref.resolved_path(self.project)
        configured = self.config.get(f"{name}_path") or self.config.get(name)
        if configured is not None:
            return ArtifactRef(name=name, path=configured).resolved_path(self.project)
        if default is not None:
            return ArtifactRef(name=name, path=default).resolved_path(self.project)
        return None


_CALLABLE_CONFIG_KEYS = frozenset({
    "vision_caller", "vision_verifier", "verification_vision_caller",
    "figure_verification_caller", "figure_qa", "translator", "reverse_translator",
    "semantic_evaluator", "translation_qa", "proofreader", "proofread_qa",
    "figure_translator", "tex_compiler", "target_pdf_compiler", "llm_transport",
    "reconstruction_ocr_caller", "ocr_verifier", "reconstruction_verifier",
    "escalation_translator", "strong_translator",
})


def _positive_int(value: Any, *, allow_zero: bool = False) -> bool:
    if isinstance(value, bool):
        return False
    try:
        number = int(value)
    except (TypeError, ValueError):
        return False
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        return False
    return number >= 0 if allow_zero else number >= 1


def validate_phase_config(phase: str, config: Any) -> list[dict[str, Any]]:
    """Validate typed runtime configuration at phase boundaries."""
    issues: list[dict[str, Any]] = []
    if not isinstance(config, Mapping):
        return [{"code": "config_not_mapping"}]
    for key in ("source_language", "target_language"):
        if key in config and config[key] is not None:
            if not isinstance(config[key], str) or not config[key].strip():
                issues.append({"code": "invalid_language_config", "key": key})
    if "pdf_mode" in config and config["pdf_mode"] not in {
        None, "not_requested", "optional", "auto", "required", "require", "mandatory",
        "none", "off", False, True,
    }:
        issues.append({"code": "invalid_pdf_mode"})
    for key in ("provider_max_workers", "cpu_max_workers", "gpu_max_workers"):
        if key in config and config[key] is not None and not _positive_int(config[key]):
            issues.append({"code": "invalid_concurrency_limit", "key": key})
    if "provider_max_retries" in config and config["provider_max_retries"] is not None:
        if not _positive_int(config["provider_max_retries"], allow_zero=True):
            issues.append({"code": "invalid_retry_limit", "key": "provider_max_retries"})
    for key in ("budget_usd", "provider_timeout_s", "tex_timeout_s", "max_expansion_ratio",
                "min_readable_font_size", "semantic_similarity_threshold",
                "semantic_min_length_ratio", "semantic_max_length_ratio",
                "semantic_evaluator_threshold", "semantic_sample_rate",
                "estimated_call_cost_usd", "estimated_input_tokens", "min_visual_similarity",
                "provider_retry_backoff_s"):
        if key in config and config[key] is not None:
            try:
                value = float(config[key])
            except (TypeError, ValueError):
                issues.append({"code": "invalid_numeric_config", "key": key})
                continue
            if not math.isfinite(value):
                issues.append({"code": "invalid_numeric_config", "key": key})
                continue
            if value < 0 or (key in {"provider_timeout_s", "tex_timeout_s", "max_expansion_ratio", "min_readable_font_size"} and value <= 0):
                issues.append({"code": "invalid_numeric_config", "key": key})
            elif key == "semantic_sample_rate" and value > 1.0:
                issues.append({"code": "invalid_numeric_config", "key": key})
    if "llm_max_output_tokens" in config and config["llm_max_output_tokens"] is not None:
        if not _positive_int(config["llm_max_output_tokens"]):
            issues.append({"code": "invalid_numeric_config", "key": "llm_max_output_tokens"})
    pricing = config.get("llm_pricing_usd_per_million")
    if pricing is not None:
        if not isinstance(pricing, Mapping):
            issues.append({"code": "invalid_numeric_config", "key": "llm_pricing_usd_per_million"})
        else:
            for pkey, pval in pricing.items():
                try:
                    pnumber = float(pval)
                except (TypeError, ValueError):
                    issues.append({"code": "invalid_numeric_config", "key": f"llm_pricing_usd_per_million.{pkey}"})
                    continue
                if not math.isfinite(pnumber) or pnumber < 0:
                    issues.append({"code": "invalid_numeric_config", "key": f"llm_pricing_usd_per_million.{pkey}"})
    for key in _CALLABLE_CONFIG_KEYS & set(config):
        if config[key] is not None and not callable(config[key]):
            issues.append({"code": "config_not_callable", "key": key})
    if "glossary" in config and config["glossary"] is not None and not isinstance(config["glossary"], Mapping):
        issues.append({"code": "invalid_glossary_config"})
    if "pages" in config and config["pages"] is not None:
        try:
            parsed_pages = parse_page_selection(config["pages"])
        except ValueError:
            issues.append({"code": "invalid_page_selection"})
        else:
            if parsed_pages is not None and not parsed_pages:
                issues.append({"code": "invalid_page_selection"})
    if "style" in config and config["style"] is not None and not isinstance(config["style"], Mapping):
        issues.append({"code": "invalid_style_config"})
    return issues


def resolve_resource_limits(config: Mapping[str, Any]) -> dict[str, int]:
    return {
        "api": max(1, int(config.get("provider_max_workers") or DEFAULT_MAX_WORKERS)),
        "cpu": max(1, int(config.get("cpu_max_workers") or 1)),
        "gpu": max(1, int(config.get("gpu_max_workers") or 1)),
    }


def validate_request_inputs(request: PhaseRequest) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    for name in sorted(request.inputs, key=str):
        ref = request.input_ref(str(name))
        if ref is None:
            continue
        path = ref.resolved_path(request.project)
        if not path.is_file():
            if ref.required:
                issues.append({"code": "missing_input", "input": ref.name, "path": str(path)})
            continue
        if ref.sha256:
            expected = ref.sha256.strip().lower()
            if not _SHA256_RE.fullmatch(expected) or sha256_file(path) != expected:
                issues.append({"code": "expected_sha256_mismatch", "input": ref.name})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


@dataclass
class PhaseResult:
    phase: str
    passed: bool
    manifest: ArtifactManifest | None = None
    gate: GateReport = field(default_factory=lambda: GateReport(phase=""))
    artifacts_dir: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    completed_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "passed": bool(self.passed),
            "artifacts_dir": self.artifacts_dir,
            "manifest": self.manifest.to_dict() if self.manifest is not None else None,
            "gate": self.gate.to_dict(),
            "detail": dict(self.detail),
            "completed_at": self.completed_at,
        }


@runtime_checkable
class Phase(Protocol):
    phase: str

    def run(self, request: PhaseRequest) -> PhaseResult: ...
