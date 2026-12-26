"""Unified stage state, boundary validation, fingerprints, and atomic commits."""
# ruff: noqa: E401, E501, E701, E702
from __future__ import annotations
import dataclasses, functools, json, math, os, shutil, time, uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from core.config import BUDGET_CONFIG_KEYS, LLM_CONFIG_KEYS, PROVIDER_CONFIG_KEYS, SEMANTIC_CONFIG_KEYS
from core.execution import DEFAULT_MAX_WORKERS
from core.io_utils import canonical_json_hash, sha256_file, sha256_text, write_json
from core.page_selection import parse_page_selection
from core.redaction import collect_secret_values, is_secret_key, redact_structure, redact_text
CONTRACT_PHASES: tuple[str, ...] = ("ingest", "translate", "export")
STAGING_DIR_NAME = "_staging"
REQUIRED_PHASE_OUTPUTS: dict[str, tuple[str, ...]] = {"ingest": ("document_model",), "translate": ("translation", "context", "review_tsv"), "export": ("target_document", "target_docx", "source_md", "target_md")}
PHASE_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "ingest": tuple(dict.fromkeys(("source_document", "source_documents", "source_pdf", "source", "source_path", "source_format", "pdf_password", "source_language", "target_language", "vision_caller", "render_dpi", "always_render_snapshots", "mock_mode", "provider_max_workers", "cpu_max_workers", "pages", *PROVIDER_CONFIG_KEYS, *BUDGET_CONFIG_KEYS, *LLM_CONFIG_KEYS))),
    "translate": tuple(dict.fromkeys(("source_language", "target_language", "glossary", "translator", "figure_translator", "proofreader", "glossary_miner", "enable_glossary_mining", "glossary_mining_max_chars", "glossary_mining_max_terms", "decisions_path", "review_tsv_path", "reverse_translator", "repair_translator", "translation_repair_caller", "escalation_translator", "strong_translator", "llm_strong_model", "llm_strong_provider", "llm_strong_base_url", "llm_strong_api_key_env", "llm_strong_api", "human_review_fallback", "max_repair_attempts", "semantic_evaluator", "embedding_semantic_screener", "semantic_evaluator_threshold", "enable_semantic_evaluation", "style", "register", "domain", "audience", "subject", "genre", "tone", "mock_mode", "terminology_domain", "terminology_dir", "kb_dir", "cpu_max_workers", "pages", "rule_distiller", "auto_distill_rules", "rule_promotion_threshold", "auto_learn_mode", "auto_learn_promotion_threshold", *SEMANTIC_CONFIG_KEYS, *PROVIDER_CONFIG_KEYS, *BUDGET_CONFIG_KEYS, *LLM_CONFIG_KEYS))),
    "export": tuple(dict.fromkeys(("source_language", "target_language", "cpu_max_workers", "pages", *PROVIDER_CONFIG_KEYS, *BUDGET_CONFIG_KEYS, *LLM_CONFIG_KEYS))),
}
@dataclass(frozen=True)
class PhaseSpec:
    version: int = 1; dependencies: tuple[str, ...] = ()
PHASE_SPECS = {"ingest": PhaseSpec(dependencies=()), "translate": PhaseSpec(dependencies=("ingest",)), "export": PhaseSpec(dependencies=("ingest", "translate"))}
class PhaseBoundaryConfig(BaseModel):
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True, strict=False)
    source_language: str | None = None; target_language: str | None = None
    provider_max_workers: int | None = Field(default=None, ge=1); cpu_max_workers: int | None = Field(default=None, ge=1)
    provider_max_retries: int | None = Field(default=None, ge=0)
    budget_usd: float | None = Field(default=None, ge=0.0, allow_inf_nan=False); provider_timeout_s: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    semantic_similarity_threshold: float | None = Field(default=None, ge=0.0, allow_inf_nan=False); semantic_min_length_ratio: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    semantic_max_length_ratio: float | None = Field(default=None, ge=0.0, allow_inf_nan=False); semantic_evaluator_threshold: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    semantic_sample_rate: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False); provider_retry_backoff_s: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    llm_max_output_tokens: int | None = Field(default=None, ge=1); llm_pricing_usd_per_million: dict[str, float] | None = None
    glossary: Mapping[str, Any] | None = None; style: Mapping[str, Any] | None = None
    source_documents: list[str | Path] | tuple[str | Path, ...] | None = None; pages: Any = None
    @field_validator("source_language", "target_language", mode="before")
    @classmethod
    def _lang(_cls, v: Any) -> Any:
        if v is not None and (not isinstance(v, str) or not v.strip()): raise ValueError("invalid_language_config")
        return v
    @field_validator("provider_max_workers", "cpu_max_workers", "provider_max_retries", "llm_max_output_tokens", mode="before")
    @classmethod
    def _ints(_cls, v: Any) -> Any:
        if v is None: return v
        if isinstance(v, bool) or (isinstance(v, float) and (not math.isfinite(v) or not v.is_integer())): raise ValueError("invalid_integer")
        return v
    @field_validator("llm_pricing_usd_per_million", mode="before")
    @classmethod
    def _pricing(_cls, v: Any) -> Any:
        if v is None: return v
        if not isinstance(v, Mapping): raise ValueError("pricing_not_mapping")
        out: dict[str, float] = {}
        for key, raw in v.items():
            value = float(raw); out[str(key)] = value
            if not math.isfinite(value) or value < 0: raise ValueError(f"invalid_rate:{key}")
        return out
    @field_validator("source_documents", mode="before")
    @classmethod
    def _sources(_cls, v: Any) -> Any:
        if v is None: return v
        valid = isinstance(v, (list, tuple)) and bool(v) and all(isinstance(i, (str, Path)) and str(i).strip() for i in v)
        if not valid: raise ValueError("invalid_source_documents")
        return v
    @field_validator("pages", mode="before")
    @classmethod
    def _pages(_cls, v: Any) -> Any:
        if v is not None:
            parsed = parse_page_selection(v)
            if parsed is not None and not parsed: raise ValueError("invalid_page_selection")
        return v
@dataclass(frozen=True)
class PhaseRequest:
    phase: str; project: Path
    inputs: Mapping[str, Path | str] = field(default_factory=dict); config: Mapping[str, Any] = field(default_factory=dict)
    request_id: str = ""; progress: Any = None
    def __init__(  # noqa: PLR0913, PLR0917
        self, phase: str, project: Path | str, inputs: Mapping[str, Path | str] | None = None, config: Mapping[str, Any] | None = None, request_id: str = "", progress: Any = None,
    ) -> None:
        object.__setattr__(self, "phase", str(phase)); object.__setattr__(self, "project", Path(project)); object.__setattr__(self, "inputs", dict(inputs or {}))
        object.__setattr__(self, "config", dict(config or {})); object.__setattr__(self, "request_id", str(request_id)); object.__setattr__(self, "progress", progress if callable(progress) else None)
    def _resolve(self, raw: Path | str) -> Path:
        candidate = Path(raw); return candidate.resolve() if candidate.is_absolute() else (self.project / candidate).resolve()
    def _configured_path(self, name: str) -> Path | None:
        for key in (f"{name}_path", name):
            if self.config.get(key) is not None: return self._resolve(self.config[key])
        return None
    def input_path(self, name: str, *, default: Path | str | None = None) -> Path | None:
        aliases = {"source_document": ("source_document", "source_pdf", "source"), "source_pdf": ("source_pdf", "source_document", "source"), "source": ("source", "source_document", "source_pdf")}
        for candidate in aliases.get(name, (name,)):
            if self.inputs.get(candidate) is not None: return self._resolve(self.inputs[candidate])
            configured = self._configured_path(candidate)
            if configured is not None: return configured
        return self._resolve(default) if default is not None else None
@dataclass
class PhaseResult:
    phase: str; passed: bool; manifest: dict[str, Any] | None = None; gate: dict[str, Any] | None = None
    artifacts_dir: str = ""; detail: dict[str, Any] = field(default_factory=dict)
    completed_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    def to_dict(self) -> dict[str, Any]:
        return {"phase": self.phase, "passed": bool(self.passed), "artifacts_dir": self.artifacts_dir, "manifest": self.manifest, "gate": self.gate or {}, "detail": dict(self.detail), "completed_at": self.completed_at}

def _plain(value: Any) -> Any:
    if isinstance(value, Mapping): result = {str(k): _plain(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)): result = [_plain(v) for v in value]
    elif isinstance(value, Enum): result = _plain(value.value)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type): result = _plain(dataclasses.asdict(value))
    elif isinstance(value, (str, int, float, bool)) or value is None: result = value
    else: result = str(value)
    return result
_EVALUATOR_PASSING = frozenset({"", "passed", "pass", "ok", "completed", "complete", "success"})

def evaluator_verdict_failure(raw: Any) -> str | None:
    if not isinstance(raw, Mapping): return None
    passed = raw.get("passed"); status = raw.get("status"); result: str | None = None
    if passed is not None: result = "invalid" if not isinstance(passed, bool) else ("failed" if not passed else None)
    if result is None and status is not None and not (isinstance(status, str) and status.strip().casefold() in _EVALUATOR_PASSING): result = "failed"
    return result

def report_passed(report: Any) -> bool:
    if report is None or isinstance(report, bool): return False
    try:
        if isinstance(report, Mapping): status, passed = report.get("status"), report.get("passed", True)
        else: status, passed = getattr(report, "status", None), getattr(report, "passed", True)
        return isinstance(status, str) and status.strip().casefold() == "passed" and passed is True
    except Exception:  # noqa: BLE001
        return False

def _issue_code(issue: Mapping[str, Any], include_messages: bool) -> str:
    raw = issue.get("code") or (issue.get("message") if include_messages else "")
    return str(raw or "").strip()

def collect_issue_codes(*reports: Any, include_messages: bool = False) -> list[str]:
    codes: list[str] = []
    for report in reports:
        if not isinstance(report, Mapping): continue
        for issue in report.get("issues") or []:
            if not isinstance(issue, Mapping): continue
            code = _issue_code(issue, include_messages)
            if code and code not in codes: codes.append(code)
    return codes

def validate_request_inputs(request: PhaseRequest) -> dict[str, Any]:
    issues = [{"code": "missing_input", "input": str(name), "path": str(path)} for name, raw in sorted(request.inputs.items(), key=lambda kv: str(kv[0])) if not (path := request._resolve(raw)).is_file()]
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

def phase_ancestors(phase_name: str) -> set[str]:
    ancestors: set[str] = set(); stack = list(PHASE_SPECS.get(phase_name, PhaseSpec()).dependencies)
    while stack:
        dep = stack.pop()
        if dep not in ancestors: ancestors.add(dep); stack.extend(PHASE_SPECS.get(dep, PhaseSpec()).dependencies)
    return ancestors

def _fp_leaf(key: str, value: Any) -> tuple[bool, Any]:
    if value is None or isinstance(value, (bool, int, float, str)): handled, converted = True, value
    elif isinstance(value, Path): handled, converted = True, {"path": str(value)}
    elif isinstance(value, functools.partial): handled, converted = True, {"partial": _fp_value(key, value.func), "args": [_fp_value(key, i) for i in value.args], "kwargs": {str(k): _fp_value(str(k), v) for k, v in sorted((value.keywords or {}).items())}}
    elif callable(value): handled, converted = True, {"callable": f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', type(value).__qualname__)}"}
    else: handled, converted = False, None
    return handled, converted

def _fp_container(key: str, value: Any) -> Any:
    if isinstance(value, Mapping): converted = {str(k): _fp_value(str(k), v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    elif isinstance(value, (list, tuple)): converted = [_fp_value(key, item) for item in value]
    elif isinstance(value, (set, frozenset)): converted = sorted((_fp_value(key, item) for item in value), key=repr)
    else: converted = {"type": f"{type(value).__module__}.{type(value).__qualname__}"}
    return converted

def _fp_value(key: str, value: Any) -> Any:
    if is_secret_key(key): return {"secret": sha256_text(str(value))}
    handled, converted = _fp_leaf(key, value)
    return converted if handled else _fp_container(key, value)

def phase_config_fingerprint(phase: str, config: Mapping[str, Any]) -> str:
    keys = PHASE_CONFIG_KEYS.get(phase, ()); values = {k: _fp_value(k, config[k]) if k in config else None for k in keys}
    return canonical_json_hash({"config": canonical_json_hash({"phase_keys": sorted(keys), "values": values}), "implementation_version": int(PHASE_SPECS.get(phase, PhaseSpec()).version)})
_CALLABLE_KEYS = frozenset({"vision_caller", "translator", "reverse_translator", "semantic_evaluator", "proofreader", "figure_translator", "llm_transport", "escalation_translator", "strong_translator", "rule_distiller"})
_FIELD_CODES = {"source_language": "invalid_language_config", "target_language": "invalid_language_config", "provider_max_workers": "invalid_concurrency_limit", "cpu_max_workers": "invalid_concurrency_limit", "provider_max_retries": "invalid_retry_limit", "glossary": "invalid_glossary_config", "style": "invalid_style_config", "source_documents": "invalid_source_documents", "pages": "invalid_page_selection"}
_UNKEYED_FIELDS = frozenset({"glossary", "style", "source_documents", "pages"})

def _config_error_entries(exc: ValidationError) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for err in exc.errors():
        loc = err.get("loc") or (); field_name = str(loc[0]) if loc else ""; entry: dict[str, Any] = {"code": _FIELD_CODES.get(field_name, "invalid_numeric_config")}
        if field_name not in _UNKEYED_FIELDS: entry["key"] = ".".join(str(part) for part in loc) if loc else field_name
        issues.append(entry)
    return issues

def validate_phase_config(_phase: str, config: Any) -> list[dict[str, Any]]:
    if not isinstance(config, Mapping): return [{"code": "config_not_mapping"}]
    issues: list[dict[str, Any]] = []
    try: PhaseBoundaryConfig.model_validate(dict(config))
    except ValidationError as exc: issues.extend(_config_error_entries(exc))
    for key in _CALLABLE_KEYS & set(config):
        if config[key] is not None and not callable(config[key]): issues.append({"code": "config_not_callable", "key": key})
    return issues

def resolve_resource_limits(config: Mapping[str, Any]) -> dict[str, int]: return {"api": max(1, int(config.get("provider_max_workers") or DEFAULT_MAX_WORKERS)), "cpu": max(1, int(config.get("cpu_max_workers") or 1))}

def committed_artifact_path(project: Path | str, phase: str, *parts: str) -> Path: return Path(project) / "project" / "artifacts" / phase / Path(*parts)

def resolve_document_model_path(project: Path | str, *, ingest_dir: Path | None = None) -> Path:
    root = Path(ingest_dir) if ingest_dir is not None else committed_artifact_path(project, "ingest")
    return root / "document_model.json"

def resolve_translation_path(project: Path | str, *, translate_dir: Path | None = None) -> Path:
    root = Path(translate_dir) if translate_dir is not None else committed_artifact_path(project, "translate"); proof = root / "proofread_final.json"
    return proof if proof.is_file() else (root / "translation.json")

def state_path(project: Path | str) -> Path: return Path(project) / "project" / "state.json"

def load_state(project: Path | str) -> dict[str, Any]:
    path = state_path(project); data: Any = {}
    if path.is_file():
        try: data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError): data = {}
    return data if isinstance(data, dict) else {}

def update_state_entry(project: Path | str, phase: str, entry: Mapping[str, Any]) -> None:
    state = load_state(project); state[str(phase)] = _plain(dict(entry)); write_json(state_path(project), state)

def _descriptor(path: Path | str, root: Path, *, optional: bool = False) -> dict[str, Any]:
    target = Path(path); entry: dict[str, Any] = {"exists": target.is_file()}
    if optional: entry["optional"] = True
    try: entry["path"] = target.resolve().relative_to(root.resolve()).as_posix()
    except ValueError: entry["path"] = str(target.resolve())
    if target.is_file(): entry["size"] = target.stat().st_size; entry["sha256"] = sha256_file(target)
    return entry

def _descriptor_usable(root: Path, desc: Any, *, is_input: bool) -> bool:
    if not isinstance(desc, Mapping) or not isinstance(desc.get("path"), str) or not desc["path"]: usable = False
    else:
        candidate = Path(desc["path"])
        if not candidate.is_absolute(): candidate = root / candidate
        was_present = desc.get("exists") is True
        if not candidate.is_file(): usable = desc.get("optional") is True and not was_present
        elif not was_present: usable = not is_input
        else: expected = desc.get("sha256"); usable = not expected or sha256_file(candidate) == str(expected).lower()
    return usable

def state_entry_usable(project: Path | str, entry: Mapping[str, Any] | None) -> bool:
    outputs = entry.get("outputs") if isinstance(entry, Mapping) and entry.get("passed") is True else None; root = Path(project)
    usable = isinstance(outputs, Mapping) and all(_descriptor_usable(root, d, is_input=False) for d in outputs.values())
    inputs = entry.get("inputs") if usable and isinstance(entry, Mapping) else None
    return usable and (not isinstance(inputs, Mapping) or all(_descriptor_usable(root, d, is_input=True) for d in inputs.values()))

def staging_phase_dir(project: Path | str, run_id: str, phase: str) -> Path:
    staged = Path(project) / STAGING_DIR_NAME / (run_id or "manual") / phase; shutil.rmtree(staged, ignore_errors=True); staged.mkdir(parents=True, exist_ok=True); return staged

def discard_phase_staging(project: Path | str, run_id: str, phase: str) -> None:
    run_root = Path(project) / STAGING_DIR_NAME / (run_id or "manual"); shutil.rmtree(run_root / phase, ignore_errors=True)
    for directory in (run_root, Path(project) / STAGING_DIR_NAME):
        try:
            if directory.is_dir() and not any(directory.iterdir()): directory.rmdir()
        except OSError: pass

def swap_directory(staged: Path, committed: Path) -> Path | None:
    committed.parent.mkdir(parents=True, exist_ok=True); backup: Path | None = None
    if committed.exists(): backup = committed.with_name(f".{committed.name}.backup-{uuid.uuid4().hex[:8]}"); os.rename(committed, backup)
    try: os.rename(staged, committed)
    except BaseException:
        if backup is not None and backup.exists() and not committed.exists(): os.rename(backup, committed)
        raise
    return backup

def _redact_reports(validator_report: dict[str, Any], qa_report: dict[str, Any], detail: Mapping[str, Any] | None, config: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    secrets = collect_secret_values(config) if config is not None else []; raw_detail = dict(detail or {})
    return (validator_report, qa_report, raw_detail) if not secrets else (redact_structure(validator_report, secrets), redact_structure(qa_report, secrets), redact_structure(raw_detail, secrets))

def _collect_input_descriptors(root: Path, inputs: Mapping[str, Path], optional_inputs: Mapping[str, Path] | None) -> dict[str, Any]:
    input_desc = {k: _descriptor(v, root) for k, v in inputs.items() if v.is_file()}
    for k, v in (optional_inputs or {}).items(): input_desc[k] = _descriptor(v, root, optional=True)
    return input_desc

def _rebase_outputs(phase: str, root: Path, outputs: Mapping[str, Path], output_desc: dict[str, Any], staged_dir: Path) -> None:
    committed = root / "project" / "artifacts" / phase; staged_resolved = staged_dir.resolve()
    for key, desc in output_desc.items():
        candidate = Path(outputs[key])
        try: final_path = committed / candidate.resolve().relative_to(staged_resolved)
        except ValueError: final_path = candidate
        try: desc["path"] = final_path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError: desc["path"] = str(final_path.resolve())

def _describe_outputs(phase: str, root: Path, outputs: Mapping[str, Path], staged_dir: Path | None) -> dict[str, Any]:
    missing = [k for k, v in outputs.items() if not Path(v).is_file()] + [k for k in REQUIRED_PHASE_OUTPUTS.get(phase, ()) if k not in outputs]
    if missing: raise FileNotFoundError(f"{phase}: missing outputs before commit: {missing}")
    output_desc = {k: _descriptor(v, root) for k, v in outputs.items()}
    if staged_dir is not None: _rebase_outputs(phase, root, outputs, output_desc, staged_dir)
    return output_desc

def _commit_passed_stage(root: Path, phase: str, staged_dir: Path | None, committed: Path, entry: dict[str, Any]) -> None:
    backup = swap_directory(staged_dir, committed) if staged_dir is not None else None
    try: update_state_entry(root, phase, entry)
    except BaseException:
        if staged_dir is not None:
            shutil.rmtree(committed, ignore_errors=True)
            if backup is not None and backup.exists(): os.rename(backup, committed)
        raise
    if backup is not None: shutil.rmtree(backup, ignore_errors=True)

def _reports_passed(val_rep: Mapping[str, Any], qa_rep: Mapping[str, Any]) -> bool:
    return bool(report_passed(val_rep) and report_passed(qa_rep))

def _commit_metadata(phase: str, config: Mapping[str, Any] | None) -> tuple[str, str]:
    fingerprint = phase_config_fingerprint(phase, config) if config is not None else ""
    return fingerprint, str((config or {}).get("run_id") or "")

def _gate_payload(phase: str, passed: bool, val_rep: Mapping[str, Any], qa_rep: Mapping[str, Any]) -> dict[str, Any]:
    return {"phase": phase, "status": "passed" if passed else "failed", "passed": passed, "validator": _plain(dict(val_rep)), "qa": _plain(dict(qa_rep))}

def commit_phase_result(  # noqa: PLR0913
    *, phase: str, project: Path | str, validator_report: dict[str, Any], qa_report: dict[str, Any], inputs: Mapping[str, Path], outputs: Mapping[str, Path], detail: Mapping[str, Any] | None = None, staged_dir: Path | None = None, config: Mapping[str, Any] | None = None, optional_inputs: Mapping[str, Path] | None = None,
) -> PhaseResult:
    root = Path(project); val_rep, qa_rep, safe_detail = _redact_reports(validator_report, qa_report, detail, config)
    passed = _reports_passed(val_rep, qa_rep); fingerprint, run_id = _commit_metadata(phase, config)
    input_desc = _collect_input_descriptors(root, inputs, optional_inputs); committed = root / "project" / "artifacts" / phase
    gate = _gate_payload(phase, passed, val_rep, qa_rep)
    if not passed:
        if staged_dir is not None: shutil.rmtree(staged_dir, ignore_errors=True)
        update_state_entry(root, phase, {"passed": False, "fingerprint": fingerprint, "outputs": {}, "inputs": input_desc, "validator": dict(val_rep), "qa": dict(qa_rep), "detail": safe_detail, "run_id": run_id})
        return PhaseResult(phase, False, None, gate, str(committed), dict(detail or {}))
    try: output_desc = _describe_outputs(phase, root, outputs, staged_dir)
    except FileNotFoundError:
        if staged_dir is not None: shutil.rmtree(staged_dir, ignore_errors=True)
        raise
    entry = {"passed": True, "fingerprint": fingerprint, "outputs": output_desc, "inputs": input_desc, "validator": dict(val_rep), "qa": dict(qa_rep), "detail": safe_detail, "run_id": run_id}
    _commit_passed_stage(root, phase, staged_dir, committed, entry)
    return PhaseResult(phase, True, {"phase": phase, "outputs": output_desc}, gate, str(committed), safe_detail)

def require_upstream(project: Path | str, phase_name: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    entry = load_state(project).get(str(phase_name))
    if not isinstance(entry, Mapping) or entry.get("passed") is not True: return None, [{"code": "upstream_gate_failed", "phase": phase_name}]
    if not state_entry_usable(project, entry): return None, [{"code": "upstream_manifest_invalid", "phase": phase_name, "errors": ["state outputs invalid"]}]
    return dict(entry), []

def mark_phase_failed(project: Path | str, phase: str, reason: str, *, config: Mapping[str, Any] | None = None) -> None:
    secrets = collect_secret_values(config) if config is not None else []; safe_reason = redact_text(reason, secrets)
    update_state_entry(project, phase, {"passed": False, "fingerprint": phase_config_fingerprint(phase, config or {}), "outputs": {}, "inputs": {}, "detail": {"error": safe_reason}, "run_id": str((config or {}).get("run_id") or "")})

def upstream_failed_result(*, phase: str, project: Path | str, issues: list[dict[str, Any]], config: Mapping[str, Any] | None = None) -> PhaseResult:
    return commit_phase_result(phase=phase, project=project, validator_report={"status": "failed", "passed": False, "issues": issues}, qa_report={"status": "not_evaluated", "passed": False}, inputs={}, outputs={}, config=config)
