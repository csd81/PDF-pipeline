"""Shared helpers for staged phase output, atomic commits, gates, and upstream checks."""
from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.artifact_contract import (
    ArtifactManifest,
    artifact_descriptor,
    required_phase_outputs,
    validate_artifact_manifest,
)
from core.gates import GateManifest, GateReport
from core.io_utils import read_json
from core.redaction import collect_secret_values, redact_structure
from core.phase_contract import PhaseRequest, PhaseResult, phase_config_fingerprint

STAGING_DIR_NAME = "_staging"


def committed_artifact_path(project: Path | str, phase: str, *parts: str) -> Path:
    """Resolve a read-only artifact written by a previously committed phase."""
    return Path(project) / "project" / "artifacts" / phase / Path(*parts)


def resolve_document_model_path(project: Path | str, *, ingest_dir: Path | None = None) -> Path:
    """Return locked/document_model.json if present, else document_model.json."""
    root = Path(ingest_dir) if ingest_dir is not None else committed_artifact_path(project, "ingest")
    locked = root / "locked" / "document_model.json"
    return locked if locked.is_file() else (root / "document_model.json")


def resolve_translation_path(project: Path | str, *, translate_dir: Path | None = None) -> Path:
    """Return proofread_final.json if present, else translation.json."""
    root = Path(translate_dir) if translate_dir is not None else committed_artifact_path(project, "translate")
    proof = root / "proofread_final.json"
    return proof if proof.is_file() else (root / "translation.json")


def collect_issue_codes(*reports: Any, include_messages: bool = False) -> list[str]:
    """Return deduplicated issue codes across one or more validator/QA reports."""
    codes: list[str] = []
    for report in reports:
        if not isinstance(report, Mapping):
            continue
        raw_issues = report.get("issues")
        if not isinstance(raw_issues, (list, tuple)):
            continue
        for issue in raw_issues:
            if not isinstance(issue, Mapping):
                continue
            code = str(issue.get("code") or (issue.get("message") if include_messages else "") or "").strip()
            if code and code not in codes:
                codes.append(code)
    return codes


def gate_path_for(request: PhaseRequest) -> Path:
    raw = request.config.get("gate_path")
    return Path(raw) if raw else Path(request.project) / "project" / "logs" / "gate_manifest.json"


def require_upstream(project: Path | str, gate_path: Path, phase_name: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    gates = GateManifest.load(gate_path)
    if not gates.phase_passed(phase_name):
        return None, [{"code": "upstream_gate_failed", "phase": phase_name}]
    mpath = Path(project) / "project" / "artifacts" / phase_name / "manifest.json"
    checked = validate_artifact_manifest(
        mpath, root=project, required_outputs=required_phase_outputs(phase_name),
        require_passed=True,
    )
    if not checked.get("passed"):
        return None, [{"code": "upstream_manifest_invalid", "phase": phase_name, "errors": checked.get("errors", [])}]
    return checked["manifest"], []


def staging_phase_dir(project: Path | str, run_id: str, phase: str) -> Path:
    """Create a clean per-run staging directory for one phase's outputs."""
    staged = Path(project) / STAGING_DIR_NAME / (run_id or "manual") / phase
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True, exist_ok=True)
    return staged


def discard_phase_staging(project: Path | str, run_id: str, phase: str) -> None:
    staged = Path(project) / STAGING_DIR_NAME / (run_id or "manual") / phase
    shutil.rmtree(staged, ignore_errors=True)
    run_root = Path(project) / STAGING_DIR_NAME / (run_id or "manual")
    try:
        if run_root.is_dir() and not any(run_root.iterdir()):
            run_root.rmdir()
        staging_root = Path(project) / STAGING_DIR_NAME
        if staging_root.is_dir() and not any(staging_root.iterdir()):
            staging_root.rmdir()
    except OSError:
        pass


def _swap_directory(staged: Path, committed: Path) -> Path | None:
    """Replace the committed phase directory with the staged one.

    Returns the backup path so the caller can roll back if a later commit
    step (manifest/gate persistence) fails; the caller removes the backup only
    after the complete commit succeeds.
    """
    committed.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if committed.exists():
        backup = committed.with_name(f".{committed.name}.backup-{uuid.uuid4().hex[:8]}")
        os.rename(committed, backup)
    try:
        os.rename(staged, committed)
    except BaseException:
        if backup is not None and backup.exists() and not committed.exists():
            os.rename(backup, committed)
        raise
    return backup


def _descriptor_at_final(staged_path: Path, final_path: Path, project: Path) -> dict[str, Any]:
    """Descriptor whose hash/size come from staged output but path points to final location."""
    desc = artifact_descriptor(staged_path, root=project)
    try:
        desc["path"] = final_path.resolve().relative_to(project.resolve()).as_posix()
    except ValueError:
        desc["path"] = str(final_path.resolve())
    return desc


def _remap_outputs(
    outputs: Mapping[str, Path],
    staged_dir: Path,
    committed_dir: Path,
) -> dict[str, Path]:
    remapped: dict[str, Path] = {}
    staged_resolved = staged_dir.resolve()
    for key, path in outputs.items():
        candidate = Path(path)
        try:
            rel = candidate.resolve().relative_to(staged_resolved)
        except ValueError:
            remapped[key] = candidate
        else:
            remapped[key] = committed_dir / rel
    return remapped


def commit_phase_result(
    *,
    phase: str,
    project: Path | str,
    gate_path: Path,
    validator_report: dict[str, Any],
    qa_report: dict[str, Any],
    inputs: Mapping[str, Path],
    outputs: Mapping[str, Path],
    detail: Mapping[str, Any] | None = None,
    staged_dir: Path | None = None,
    config: Mapping[str, Any] | None = None,
    optional_inputs: Mapping[str, Path] | None = None,
) -> PhaseResult:
    """Record gates and atomically commit staged outputs only on success.

    On failure, staged outputs are discarded and any previously committed phase
    directory is left untouched (the gate manifest still records the failure).
    """
    project_path = Path(project)
    secrets = collect_secret_values(config) if config is not None else []
    if secrets:
        validator_report = redact_structure(validator_report, secrets)
        qa_report = redact_structure(qa_report, secrets)
    gate = GateReport.from_reports(phase, validator_report, qa_report)
    provenance: dict[str, Any] = {"phase": phase}
    if config is not None:
        provenance["config_fingerprint"] = phase_config_fingerprint(phase, config)

    if not gate.passed:
        if staged_dir is not None:
            shutil.rmtree(staged_dir, ignore_errors=True)
        input_desc = {k: artifact_descriptor(v, root=project_path) for k, v in inputs.items() if v.is_file()}
        manifest = ArtifactManifest(
            phase=phase,
            status="failed",
            inputs=input_desc,
            outputs={},
            provenance=provenance,
            detail=dict(detail or {}),
        )
        gates = GateManifest.load(gate_path)
        gates.record_report(gate, secret_values=secrets)
        return PhaseResult(phase, False, manifest, gate, str(project_path / "project" / "artifacts" / phase), dict(detail or {}))

    committed = project_path / "project" / "artifacts" / phase
    missing = [k for k, v in outputs.items() if not Path(v).is_file()]
    if missing:
        if staged_dir is not None:
            shutil.rmtree(staged_dir, ignore_errors=True)
        raise FileNotFoundError(f"{phase}: declared outputs missing before commit: {missing}")
    missing_required = [k for k in required_phase_outputs(phase) if k not in outputs]
    if missing_required:
        if staged_dir is not None:
            shutil.rmtree(staged_dir, ignore_errors=True)
        raise FileNotFoundError(f"{phase}: required outputs missing before commit: {missing_required}")
    input_desc = {
        k: artifact_descriptor(v, root=project_path) for k, v in inputs.items() if v.is_file()
    }
    for k, v in (optional_inputs or {}).items():
        input_desc[k] = artifact_descriptor(v, root=project, optional=True)
    safe_detail = redact_structure(dict(detail or {}), secrets) if secrets else dict(detail or {})
    backup: Path | None = None
    if staged_dir is not None:
        final_outputs = _remap_outputs(outputs, staged_dir, committed)
        output_desc = {
            k: _descriptor_at_final(Path(outputs[k]), final_outputs[k], project_path)
            for k in outputs
        }
        manifest = ArtifactManifest(
            phase=phase, status="passed", inputs=input_desc, outputs=output_desc,
            provenance=provenance, detail=safe_detail,
        )
        # Write/validate the manifest in staging before replacing the committed result.
        manifest.write(staged_dir / "manifest.json")
        backup = _swap_directory(staged_dir, committed)
    else:
        committed.mkdir(parents=True, exist_ok=True)
        final_outputs = dict(outputs)
        output_desc = {k: artifact_descriptor(v, root=project_path) for k, v in final_outputs.items()}
        manifest = ArtifactManifest(
            phase=phase, status="passed", inputs=input_desc, outputs=output_desc,
            provenance=provenance, detail=safe_detail,
        )
        manifest.write(committed / "manifest.json")

    try:
        gates = GateManifest.load(gate_path)
        gates.record_report(gate, secret_values=secrets)
    except BaseException:
        if staged_dir is not None:
            if committed.exists():
                shutil.rmtree(committed, ignore_errors=True)
            if backup is not None and backup.exists():
                os.rename(backup, committed)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    return PhaseResult(phase, True, manifest, gate, str(committed), safe_detail)



def upstream_failed_result(
    *,
    phase: str,
    project: Path | str,
    gate_path: Path,
    issues: list[dict[str, Any]],
    config: Mapping[str, Any] | None = None,
) -> PhaseResult:
    """Fail closed when an upstream gate or manifest barrier is not satisfied."""
    return commit_phase_result(
        phase=phase,
        project=project,
        gate_path=gate_path,
        validator_report={"status": "failed", "passed": False, "issues": issues},
        qa_report={"status": "not_evaluated", "passed": False},
        inputs={},
        outputs={},
        config=config,
    )

def restore_source_config(project: Path | str, config: dict[str, Any]) -> None:
    """Populate source_document/source_pdf from ingest artifacts so resumed runs match fingerprints."""
    if config.get("source_document") and config.get("source_pdf"):
        return
    root = Path(project)
    ingest_dir = root / "project" / "artifacts" / "ingest"
    source_path: Path | None = None
    manifest_path = ingest_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path)
            inputs = manifest.get("inputs") if isinstance(manifest, Mapping) else None
            entry = inputs.get("source_document") if isinstance(inputs, Mapping) else None
            raw = entry.get("path") if isinstance(entry, Mapping) else entry
            if isinstance(raw, str) and raw:
                candidate = Path(raw)
                if not candidate.is_absolute():
                    candidate = root / candidate
                if candidate.is_file():
                    source_path = candidate.resolve()
        except (OSError, ValueError, TypeError):
            source_path = None
    if source_path is None and ingest_dir.is_dir():
        for ext in (".pdf", ".tex", ".docx", ".md", ".txt"):
            candidate = ingest_dir / f"source{ext}"
            if candidate.is_file():
                source_path = candidate.resolve()
                break
    if source_path is None:
        return
    src_str = str(source_path)
    ext = source_path.suffix.lower()
    config.setdefault("source_document", src_str)
    config.setdefault("source_pdf", src_str)
    if ext:
        config.setdefault("source_format", ext.lstrip("."))
    if "strict_source_lock" not in config:
        config["strict_source_lock"] = ext in {".pdf", ".tex"}

