"""Shared helpers for staged phase output, atomic commits, gates, and upstream checks."""
from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from p0_core.artifact_contract import (
    REQUIRED_PHASE_OUTPUTS,
    ArtifactManifest,
    artifact_descriptor,
    validate_artifact_manifest,
)
from p0_core.gates import GateManifest, GateReport
from p0_core.redaction import collect_secret_values, redact_structure
from p0_core.phase_contract import PhaseRequest, PhaseResult, phase_config_fingerprint

STAGING_DIR_NAME = "_staging"


def committed_artifact_path(project: Path | str, phase: str, *parts: str) -> Path:
    """Resolve a read-only artifact written by a previously committed phase."""
    return Path(project) / "project" / "artifacts" / phase / Path(*parts)


def gate_path_for(request: PhaseRequest) -> Path:
    raw = request.config.get("gate_path")
    return Path(raw) if raw else Path(request.project) / "project" / "logs" / "gate_manifest.json"


def require_upstream(project: Path | str, gate_path: Path, phase_name: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    gates = GateManifest.load(gate_path)
    if not gates.phase_passed(phase_name):
        return None, [{"code": "upstream_gate_failed", "phase": phase_name}]
    mpath = Path(project) / "project" / "artifacts" / phase_name / "manifest.json"
    checked = validate_artifact_manifest(
        mpath, root=project, required_outputs=REQUIRED_PHASE_OUTPUTS.get(phase_name, ()),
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
    missing_required = [k for k in REQUIRED_PHASE_OUTPUTS.get(phase, ()) if k not in outputs]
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


def run_segment_phase(
    *,
    phase: str,
    request: PhaseRequest,
    upstream_phase: str,
    execute_fn: Callable[[Path, Path, dict[str, Any]], dict[str, Any]],
    validate_fn: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    evaluate_fn: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    inputs_fn: Callable[[Path, dict[str, Any]], Mapping[str, Path]],
    collect_outputs_fn: Callable[[dict[str, Any], Path, dict[str, Any], dict[str, Any]], dict[str, Path]],
    tsv_stage: str,
    tsv_output_key: str,
    tsv_filename: str,
) -> PhaseResult:
    """Shared lifecycle for segment-oriented translation and proofreading phases."""
    from p0_core.decisions import optional_decision_inputs
    from p0_core.page_gate import apply_segment_page_gate
    from p0_core.review_tsv import segment_statuses, write_review_tsv

    gp = gate_path_for(request)
    cfg = dict(request.config)
    _, up_err = require_upstream(request.project, gp, upstream_phase)
    if up_err:
        return upstream_failed_result(
            phase=phase, project=request.project, gate_path=gp, issues=up_err, config=cfg,
        )
    staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), phase)
    res = execute_fn(request.project, staged, cfg)
    v = validate_fn(res, cfg)
    q = (
        evaluate_fn(res, cfg)
        if res.get("passed", True)
        else {"status": "not_evaluated", "passed": False, "issues": []}
    )
    outputs: dict[str, Any] = {}
    segments = (res.get("doc") or {}).get("segments") or []
    if res.get("passed", True):
        v = apply_segment_page_gate(staged, phase, segments, v, q, outputs)
        outputs.update(collect_outputs_fn(res, staged, v, q))
        if v.get("passed") and q.get("passed"):
            statuses = segment_statuses(segments, v, q)
            outputs[tsv_output_key] = write_review_tsv(staged / tsv_filename, segments, tsv_stage, statuses)
    return commit_phase_result(
        phase=phase,
        project=request.project,
        gate_path=gp,
        validator_report=v,
        qa_report=q,
        inputs=inputs_fn(request.project, cfg),
        optional_inputs=optional_decision_inputs(request.project, cfg),
        outputs=outputs,
        staged_dir=staged,
        config=cfg,
        detail={"segment_count": len(segments)},
    )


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
