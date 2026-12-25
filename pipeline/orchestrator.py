"""Central orchestrator with strict inter-phase gate barriers and resume."""
from __future__ import annotations

import importlib
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipeline.artifact_contract import (
    ArtifactManifest,
    required_phase_outputs,
    validate_artifact_manifest,
)
from core.execution import release_run_api_semaphore
from core.io_utils import read_json
from pipeline.gates import GateManifest, GateReport, report_passed
from pipeline.phase_contract import (
    CONTRACT_PHASES,
    PHASE_SPECS,
    phase_ancestors,
    PhaseRequest,
    PhaseResult,
    phase_config_fingerprint,
    resolve_resource_limits,
    validate_phase_config,
    validate_request_inputs,
)
from pipeline.phase_helpers import discard_phase_staging
from core.progress import ProgressCallback, notify_progress
from core.redaction import collect_secret_values, redact_text
from pipeline import publication
from core.run_log import append_event

__all__ = [
    "CONTRACT_PHASES",
    "OrchestrationResult",
    "PhaseOrchestrator",
    "PhaseRunRecord",
    "default_phase_registry",
    "resolve_phase",
]


@dataclass
class PhaseRunRecord:
    phase: str
    status: str
    passed: bool
    skipped: bool = False
    duration_s: float = 0.0
    issues: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class OrchestrationResult:
    status: str
    passed: bool
    exit_code: int
    run_id: str
    failed_phase: str | None = None
    records: list[PhaseRunRecord] = field(default_factory=list)
    results: list[PhaseResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "run_id": self.run_id,
            "failed_phase": self.failed_phase,
            "records": [
                {
                    "phase": r.phase,
                    "status": r.status,
                    "passed": r.passed,
                    "skipped": r.skipped,
                    "duration_s": round(r.duration_s, 4),
                    "issues": r.issues,
                }
                for r in self.records
            ],
        }


def resolve_phase(phase_name: str) -> Any:
    if phase_name not in PHASE_SPECS:
        raise ValueError(f"Unknown phase: {phase_name!r}")
    mod = importlib.import_module(f"{phase_name}.phase")
    candidate = getattr(mod, "phase", None)
    if candidate is None or not hasattr(candidate, "run"):
        raise ValueError(f"{phase_name}.phase exposes no runnable `phase` object")
    return candidate


def restore_source_config(project: Path | str, config: dict[str, Any]) -> None:
    """Populate source path config from ingest artifacts so resumed runs match fingerprints."""
    if config.get("source_document") and config.get("source_pdf"):
        return
    root = Path(project)
    ingest_dir = root / "project" / "artifacts" / "ingest"
    source_paths: list[Path] = []
    manifest_path = ingest_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path)
            inputs = manifest.get("inputs") if isinstance(manifest, Mapping) else None
            if isinstance(inputs, Mapping):
                keys = sorted(
                    (str(k) for k in inputs if k == "source_document" or str(k).startswith("source_document_")),
                    key=lambda k: (0, 0) if k == "source_document" else (
                        1, int(k.rsplit("_", 1)[-1]) if k.rsplit("_", 1)[-1].isdigit() else 999999
                    ),
                )
                for key in keys:
                    entry = inputs.get(key)
                    raw = entry.get("path") if isinstance(entry, Mapping) else entry
                    if not isinstance(raw, str) or not raw:
                        continue
                    candidate = Path(raw)
                    if not candidate.is_absolute():
                        candidate = root / candidate
                    if candidate.is_file():
                        source_paths.append(candidate.resolve())
        except (OSError, ValueError, TypeError):
            source_paths = []
    if not source_paths and ingest_dir.is_dir():
        for ext in (".pdf", ".tex", ".docx", ".md", ".txt"):
            candidate = ingest_dir / f"source{ext}"
            if candidate.is_file():
                source_paths = [candidate.resolve()]
                break
    if not source_paths:
        try:
            from pipeline.workspaces import workspace_source_paths
            source_paths = workspace_source_paths(root)
        except (ImportError, OSError):
            source_paths = []
    if not source_paths:
        return
    src_str = str(source_paths[0])
    ext = source_paths[0].suffix.lower()
    config.setdefault("source_document", src_str)
    config.setdefault("source_pdf", src_str)
    if len(source_paths) > 1:
        config.setdefault("source_documents", [str(path) for path in source_paths])
    if ext:
        config.setdefault("source_format", ext.lstrip("."))
    if "strict_source_lock" not in config:
        config["strict_source_lock"] = any(
            path.suffix.lower() in {".pdf", ".tex"} for path in source_paths
        )


def default_phase_registry() -> dict[str, Any]:
    return {name: resolve_phase(name) for name in CONTRACT_PHASES}


def _registry_for(required_phases: tuple[str, ...], phases: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        name: (phases[name] if phases is not None and name in phases else resolve_phase(name))
        for name in required_phases
    }


class PhaseOrchestrator:
    def __init__(
        self,
        project: Path | str,
        phases: Mapping[str, Any] | None = None,
        *,
        required_phases: Sequence[str] | None = None,
        config: Mapping[str, Any] | None = None,
        resume: bool = False,
        run_id: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.project = Path(project).resolve()
        self.progress_callback = progress_callback if callable(progress_callback) else None
        self.required_phases = tuple(required_phases or (phases.keys() if phases is not None else CONTRACT_PHASES))
        self.phases = _registry_for(self.required_phases, phases)
        self.config = dict(config or {})
        self.resume = bool(resume)
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        self.logs_dir = self.project / "project" / "logs"
        self.gate_path = self.logs_dir / "gate_manifest.json"

    def _manifest_file(self, phase_name: str) -> Path:
        return self.project / "project" / "artifacts" / phase_name / "manifest.json"

    def _effective_config(self, phase_name: str) -> dict[str, Any]:
        return {**self.config, "run_id": self.run_id, "gate_path": str(self.gate_path)}

    def _record_failure(self, phase_name: str, reason: str) -> None:
        safe_reason = redact_text(reason, collect_secret_values(self.config))
        GateManifest.load(self.gate_path).fail(phase_name, safe_reason, secret_values=collect_secret_values(self.config))
        discard_phase_staging(self.project, self.run_id, phase_name)

    def _emit_progress(self, message: str) -> None:
        notify_progress(self.progress_callback, message)

    def _can_resume(self, phase_name: str) -> PhaseResult | None:
        gates = GateManifest.load(self.gate_path)
        if not gates.phase_passed(phase_name):
            return None
        mpath = self._manifest_file(phase_name)
        if not mpath.is_file():
            return None
        checked = validate_artifact_manifest(
            mpath, root=self.project,
            required_outputs=required_phase_outputs(phase_name),
            require_passed=True,
        )
        if not checked.get("passed"):
            return None
        manifest = ArtifactManifest.load(mpath)
        expected_fp = phase_config_fingerprint(phase_name, self._effective_config(phase_name))
        if manifest.provenance.get("config_fingerprint") != expected_fp:
            return None
        entry = gates.phases.get(phase_name) or {}
        gate = GateReport.from_reports(phase_name, entry.get("validator"), entry.get("qa"))
        return PhaseResult(phase_name, True, manifest, gate, str(mpath.parent), {"resumed": True})

    def _redacted_issues(self, issues: Any, secrets: list[str]) -> list[dict[str, Any]]:
        failure_issues: list[dict[str, Any]] = []
        for issue in issues or []:
            if not isinstance(issue, Mapping):
                failure_issues.append({"code": str(issue)})
                continue
            entry = dict(issue)
            for key in ("message", "token"):
                if key in entry:
                    entry[key] = redact_text(str(entry[key]), secrets)
            failure_issues.append(entry)
        return failure_issues

    def _phase_outcome(self, phase_name: str, result: Any, secrets: list[str]) -> tuple[bool, list[dict[str, Any]]]:
        gates = GateManifest.load(self.gate_path)
        mpath = self._manifest_file(phase_name)
        manifest_ok = mpath.is_file() and validate_artifact_manifest(
            mpath, root=self.project,
            required_outputs=required_phase_outputs(phase_name),
            require_passed=True,
        )["passed"]
        passed = bool(
            isinstance(result, PhaseResult)
            and result.passed is True
            and result.gate.passed is True
            and report_passed(result.gate.validator)
            and report_passed(result.gate.qa)
            and gates.phase_passed(phase_name)
            and manifest_ok
        )
        if passed:
            return True, []
        if not isinstance(result, PhaseResult):
            self._record_failure(phase_name, "phase returned invalid result")
            return False, [{"code": "invalid_phase_result"}]
        if gates.phase_passed(phase_name):
            self._record_failure(phase_name, "phase did not pass gate barrier")
        elif not gates.phases.get(phase_name):
            self._record_failure(phase_name, "gate barrier failed")
        failure_issues = self._redacted_issues(result.gate.validator.get("issues"), secrets)
        failure_issues.extend(self._redacted_issues(result.gate.qa.get("issues"), secrets))
        if not failure_issues:
            if not manifest_ok:
                failure_issues.append({"code": "artifact_manifest_invalid"})
            elif not gates.phase_passed(phase_name):
                failure_issues.append({"code": "gate_manifest_failed"})
            else:
                failure_issues.append({"code": "gate_barrier_failed"})
        return False, failure_issues

    def _call_phase(
        self, phase_name: str, request: PhaseRequest, secrets: list[str], t0: float,
    ) -> tuple[Any, PhaseRunRecord | None, str]:
        try:
            return self.phases[phase_name].run(request), None, "ok"
        except KeyboardInterrupt:
            discard_phase_staging(self.project, self.run_id, phase_name)
            dur = time.monotonic() - t0
            append_event(self.logs_dir, {
                "event": "phase_interrupted", "run_id": self.run_id,
                "phase": phase_name, "duration_s": round(dur, 4),
            }, secret_values=secrets)
            return None, PhaseRunRecord(
                phase_name, "interrupted", False, duration_s=dur, issues=[{"code": "interrupted"}],
            ), "interrupted"
        except Exception as exc:  # noqa: BLE001 - phase boundary fails closed
            message = f"{type(exc).__name__}: {exc}"
            safe_message = redact_text(message, secrets)
            self._record_failure(phase_name, safe_message)
            append_event(self.logs_dir, {
                "event": "phase_error", "run_id": self.run_id,
                "phase": phase_name, "error": safe_message,
            }, secret_values=secrets)
            return None, PhaseRunRecord(
                phase_name, "failed", False, duration_s=time.monotonic() - t0,
                issues=[{"code": "phase_exception", "message": safe_message}],
            ), "exception"

    def _run_one_phase(
        self, phase_name: str, rerun_phases: set[str], secrets: list[str],
    ) -> tuple[str, PhaseRunRecord, PhaseResult | None, bool, bool]:
        t0 = time.monotonic()
        ancestors = phase_ancestors(phase_name)
        deps_current = not any(dep in rerun_phases for dep in ancestors)
        if self.resume:
            stale = sorted(
                dep for dep in ancestors
                if dep not in rerun_phases and self._can_resume(dep) is None
            )
            if stale:
                stale_issues = [{"code": "stale_upstream_artifacts", "phase": dep} for dep in stale]
                self._emit_progress(f"{phase_name}: cannot resume — stale upstream artifacts: {', '.join(stale)}")
                self._record_failure(phase_name, f"stale upstream artifacts: {stale}")
                return (
                    phase_name,
                    PhaseRunRecord(
                        phase_name, "failed", False,
                        duration_s=time.monotonic() - t0, issues=stale_issues,
                    ),
                    None, True, False,
                )
            if deps_current:
                resumed = self._can_resume(phase_name)
                if resumed is not None:
                    self._emit_progress(f"{phase_name}: reusing cached artifacts (resume)")
                    return (
                        phase_name,
                        PhaseRunRecord(phase_name, "skipped", True, skipped=True),
                        resumed, False, False,
                    )

        phase_cfg = self._effective_config(phase_name)
        self._emit_progress(f"{phase_name}: starting")
        request = PhaseRequest(
            phase=phase_name, project=self.project, config=phase_cfg,
            progress=self.progress_callback,
        )
        preflight_issues = list(validate_request_inputs(request).get("issues") or [])
        preflight_issues.extend(validate_phase_config(phase_name, phase_cfg))
        if preflight_issues:
            self._emit_progress(f"{phase_name}: preflight configuration failed")
            self._record_failure(phase_name, f"preflight failed: {preflight_issues}")
            return (
                phase_name,
                PhaseRunRecord(
                    phase_name, "failed", False,
                    duration_s=time.monotonic() - t0, issues=preflight_issues,
                ),
                None, True, False,
            )

        result, failure_record, kind = self._call_phase(phase_name, request, secrets, t0)
        if kind != "ok":
            self._emit_progress(f"{phase_name}: {kind}")
            return (
                phase_name,
                failure_record,  # type: ignore[return-value]
                None, True, kind == "interrupted",
            )

        passed, failure_issues = self._phase_outcome(phase_name, result, secrets)
        dur = time.monotonic() - t0
        append_event(self.logs_dir, {
            "event": "phase_end", "run_id": self.run_id, "phase": phase_name,
            "passed": passed, "duration_s": round(dur, 4),
        }, secret_values=secrets)
        if not passed:
            codes = ", ".join(
                str(issue.get("code") or "issue")
                for issue in failure_issues
                if isinstance(issue, Mapping)
            )
            self._emit_progress(
                f"{phase_name}: failed in {dur:.1f}s" + (f" ({codes})" if codes else "")
            )
            return (
                phase_name,
                PhaseRunRecord(phase_name, "failed", False, duration_s=dur, issues=failure_issues),
                None, True, False,
            )
        self._emit_progress(f"{phase_name}: passed in {dur:.1f}s")
        return (
            phase_name,
            PhaseRunRecord(phase_name, "passed", True, duration_s=dur),
            result, False, False,
        )

    def _publish_complete(
        self, secrets: list[str], records: list[PhaseRunRecord],
    ) -> tuple[str, bool, bool, str | None]:
        status, all_passed, interrupted, failed_phase = "complete", True, False, None
        try:
            published = publication.publish_project(self.project, self.config, run_id=self.run_id)
        except KeyboardInterrupt:
            publication.discard_publication_staging(self.project)
            return "interrupted", False, True, "publication"
        except Exception as exc:  # noqa: BLE001 - publication boundary fails closed
            publication.discard_publication_staging(self.project)
            safe_message = redact_text(f"{type(exc).__name__}: {exc}", secrets)
            records.append(PhaseRunRecord(
                "publication", "failed", False,
                issues=[{"code": "publication_exception", "message": safe_message}],
            ))
            append_event(self.logs_dir, {
                "event": "publication_error", "run_id": self.run_id, "error": safe_message,
            }, secret_values=secrets)
            return "validation_failed", False, False, "publication"
        if not published.get("passed"):
            publication.discard_publication_staging(self.project)
            issues = published.get("issues") or [{"code": "publication_failed"}]
            issues = [
                {**dict(item), **({"message": redact_text(str(item["message"]), secrets)} if "message" in item else {})}
                if isinstance(item, Mapping) else item
                for item in issues
            ]
            records.append(PhaseRunRecord("publication", "failed", False, issues=issues))
            return "validation_failed", False, False, "publication"
        return status, all_passed, interrupted, failed_phase

    def run(self) -> OrchestrationResult:
        config_issues = validate_phase_config("orchestrator", self.config)
        limits = resolve_resource_limits(self.config) if not config_issues else {}
        secrets = collect_secret_values(self.config)
        append_event(self.logs_dir, {
            "event": "run_start", "run_id": self.run_id,
            "phases": list(self.required_phases), "limits": limits,
        }, secret_values=secrets)
        if config_issues:
            append_event(self.logs_dir, {
                "event": "run_end", "run_id": self.run_id,
                "status": "validation_failed", "failed_phase": None,
            }, secret_values=secrets)
            return OrchestrationResult(
                status="validation_failed", passed=False, exit_code=1, run_id=self.run_id,
                failed_phase=None,
                records=[PhaseRunRecord("configuration", "failed", False, issues=config_issues)],
                results=[],
            )
        records: list[PhaseRunRecord] = []
        results: list[PhaseResult] = []
        failed_phase: str | None = None
        interrupted = False
        rerun_phases: set[str] = set()

        try:
            for phase_name in self.required_phases:
                _name, record, result, failed, was_interrupted = self._run_one_phase(
                    phase_name, set(rerun_phases), secrets,
                )
                records.append(record)
                if result is not None:
                    results.append(result)
                if not record.skipped:
                    rerun_phases.add(phase_name)
                if failed:
                    if failed_phase is None:
                        failed_phase = phase_name
                        interrupted = was_interrupted
                    break

            all_passed = failed_phase is None and len(records) == len(self.required_phases)
            if interrupted:
                status = "interrupted"
            else:
                status = "complete" if (all_passed and set(self.required_phases) == set(CONTRACT_PHASES)) else (
                    "partial_complete" if all_passed else "validation_failed"
                )
            if status == "complete":
                status, all_passed, interrupted, failed_phase = self._publish_complete(secrets, records)
        finally:
            for phase_name in self.required_phases:
                discard_phase_staging(self.project, self.run_id, phase_name)
            release_run_api_semaphore(self.project, self.run_id)

        append_event(self.logs_dir, {
            "event": "run_end", "run_id": self.run_id,
            "status": status, "failed_phase": failed_phase,
        }, secret_values=secrets)
        return OrchestrationResult(
            status=status, passed=all_passed,
            exit_code=0 if all_passed else (130 if interrupted else 1),
            run_id=self.run_id, failed_phase=failed_phase,
            records=records, results=results,
        )
