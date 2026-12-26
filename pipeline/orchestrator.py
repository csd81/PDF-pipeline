"""Linear 3-stage orchestrator backed by canonical ``project/state.json``."""
from __future__ import annotations

import importlib
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.execution import release_run_api_semaphore
from core.progress import ProgressCallback, notify_progress
from core.redaction import collect_secret_values, redact_text
from core.run_log import append_event
from pipeline import publication
from pipeline.state import (
    CONTRACT_PHASES, PHASE_SPECS, PhaseRequest, PhaseResult, discard_phase_staging,
    load_state, mark_phase_failed, phase_ancestors, phase_config_fingerprint,
    report_passed, resolve_resource_limits, state_entry_usable, state_path,
    validate_phase_config, validate_request_inputs,
)

__all__ = [
    "CONTRACT_PHASES", "OrchestrationResult", "PhaseOrchestrator", "PhaseRunRecord",
    "default_phase_registry", "resolve_phase",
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
            "status": self.status, "passed": self.passed, "exit_code": self.exit_code,
            "run_id": self.run_id, "failed_phase": self.failed_phase,
            "records": [
                {
                    "phase": r.phase, "status": r.status, "passed": r.passed,
                    "skipped": r.skipped, "duration_s": round(r.duration_s, 4),
                    "issues": r.issues,
                }
                for r in self.records
            ],
        }


def resolve_phase(phase_name: str) -> Any:
    if phase_name not in PHASE_SPECS:
        raise ValueError(f"Unknown phase: {phase_name!r}")
    try:
        module = importlib.import_module(f"{phase_name}.phase")
    except ModuleNotFoundError:
        module = importlib.import_module(phase_name)
    candidate = getattr(module, "phase", None)
    if candidate is None or not hasattr(candidate, "run"):
        raise ValueError(f"{phase_name} exposes no runnable `phase` object")
    return candidate


def restore_source_config(project: Path | str, config: dict[str, Any]) -> None:
    if config.get("source_document") and config.get("source_pdf"):
        return
    from pipeline.workspaces import manifest_source_paths, workspace_source_paths

    root = Path(project)
    source_paths = manifest_source_paths(root) or workspace_source_paths(root)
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


def default_phase_registry() -> dict[str, Any]:
    return {name: resolve_phase(name) for name in CONTRACT_PHASES}


def _registry_for(required_phases: tuple[str, ...], phases: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        name: (phases[name] if phases is not None and name in phases else resolve_phase(name))
        for name in required_phases
    }


class PhaseOrchestrator:
    def __init__(
        self, project: Path | str, phases: Mapping[str, Any] | None = None, *,
        required_phases: Sequence[str] | None = None, config: Mapping[str, Any] | None = None,
        resume: bool = False, run_id: str | None = None,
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

    def _effective_config(self, _phase_name: str) -> dict[str, Any]:
        return {**self.config, "run_id": self.run_id, "state_path": str(state_path(self.project))}

    def _emit_progress(self, message: str) -> None:
        notify_progress(self.progress_callback, message)

    def _record_failure(self, phase_name: str, reason: str) -> None:
        mark_phase_failed(
            self.project, phase_name, reason,
            config={**self._effective_config(phase_name), "run_id": self.run_id},
        )
        discard_phase_staging(self.project, self.run_id, phase_name)

    def _can_resume(self, phase_name: str) -> PhaseResult | None:
        entry = load_state(self.project).get(phase_name)
        if not isinstance(entry, Mapping) or entry.get("passed") is not True:
            return None
        expected_fp = phase_config_fingerprint(phase_name, self._effective_config(phase_name))
        if entry.get("fingerprint") != expected_fp or not state_entry_usable(self.project, entry):
            return None
        artifacts = self.project / "project" / "artifacts" / phase_name
        return PhaseResult(phase_name, True, {"phase": phase_name, "outputs": entry.get("outputs", {})}, {
            "phase": phase_name, "passed": True, "status": "passed",
            "validator": entry.get("validator"), "qa": entry.get("qa"),
        }, str(artifacts), {"resumed": True})

    def _redacted_issues(self, issues: Any, secrets: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for issue in issues or []:
            if not isinstance(issue, Mapping):
                out.append({"code": str(issue)})
                continue
            entry = dict(issue)
            for key in ("message", "token"):
                if key in entry:
                    entry[key] = redact_text(str(entry[key]), secrets)
            out.append(entry)
        return out

    def _phase_outcome(self, phase_name: str, result: Any, secrets: list[str]) -> tuple[bool, list[dict[str, Any]]]:
        entry = load_state(self.project).get(phase_name)
        state_ok = isinstance(entry, Mapping) and entry.get("passed") is True and state_entry_usable(self.project, entry)
        validator = entry.get("validator") if isinstance(entry, Mapping) else None
        qa = entry.get("qa") if isinstance(entry, Mapping) else None
        passed = bool(
            isinstance(result, PhaseResult) and result.passed is True
            and state_ok and report_passed(validator) and report_passed(qa)
        )
        if passed:
            return True, []
        if not isinstance(result, PhaseResult):
            self._record_failure(phase_name, "phase returned invalid result")
            return False, [{"code": "invalid_phase_result"}]
        failure_issues = self._redacted_issues(validator.get("issues") if isinstance(validator, Mapping) else [], secrets)
        failure_issues.extend(self._redacted_issues(qa.get("issues") if isinstance(qa, Mapping) else [], secrets))
        if not failure_issues:
            failure_issues.append({"code": "gate_barrier_failed"})
        if not state_ok and (not isinstance(entry, Mapping) or entry.get("passed") is True):
            self._record_failure(phase_name, "phase did not commit passing state")
        return False, failure_issues

    def _call_phase(self, phase_name: str, request: PhaseRequest, secrets: list[str], t0: float,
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
        except Exception as exc:  # noqa: BLE001
            safe_message = redact_text(f"{type(exc).__name__}: {exc}", secrets)
            self._record_failure(phase_name, safe_message)
            append_event(self.logs_dir, {
                "event": "phase_error", "run_id": self.run_id,
                "phase": phase_name, "error": safe_message,
            }, secret_values=secrets)
            return None, PhaseRunRecord(
                phase_name, "failed", False, duration_s=time.monotonic() - t0,
                issues=[{"code": "phase_exception", "message": safe_message}],
            ), "exception"

    def _run_one_phase(self, phase_name: str, rerun_phases: set[str], secrets: list[str],
                       ) -> tuple[str, PhaseRunRecord, PhaseResult | None, bool, bool]:
        t0 = time.monotonic()
        ancestors = phase_ancestors(phase_name)
        deps_current = not any(dep in rerun_phases for dep in ancestors)
        if self.resume:
            stale = sorted(dep for dep in ancestors if dep not in rerun_phases and self._can_resume(dep) is None)
            if stale:
                issues = [{"code": "stale_upstream_artifacts", "phase": dep} for dep in stale]
                self._emit_progress(f"{phase_name}: cannot resume — stale upstream artifacts: {', '.join(stale)}")
                self._record_failure(phase_name, f"stale upstream artifacts: {stale}")
                return phase_name, PhaseRunRecord(
                    phase_name, "failed", False, duration_s=time.monotonic() - t0, issues=issues,
                ), None, True, False
            if deps_current:
                resumed = self._can_resume(phase_name)
                if resumed is not None:
                    self._emit_progress(f"{phase_name}: reusing cached artifacts (resume)")
                    return phase_name, PhaseRunRecord(phase_name, "skipped", True, skipped=True), resumed, False, False

        phase_cfg = self._effective_config(phase_name)
        self._emit_progress(f"{phase_name}: starting")
        request = PhaseRequest(phase=phase_name, project=self.project, config=phase_cfg, progress=self.progress_callback)
        preflight_issues = list(validate_request_inputs(request).get("issues") or [])
        preflight_issues.extend(validate_phase_config(phase_name, phase_cfg))
        if preflight_issues:
            self._emit_progress(f"{phase_name}: preflight configuration failed")
            self._record_failure(phase_name, f"preflight failed: {preflight_issues}")
            return phase_name, PhaseRunRecord(
                phase_name, "failed", False, duration_s=time.monotonic() - t0, issues=preflight_issues,
            ), None, True, False

        result, failure_record, kind = self._call_phase(phase_name, request, secrets, t0)
        if kind != "ok":
            self._emit_progress(f"{phase_name}: {kind}")
            return phase_name, failure_record, None, True, kind == "interrupted"  # type: ignore[return-value]

        passed, failure_issues = self._phase_outcome(phase_name, result, secrets)
        dur = time.monotonic() - t0
        append_event(self.logs_dir, {
            "event": "phase_end", "run_id": self.run_id, "phase": phase_name,
            "passed": passed, "duration_s": round(dur, 4),
        }, secret_values=secrets)
        if not passed:
            codes = ", ".join(str(i.get("code") or "issue") for i in failure_issues if isinstance(i, Mapping))
            self._emit_progress(f"{phase_name}: failed in {dur:.1f}s" + (f" ({codes})" if codes else ""))
            return phase_name, PhaseRunRecord(
                phase_name, "failed", False, duration_s=dur, issues=failure_issues,
            ), None, True, False
        self._emit_progress(f"{phase_name}: passed in {dur:.1f}s")
        return phase_name, PhaseRunRecord(phase_name, "passed", True, duration_s=dur), result, False, False

    def _publish_complete(self, secrets: list[str], records: list[PhaseRunRecord],
                          ) -> tuple[str, bool, bool, str | None]:
        try:
            published = publication.publish_project(self.project, self.config, run_id=self.run_id)
        except KeyboardInterrupt:
            publication.discard_publication_staging(self.project)
            return "interrupted", False, True, "publication"
        except Exception as exc:  # noqa: BLE001
            publication.discard_publication_staging(self.project)
            safe_message = redact_text(f"{type(exc).__name__}: {exc}", secrets)
            records.append(PhaseRunRecord("publication", "failed", False, issues=[
                {"code": "publication_exception", "message": safe_message},
            ]))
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
        return "complete", True, False, None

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
            status = "interrupted" if interrupted else (
                "complete" if (all_passed and set(self.required_phases) == set(CONTRACT_PHASES)) else (
                    "partial_complete" if all_passed else "validation_failed"
                )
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
            run_id=self.run_id, failed_phase=failed_phase, records=records, results=results,
        )
