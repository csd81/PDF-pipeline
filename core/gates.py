"""Hard-gate manifest and report contracts for independent phases.

Only an explicit ``status: "passed"`` validator report and QA report allow a
phase to succeed. Missing, failed, error, incomplete, needs_review,
not_evaluated, ambiguous, conflicting or boolean-only reports are all hard
failures.
"""
from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from enum import Enum
from pathlib import Path
from typing import Any

from core.concurrency import locked_path
from core.redaction import redact_structure, redact_text

GATE_MANIFEST_VERSION = 1
_PASSING_STATUS = "passed"
_MISSING = object()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Enum):
        return _plain(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _as_report_dict(report: Any) -> dict[str, Any]:
    if report is None:
        return {}
    if isinstance(report, Mapping):
        return _plain(dict(report))
    if isinstance(report, bool):
        # A boolean alone carries no explicit status and must fail closed.
        return {"passed": report}
    if dataclasses.is_dataclass(report) and not isinstance(report, type):
        return _plain(dataclasses.asdict(report))
    data: dict[str, Any] = {}
    status = getattr(report, "status", _MISSING)
    if status is not _MISSING and status is not None:
        data["status"] = _plain(status)
    passed = getattr(report, "passed", _MISSING)
    if passed is not _MISSING and passed is not None:
        data["passed"] = _plain(passed)
    return data


def _status_is_passing(status: Any) -> bool:
    return isinstance(status, str) and status.strip().casefold() == _PASSING_STATUS


_EVALUATOR_PASSING_STATUSES = frozenset(
    {"", "passed", "pass", "ok", "completed", "complete", "success"}
)


def evaluator_verdict_failure(raw: Any) -> str | None:
    """Validate an evaluator verdict strictly; return failure kind or None.

    ``passed``, when supplied with a non-null value, must be a real Boolean.
    ``status``, when supplied, must be a string in the passing set. Returns
    ``"invalid"`` for malformed verdict fields and ``"failed"`` for an explicit
    rejection or non-passing status.
    """
    if not isinstance(raw, Mapping):
        return None
    passed_value = raw.get("passed")
    if passed_value is not None:
        if not isinstance(passed_value, bool):
            return "invalid"
        if passed_value is False:
            return "failed"
    status_value = raw.get("status")
    if status_value is not None:
        if not isinstance(status_value, str):
            return "invalid"
        if status_value.strip().casefold() not in _EVALUATOR_PASSING_STATUSES:
            return "failed"
    return None


def report_passed(report: Any) -> bool:
    """Strictly evaluate a validator/QA report against the hard-gate policy.

    A report passes only when its explicit ``status`` is exactly ``passed``
    (case-insensitive, surrounding whitespace ignored). ``pass``, ``ok`` and
    every other value fail. When a ``passed`` field is present it must be
    literally ``True``; conflicting status/passed pairs and boolean ``True``
    without an explicit status fail closed.
    """
    if report is None:
        return False
    if isinstance(report, bool):
        return False
    if isinstance(report, Mapping):
        if not _status_is_passing(report.get("status")):
            return False
        if "passed" in report:
            return report.get("passed") is True
        return True
    try:
        status = getattr(report, "status", _MISSING)
        if not _status_is_passing(status):
            return False
        if hasattr(report, "passed"):
            return getattr(report, "passed") is True
        return True
    except Exception:
        return False


class QAReport(dict):
    """Mapping-compatible report wrapper with strict computed ``passed``."""

    def __init__(
        self,
        data: Any = None,
        *,
        status: Any = _MISSING,
        passed: Any = _MISSING,
        **extra: Any,
    ) -> None:
        if isinstance(data, QAReport):
            base = dict(data)
        elif data is None:
            base = {}
        elif isinstance(data, Mapping):
            base = dict(data)
        else:
            base = _as_report_dict(data)
        base.update(extra)
        if status is not _MISSING:
            base["status"] = status
        if passed is not _MISSING:
            base["passed"] = passed
        super().__init__(_plain(base))

    @classmethod
    def from_value(cls, value: Any) -> "QAReport":
        return value if isinstance(value, cls) else cls(value)

    @property
    def status(self) -> Any:
        return self.get("status")

    @property
    def passed(self) -> bool:
        return report_passed(self)

    @property
    def issues(self) -> list[Any]:
        issues = self.get("issues")
        return list(issues) if isinstance(issues, (list, tuple)) else []

    @property
    def measurements(self) -> dict[str, Any]:
        measurements = self.get("measurements")
        return dict(measurements) if isinstance(measurements, Mapping) else {}

    def to_dict(self) -> dict[str, Any]:
        return _plain(dict(self))


def gate_manifest_path(paths: Any) -> Path:
    """Resolve the location of the pipeline gate manifest from paths/context."""
    logs_dir = getattr(paths, "logs_dir", None)
    if logs_dir is not None:
        return Path(logs_dir) / "gate_manifest.json"
    layout_dir = getattr(paths, "layout_dir", None)
    if layout_dir is not None:
        return Path(layout_dir) / "gate_manifest.json"
    project = getattr(paths, "project", None)
    if project is not None:
        return Path(project) / "project" / "logs" / "gate_manifest.json"
    raise ValueError("Cannot resolve gate manifest path: missing paths.logs_dir/project")


class GateManifest:
    """Persistent record of validator and QA gate results for every phase."""

    def __init__(self, path: Path | str, phases: Mapping[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.phases: dict[str, dict[str, Any]] = {}
        if phases:
            for name, entry in phases.items():
                if isinstance(entry, Mapping):
                    self.phases[str(name)] = _plain(dict(entry))

    @classmethod
    def load(cls, path: Path | str) -> "GateManifest":
        target = Path(path)
        if not target.is_file():
            return cls(target)
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls(target)
        if not isinstance(data, dict) or data.get("version") != GATE_MANIFEST_VERSION:
            return cls(target)
        phases = data.get("phases")
        return cls(target, phases if isinstance(phases, dict) else {})

    def _merge_latest_locked(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict) or data.get("version") != GATE_MANIFEST_VERSION:
            return
        phases = data.get("phases")
        if not isinstance(phases, dict):
            return
        merged = dict(self.phases)
        for name, entry in phases.items():
            if isinstance(entry, Mapping):
                merged[str(name)] = _plain(dict(entry))
        self.phases.clear()
        self.phases.update(merged)

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": GATE_MANIFEST_VERSION,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "phases": _plain(self.phases),
        }
        data = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        token = f"{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}"
        tmp = self.path.with_name(f".{self.path.name}.tmp-{token}")
        try:
            with tmp.open("wb") as stream:
                stream.write(data)
                stream.flush()
                if not os.environ.get("PYTEST_CURRENT_TEST"):
                    os.fsync(stream.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    def save(self) -> None:
        with locked_path(self.path):
            self._save_locked()

    def _record_entry(self, phase: str, entry: dict[str, Any]) -> None:
        with locked_path(self.path):
            self._merge_latest_locked()
            self.phases[str(phase)] = entry
            self._save_locked()

    def record(
        self,
        phase: str,
        validator: Any,
        qa: Any,
        *,
        detail: Mapping[str, Any] | None = None,
        secret_values: list[str] | tuple[str, ...] = (),
    ) -> bool:
        validator_entry = redact_structure(_as_report_dict(validator), secret_values)
        qa_entry = redact_structure(_as_report_dict(qa), secret_values)
        passed = report_passed(validator) and report_passed(qa)
        entry: dict[str, Any] = {
            "status": "passed" if passed else "failed",
            "passed": passed,
            "validator": validator_entry,
            "qa": qa_entry,
            "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if detail:
            entry["detail"] = redact_structure(_plain(dict(detail)), secret_values)
        self._record_entry(phase, entry)
        return passed

    def record_report(
        self, report: GateReport, *, secret_values: list[str] | tuple[str, ...] = (),
    ) -> bool:
        validator_entry = redact_structure(_as_report_dict(getattr(report, "validator", {})), secret_values)
        qa_entry = redact_structure(_as_report_dict(getattr(report, "qa", {})), secret_values)
        passed = bool(
            report_passed(validator_entry)
            and report_passed(qa_entry)
            and getattr(report, "passed", False) is True
        )
        entry = {
            "status": "passed" if passed else "failed",
            "passed": passed,
            "validator": validator_entry,
            "qa": qa_entry,
            "recorded_at": str(getattr(report, "recorded_at", "") or "")
            or time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._record_entry(str(getattr(report, "phase", "")), entry)
        return passed

    def fail(self, phase: str, reason: str, *, detail: Mapping[str, Any] | None = None,
             secret_values: list[str] | tuple[str, ...] = ()) -> None:
        entry: dict[str, Any] = {
            "status": "failed",
            "passed": False,
            "validator": {"status": "failed", "passed": False,
                          "reason": redact_text(reason, secret_values)},
            "qa": {"status": "not_evaluated", "passed": False},
            "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if detail:
            entry["detail"] = redact_structure(_plain(dict(detail)), secret_values)
        self._record_entry(phase, entry)

    def phase_passed(self, phase: str) -> bool:
        entry = self.phases.get(str(phase))
        return bool(
            isinstance(entry, Mapping)
            and report_passed(entry)
            and report_passed(entry.get("validator"))
            and report_passed(entry.get("qa"))
        )

    def all_passed(self, phases: Iterable[str] | None = None) -> bool:
        expected = list(phases) if phases is not None else list(self.phases)
        return bool(expected) and all(self.phase_passed(phase) for phase in expected)

    def failed_phases(self, phases: Iterable[str] | None = None) -> list[str]:
        expected = list(phases) if phases is not None else list(self.phases)
        return [phase for phase in expected if not self.phase_passed(phase)]


@dataclasses.dataclass(frozen=True)
class GateReport:
    """Frozen structural validator and QA outcome for one phase."""

    phase: str
    validator: QAReport = dataclasses.field(default_factory=QAReport)
    qa: QAReport = dataclasses.field(default_factory=QAReport)
    recorded_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "phase", str(self.phase))
        if not isinstance(self.validator, QAReport):
            object.__setattr__(self, "validator", QAReport(self.validator))
        if not isinstance(self.qa, QAReport):
            object.__setattr__(self, "qa", QAReport(self.qa))
        object.__setattr__(self, "recorded_at", str(self.recorded_at or ""))

    @property
    def passed(self) -> bool:
        return bool(report_passed(self.validator) and report_passed(self.qa))

    @property
    def status(self) -> str:
        return "passed" if self.passed else "failed"

    @classmethod
    def from_reports(cls, phase: str, validator: Any, qa: Any) -> "GateReport":
        return cls(
            phase=str(phase),
            validator=QAReport.from_value(validator),
            qa=QAReport.from_value(qa),
            recorded_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "status": self.status,
            "passed": self.passed,
            "validator": dict(self.validator),
            "qa": dict(self.qa),
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GateReport":
        validator = QAReport.from_value(data.get("validator") or {})
        qa = QAReport.from_value(data.get("qa") or {})
        return cls(
            phase=str(data.get("phase") or ""),
            validator=validator,
            qa=qa,
            recorded_at=str(data.get("recorded_at") or ""),
        )
