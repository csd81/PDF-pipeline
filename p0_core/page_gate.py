"""Shared per-page validator/QA contracts and document-level page gate policy.

Every expected page must have exactly one persisted report whose validator and
QA both pass. Missing, duplicate, unexpected, failed or unevaluated pages block
the entire phase regardless of document-wide averages.
"""
from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from p0_core.artifact_contract import _atomic_write_json
from p0_core.gates import report_passed

PAGE_REPORT_VERSION = 1


@dataclass
class PageReport:
    phase: str
    page: int
    validator: dict[str, Any] = field(default_factory=dict)
    qa: dict[str, Any] = field(default_factory=dict)
    passed: bool = False
    measurements: dict[str, Any] = field(default_factory=dict)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    recorded_at: str = ""

    @classmethod
    def evaluate(
        cls,
        phase: str,
        page: int,
        validator: Any,
        qa: Any,
        *,
        measurements: Mapping[str, Any] | None = None,
        diagnostics: Iterable[Any] = (),
    ) -> "PageReport":
        validator_dict = _report_dict(validator)
        qa_dict = _report_dict(qa)
        passed = bool(report_passed(validator) and report_passed(qa))
        return cls(
            phase=str(phase),
            page=int(page),
            validator=validator_dict,
            qa=qa_dict,
            passed=passed,
            measurements=dict(measurements or {}),
            diagnostics=[dict(d) if isinstance(d, Mapping) else {"detail": d} for d in diagnostics],
            recorded_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": PAGE_REPORT_VERSION,
            "phase": self.phase,
            "page": self.page,
            "status": "passed" if self.passed else "failed",
            "passed": self.passed,
            "validator": dict(self.validator),
            "qa": dict(self.qa),
            "measurements": dict(self.measurements),
            "diagnostics": list(self.diagnostics),
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PageReport":
        validator = dict(data.get("validator") or {})
        qa = dict(data.get("qa") or {})
        version = data.get("version")
        version_ok = version is None or version == PAGE_REPORT_VERSION
        passed = bool(
            version_ok
            and data.get("passed") is True
            and report_passed(validator)
            and report_passed(qa)
        )
        return cls(
            phase=str(data.get("phase") or ""),
            page=int(data.get("page") or 0),
            validator=validator,
            qa=qa,
            passed=passed,
            measurements=dict(data.get("measurements") or {}),
            diagnostics=list(data.get("diagnostics") or []),
            recorded_at=str(data.get("recorded_at") or ""),
        )


def _report_dict(report: Any) -> dict[str, Any]:
    if report is None:
        return {"status": "not_evaluated", "passed": False}
    if isinstance(report, Mapping):
        return dict(report)
    if isinstance(report, bool):
        # Boolean-only reports fail closed: never synthesize an explicit status.
        return {"passed": report}
    if hasattr(report, "to_dict") and callable(report.to_dict):
        try:
            converted = report.to_dict()
        except Exception:
            converted = None
        if isinstance(converted, Mapping):
            return dict(converted)
    data: dict[str, Any] = {}
    for name in ("status", "passed", "issues", "diagnostics", "measurements"):
        if hasattr(report, name):
            value = getattr(report, name)
            if value is not None:
                data[name] = value
    return data


def page_report_passed(report: Any) -> bool:
    if isinstance(report, PageReport):
        return bool(
            report.passed
            and report_passed(report.validator)
            and report_passed(report.qa)
        )
    if isinstance(report, Mapping):
        return bool(
            report.get("passed") is True
            and report_passed(report.get("validator"))
            and report_passed(report.get("qa"))
        )
    return False


def document_page_gate(
    phase: str,
    reports: Iterable[PageReport | Mapping[str, Any]],
    expected_pages: Sequence[int],
) -> dict[str, Any]:
    """Enforce exact per-page coverage and hard-pass results for one document."""
    expected = [int(p) for p in expected_pages]
    issues: list[dict[str, Any]] = []
    if not expected:
        issues.append({"code": "no_expected_pages", "message": "Expected page list is empty"})
    entries: dict[int, Any] = {}
    for raw in reports:
        try:
            report = raw if isinstance(raw, PageReport) else PageReport.from_dict(raw)
            page_no = int(report.page)
        except (TypeError, ValueError, AttributeError) as exc:
            issues.append({
                "code": "invalid_page_report",
                "message": f"Malformed page report: {type(exc).__name__}",
            })
            continue
        if report.phase != phase:
            issues.append({
                "code": "page_phase_mismatch",
                "page": report.page,
                "message": f"Page report phase {report.phase!r} != {phase!r}",
            })
        if page_no in entries:
            issues.append({"code": "duplicate_page_report", "page": page_no,
                           "message": f"Duplicate report for page {page_no}"})
        entries[page_no] = report
    for page_no in expected:
        report = entries.get(page_no)
        if report is None:
            issues.append({"code": "missing_page_report", "page": page_no,
                           "message": f"Page {page_no} has no validator/QA report"})
            continue
        if not report_passed(report.validator):
            issues.append({"code": "page_validator_failed", "page": page_no,
                           "message": f"Page {page_no} structural validation failed"})
        if not report_passed(report.qa):
            issues.append({"code": "page_qa_failed", "page": page_no,
                           "message": f"Page {page_no} QA failed"})
        if not page_report_passed(report):
            issues.append({"code": "page_gate_failed", "page": page_no,
                           "message": f"Page {page_no} did not pass both gates"})
    for page_no in sorted(set(entries) - set(expected)):
        issues.append({"code": "unexpected_page_report", "page": page_no,
                       "message": f"Unexpected page report for page {page_no}"})
    failed = sorted({int(i["page"]) for i in issues if isinstance(i.get("page"), int)})
    passed = not issues
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "issues": issues,
        "page_count": len(expected),
        "failed_pages": failed,
        "pages": {str(page): entries[page].to_dict() for page in sorted(entries)},
    }


def segment_page_reports(
    phase: str,
    segments: Sequence[Mapping[str, Any]],
    expected_pages: Sequence[int],
    validator_report: Mapping[str, Any],
    qa_report: Mapping[str, Any],
) -> list[PageReport]:
    """Build per-page reports from segment-level validator/QA reports."""
    by_page: dict[int, set[str]] = {int(p): set() for p in expected_pages}
    for seg in segments:
        try:
            page_no = int(seg.get("page") or 0)
        except (TypeError, ValueError):
            page_no = 0
        by_page.setdefault(page_no, set()).add(str(seg.get("segment_id") or ""))

    def _page_report_section(report: Mapping[str, Any], ids: set[str]) -> dict[str, Any]:
        all_issues = [i for i in report.get("issues") or [] if isinstance(i, Mapping)]
        scoped = [dict(i) for i in all_issues if (i.get("id") is None) or str(i.get("id")) in ids]
        passed = bool(report.get("passed")) and not scoped
        return {"status": "passed" if passed else "failed", "passed": passed, "issues": scoped}

    reports: list[PageReport] = []
    for page_no in sorted(by_page):
        ids = by_page[page_no]
        reports.append(PageReport.evaluate(
            phase, page_no,
            _page_report_section(validator_report, ids),
            _page_report_section(qa_report, ids),
        ))
    return reports


def merge_page_gate(report: Mapping[str, Any], page_gate: Mapping[str, Any]) -> dict[str, Any]:
    """Fold a document page-gate summary into a phase validator report.

    A failed per-page gate always fails the merged report regardless of the
    document-level result.
    """
    merged = dict(report)
    issues = list(merged.get("issues") or [])
    if not page_gate.get("passed"):
        issues.extend(list(page_gate.get("issues") or []) or [{"code": "page_gate_failed"}])
        merged["status"] = "failed"
        merged["passed"] = False
    merged["issues"] = issues
    if page_gate.get("passed") and merged.get("status") == "passed" and merged.get("passed") is True:
        merged["passed"] = True
    return merged


def write_page_reports(
    reports_dir: Path | str,
    phase: str,
    reports: Iterable[PageReport],
    *,
    expected_pages: Sequence[int],
) -> tuple[Path, dict[str, Any]]:
    """Persist individual page reports and the document page-gate summary."""
    root = Path(reports_dir)
    root.mkdir(parents=True, exist_ok=True)
    report_list = sorted(list(reports), key=lambda r: r.page)
    for report in report_list:
        _atomic_write_json(root / f"page_{report.page:03d}.json", report.to_dict())
    summary = document_page_gate(phase, report_list, expected_pages)
    summary_path = root / "page_gate.json"
    _atomic_write_json(summary_path, summary)
    return summary_path, summary


def apply_page_gate(
    staged_dir: Path | str,
    phase: str,
    reports: Iterable[PageReport],
    expected_pages: Sequence[int],
    validator_report: Mapping[str, Any],
    outputs: dict[str, Any],
) -> dict[str, Any]:
    """Write page reports, fold their gate into the validator report and register the output."""
    page_gate_path, page_gate = write_page_reports(
        Path(staged_dir) / "pages", phase, reports, expected_pages=expected_pages,
    )
    outputs["page_gate"] = page_gate_path
    return merge_page_gate(validator_report, page_gate)


def apply_segment_page_gate(
    staged_dir: Path | str,
    phase: str,
    segments: Sequence[Mapping[str, Any]],
    validator_report: Mapping[str, Any],
    qa_report: Mapping[str, Any],
    outputs: dict[str, Any],
) -> dict[str, Any]:
    """Build per-page segment reports, merge page gate and register output."""
    expected_pages = sorted({
        int(seg.get("page") or 0) for seg in segments if int(seg.get("page") or 0) > 0
    }) or [1]
    reports = segment_page_reports(phase, segments, expected_pages, validator_report, qa_report)
    return apply_page_gate(staged_dir, phase, reports, expected_pages, validator_report, outputs)
