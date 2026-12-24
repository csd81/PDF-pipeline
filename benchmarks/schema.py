"""SSOT schema and strict JSONL validator for QA benchmark datasets."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from p0_core.quality.models import Category, Decision, Detector, Severity

VALID_BUCKETS = frozenset({
    "gold_clean",
    "semantic_defects",
    "math_structure",
    "terminology_hu",
    "repair_traps",
})

VALID_REQUIRED_DETECTORS = frozenset({"deterministic", "semantic", "any"})

DETERMINISTIC_DETECTORS = frozenset({
    Detector.DETERMINISTIC_RULE.value,
    Detector.MORPHOLOGICAL_VALIDATOR.value,
})


class CoarseDecision(str, Enum):
    """Three-way routing projection for confusion-matrix reporting."""

    ACCEPT = "accept"
    REPAIR = "repair"
    REVIEW = "review"


def to_coarse_decision(decision: Decision | str) -> CoarseDecision:
    """Project fine-grained QualityPolicy Decision into Accept / Repair / Review."""
    value = decision.value if isinstance(decision, Decision) else str(decision).strip().lower()
    if value in {"pass", "accept"}:
        return CoarseDecision.ACCEPT
    if value in {"repair", "rework"}:
        return CoarseDecision.REPAIR
    if value in {"manual_review", "reject", "review"}:
        return CoarseDecision.REVIEW
    raise ValueError(f"Unsupported decision value: {decision!r}")


@dataclass(frozen=True, slots=True)
class ExpectedDefect:
    """Ground-truth defect expected on a benchmark case."""

    category: Category
    severity: Severity
    subtype: str = ""
    span_hu: str = ""
    required_detector: str = "any"

    def __post_init__(self) -> None:
        if self.required_detector not in VALID_REQUIRED_DETECTORS:
            raise ValueError(
                f"required_detector must be one of {sorted(VALID_REQUIRED_DETECTORS)}; "
                f"got {self.required_detector!r}"
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExpectedDefect:
        return cls(
            category=Category(str(raw["category"]).strip().lower()),
            severity=Severity(str(raw["severity"]).strip().lower()),
            subtype=str(raw.get("subtype") or "").strip(),
            span_hu=str(raw.get("span_hu") or "").strip(),
            required_detector=str(raw.get("required_detector") or "any").strip().lower(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category.value,
            "severity": self.severity.value,
            "subtype": self.subtype,
            "span_hu": self.span_hu,
            "required_detector": self.required_detector,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Immutable ground-truth evaluation case."""

    id: str
    bucket: str
    domain: str
    source_en: str
    target_hu: str
    expected_decision: CoarseDecision
    expected_defects: tuple[ExpectedDefect, ...] = ()
    context_prev_en: str = ""
    context_prev_hu: str = ""
    acceptable_repairs_hu: tuple[str, ...] = ()
    forbidden_regressions: tuple[str, ...] = ()
    register: str = "academic"
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("BenchmarkCase.id must be non-empty.")
        if self.bucket not in VALID_BUCKETS:
            raise ValueError(
                f"Case {self.id}: bucket must be one of {sorted(VALID_BUCKETS)}; got {self.bucket!r}"
            )
        if not self.source_en.strip() or not self.target_hu.strip():
            raise ValueError(f"Case {self.id}: source_en and target_hu must be non-empty.")
        if bool(self.context_prev_en.strip()) != bool(self.context_prev_hu.strip()):
            raise ValueError(
                f"Case {self.id}: context_prev_en and context_prev_hu must both be set or both empty."
            )
        if self.expected_decision is CoarseDecision.ACCEPT and self.expected_defects:
            raise ValueError(
                f"Case {self.id}: expected_decision='accept' cannot have expected_defects."
            )
        if self.expected_decision is not CoarseDecision.ACCEPT and not self.expected_defects:
            raise ValueError(
                f"Case {self.id}: expected_decision={self.expected_decision.value!r} "
                "must declare at least one expected_defect."
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BenchmarkCase:
        defects = tuple(ExpectedDefect.from_dict(d) for d in raw.get("expected_defects") or ())
        return cls(
            id=str(raw["id"]).strip(),
            bucket=str(raw["bucket"]).strip().lower(),
            domain=str(raw.get("domain") or "ml").strip().lower(),
            source_en=str(raw["source_en"]),
            target_hu=str(raw["target_hu"]),
            expected_decision=to_coarse_decision(str(raw["expected_decision"])),
            expected_defects=defects,
            context_prev_en=str(raw.get("context_prev_en") or ""),
            context_prev_hu=str(raw.get("context_prev_hu") or ""),
            acceptable_repairs_hu=tuple(str(x) for x in (raw.get("acceptable_repairs_hu") or ())),
            forbidden_regressions=tuple(str(x) for x in (raw.get("forbidden_regressions") or ())),
            register=str(raw.get("register") or "academic").strip().lower(),
            notes=str(raw.get("notes") or "").strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "bucket": self.bucket,
            "domain": self.domain,
            "source_en": self.source_en,
            "target_hu": self.target_hu,
            "context_prev_en": self.context_prev_en,
            "context_prev_hu": self.context_prev_hu,
            "expected_decision": self.expected_decision.value,
            "expected_defects": [d.to_dict() for d in self.expected_defects],
            "acceptable_repairs_hu": list(self.acceptable_repairs_hu),
            "forbidden_regressions": list(self.forbidden_regressions),
            "register": self.register,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class RecordedIssue:
    """JSON-serializable snapshot of a QualityIssue/MergedQualityIssue."""

    segment_id: str
    category: str
    subtype: str
    severity: str
    detector: str
    source_span: str
    target_span: str
    explanation: str
    rule_id: str | None = None
    is_hard_gate: bool = False
    is_repairable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RecordedIssue:
        return cls(
            segment_id=str(raw["segment_id"]),
            category=str(raw["category"]),
            subtype=str(raw.get("subtype") or ""),
            severity=str(raw["severity"]),
            detector=str(raw["detector"]),
            source_span=str(raw.get("source_span") or ""),
            target_span=str(raw.get("target_span") or ""),
            explanation=str(raw.get("explanation") or ""),
            rule_id=raw.get("rule_id"),
            is_hard_gate=bool(raw.get("is_hard_gate", False)),
            is_repairable=bool(raw.get("is_repairable", True)),
        )


@dataclass(frozen=True, slots=True)
class RepairOutcome:
    """Outcome of running a targeted repair on a flagged case."""

    status: str  # "fixed_cleanly" | "regressed" | "unchanged" | "skipped"
    repaired_hu: str = ""
    new_issue_count: int = 0
    missing_forbidden_tokens: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "repaired_hu": self.repaired_hu,
            "new_issue_count": self.new_issue_count,
            "missing_forbidden_tokens": list(self.missing_forbidden_tokens),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RepairOutcome:
        return cls(
            status=str(raw["status"]),
            repaired_hu=str(raw.get("repaired_hu") or ""),
            new_issue_count=int(raw.get("new_issue_count", 0)),
            missing_forbidden_tokens=tuple(raw.get("missing_forbidden_tokens") or ()),
        )


@dataclass(frozen=True, slots=True)
class CaseRunResult:
    """Single benchmark case execution result."""

    case_id: str
    bucket: str
    source_word_count: int
    expected_decision: str
    actual_decision: str
    actual_coarse_decision: str
    mqm_per_1000: float
    total_penalty: int
    expected_defects: tuple[dict[str, Any], ...]
    actual_issues: tuple[RecordedIssue, ...]
    repair_outcome: RepairOutcome | None = None
    from_cache: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "bucket": self.bucket,
            "source_word_count": self.source_word_count,
            "expected_decision": self.expected_decision,
            "actual_decision": self.actual_decision,
            "actual_coarse_decision": self.actual_coarse_decision,
            "mqm_per_1000": self.mqm_per_1000,
            "total_penalty": self.total_penalty,
            "expected_defects": list(self.expected_defects),
            "actual_issues": [i.to_dict() for i in self.actual_issues],
            "repair_outcome": self.repair_outcome.to_dict() if self.repair_outcome else None,
            "from_cache": self.from_cache,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CaseRunResult:
        repair_raw = raw.get("repair_outcome")
        return cls(
            case_id=str(raw["case_id"]),
            bucket=str(raw["bucket"]),
            source_word_count=int(raw["source_word_count"]),
            expected_decision=str(raw["expected_decision"]),
            actual_decision=str(raw["actual_decision"]),
            actual_coarse_decision=str(raw["actual_coarse_decision"]),
            mqm_per_1000=float(raw["mqm_per_1000"]),
            total_penalty=int(raw["total_penalty"]),
            expected_defects=tuple(raw.get("expected_defects") or ()),
            actual_issues=tuple(RecordedIssue.from_dict(i) for i in (raw.get("actual_issues") or ())),
            repair_outcome=RepairOutcome.from_dict(repair_raw) if repair_raw else None,
            from_cache=bool(raw.get("from_cache", False)),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Persisted benchmark evaluation run."""

    mode: str
    policy_digest: str
    dataset_files: tuple[str, ...]
    results: tuple[CaseRunResult, ...]
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "policy_digest": self.policy_digest,
            "dataset_files": list(self.dataset_files),
            "metrics": self.metrics,
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BenchmarkReport:
        return cls(
            mode=str(raw["mode"]),
            policy_digest=str(raw["policy_digest"]),
            dataset_files=tuple(raw.get("dataset_files") or ()),
            results=tuple(CaseRunResult.from_dict(r) for r in (raw.get("results") or ())),
            metrics=dict(raw.get("metrics") or {}),
        )


def _iter_dataset_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        # ``learned_*.jsonl`` files are few-shot memory records with their own
        # schema, not BenchmarkCase rows; keep them out of dataset validation.
        return sorted(
            p
            for p in path.glob("*.jsonl")
            if p.is_file() and not p.name.startswith("learned_")
        )
    raise FileNotFoundError(f"Dataset path not found: {path}")


def load_dataset(path: Path | str) -> tuple[tuple[BenchmarkCase, ...], tuple[str, ...]]:
    """Load and strictly validate all JSONL benchmark cases from a file or directory."""
    files = _iter_dataset_files(Path(path))
    if not files:
        raise ValueError(f"No .jsonl dataset files found in {path}")
    cases: list[BenchmarkCase] = []
    seen_ids: set[str] = set()
    for file_path in files:
        with file_path.open(encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{file_path}:{line_no}: invalid JSON: {exc}") from exc
                if not isinstance(payload, dict):
                    raise TypeError(f"{file_path}:{line_no}: expected JSON object")
                try:
                    case = BenchmarkCase.from_dict(payload)
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{file_path}:{line_no}: {exc}") from exc
                if case.id in seen_ids:
                    raise ValueError(f"{file_path}:{line_no}: duplicate case id {case.id!r}")
                seen_ids.add(case.id)
                cases.append(case)
    return tuple(cases), tuple(str(f) for f in files)


def validate_dataset(path: Path | str) -> dict[str, Any]:
    """Validate dataset integrity and return bucket distribution counts."""
    cases, files = load_dataset(path)
    by_bucket: dict[str, int] = {}
    for case in cases:
        by_bucket[case.bucket] = by_bucket.get(case.bucket, 0) + 1
    return {
        "valid": True,
        "file_count": len(files),
        "case_count": len(cases),
        "by_bucket": dict(sorted(by_bucket.items())),
    }
