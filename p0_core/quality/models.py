from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum


class Severity(str, Enum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"
    NEUTRAL = "neutral"


class Category(str, Enum):
    ACCURACY = "accuracy"
    TERMINOLOGY = "terminology"
    LINGUISTIC = "linguistic"
    STYLE = "style"
    MATHEMATICS = "mathematics"
    STRUCTURE = "structure"
    TYPOGRAPHY = "typography"
    LAYOUT = "layout"


class Detector(str, Enum):
    HUMAN_ADJUDICATION = "human_adjudication"
    DETERMINISTIC_RULE = "deterministic_rule"
    MORPHOLOGICAL_VALIDATOR = "morphological_validator"
    STRONG_REASONING_JUDGE = "strong_reasoning_judge"
    ECONOMICAL_LLM_JUDGE = "economical_llm_judge"
    EMBEDDING_ANOMALY = "embedding_anomaly"


class Decision(str, Enum):
    PASS = "pass"
    REPAIR = "repair"
    REWORK = "rework"
    REJECT = "reject"
    MANUAL_REVIEW = "manual_review"


class Register(str, Enum):
    ACADEMIC_PLURAL = "academic_plural"
    ACADEMIC_IMPERSONAL = "academic_impersonal"
    INFORMAL_SINGULAR = "informal_singular"
    FORMAL_SINGULAR = "formal_singular"
    PRESERVE_SOURCE = "preserve_source"


def _validate_char_span(span: tuple[int, int] | None, field_name: str) -> None:
    if span is None:
        return
    if not isinstance(span, tuple) or len(span) != 2:
        raise ValueError(
            f"{field_name} must be a (start, end) tuple or None; got {span!r}"
        )
    start, end = span
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
        or start < 0
        or end < start
    ):
        raise ValueError(
            f"{field_name} must be a valid half-open range [start, end) with "
            f"0 <= start <= end; got {span}"
        )


@dataclass(frozen=True, slots=True)
class QualityIssue:
    segment_id: str
    category: Category
    subtype: str
    severity: Severity
    detector: Detector
    source_span: str
    target_span: str
    explanation: str
    source_char_span: tuple[int, int] | None = None
    target_char_span: tuple[int, int] | None = None
    suggested_fix: str | None = None
    confidence: float | None = None
    rule_id: str | None = None
    document_revision: str | None = None
    is_hard_gate: bool = False
    is_repairable: bool = True

    def __post_init__(self) -> None:
        _validate_char_span(self.source_char_span, "source_char_span")
        _validate_char_span(self.target_char_span, "target_char_span")
        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(
                self.confidence, (int, float)
            ):
                raise ValueError(
                    f"confidence must be a number within [0.0, 1.0]; got {self.confidence!r}"
                )
            try:
                valid_confidence = 0.0 <= float(self.confidence) <= 1.0
            except (TypeError, ValueError, OverflowError):
                valid_confidence = False
            if not valid_confidence:
                raise ValueError(
                    f"confidence must be within [0.0, 1.0]; got {self.confidence}"
                )

    @property
    def identity_key(self) -> tuple[str, Category, str, str | None, str]:
        """Stable defect identity across minor span shifts during repair."""
        return (
            self.segment_id,
            self.category,
            self.subtype,
            self.rule_id,
            self.target_span.strip().lower(),
        )


@dataclass(frozen=True, slots=True)
class MergedQualityIssue:
    """Deduplicated issue retaining corroborating detector evidence for auditing."""

    primary: QualityIssue
    supporting: tuple[QualityIssue, ...] = ()

    @property
    def segment_id(self) -> str:
        return self.primary.segment_id

    @property
    def category(self) -> Category:
        return self.primary.category

    @property
    def subtype(self) -> str:
        return self.primary.subtype

    @property
    def severity(self) -> Severity:
        return self.primary.severity

    @property
    def is_hard_gate(self) -> bool:
        return self.primary.is_hard_gate or any(i.is_hard_gate for i in self.supporting)

    @property
    def is_repairable(self) -> bool:
        return self.primary.is_repairable and all(
            i.is_repairable for i in self.supporting
        )

    @property
    def identity_key(self) -> tuple[str, Category, str, str | None, str]:
        return self.primary.identity_key

    @property
    def detectors(self) -> tuple[Detector, ...]:
        seen: list[Detector] = [self.primary.detector]
        for item in self.supporting:
            if item.detector not in seen:
                seen.append(item.detector)
        return tuple(seen)


@dataclass(frozen=True, slots=True)
class SegmentQualitySummary:
    """Segment-level absolute penalty record used to trigger targeted repair."""

    segment_id: str
    source_word_count: int
    issues: tuple[MergedQualityIssue, ...]
    penalty: int
    hard_failure_count: int
    critical_count: int
    major_count: int
    minor_count: int


@dataclass(frozen=True, slots=True)
class DiagnosticScores:
    """Diagnostic percentage metrics only; never used for routing decisions."""

    semantic_fidelity: float | None = None
    completeness: float | None = None
    terminology_accuracy: float | None = None
    terminology_consistency: float | None = None
    hungarian_naturalness: float | None = None
    grammar_and_spelling: float | None = None
    academic_style: float | None = None
    mathematical_correctness: float | None = None
    structural_preservation: float | None = None
    typography: float | None = None


@dataclass(frozen=True, slots=True)
class RepairState:
    """Persistent retry and oscillation state for transactional repair loops."""

    repair_attempts: int = 0
    retranslation_attempts: int = 0
    layout_attempts: int = 0
    attempted_hashes: tuple[str, ...] = ()
    best_candidate_hash: str | None = None

    def has_seen_hash(self, content_hash: str) -> bool:
        return content_hash in self.attempted_hashes


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Immutable evaluation record for a chapter or document revision."""

    document_id: str
    document_revision: str
    source_word_count: int
    issues: tuple[MergedQualityIssue, ...]
    segment_summaries: tuple[SegmentQualitySummary, ...]
    total_penalty: int
    mqm_per_1000: float
    decision: Decision
    decision_reasons: tuple[str, ...] = ()
    chapter_id: str | None = None
    validation_complete: bool = True
    diagnostics: DiagnosticScores | None = None
    repair_state: RepairState = field(default_factory=RepairState)

    @property
    def hard_failure_count(self) -> int:
        return sum(1 for issue in self.issues if issue.is_hard_gate)

    @property
    def critical_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity is Severity.CRITICAL)

    @property
    def major_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity is Severity.MAJOR)

    @property
    def minor_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity is Severity.MINOR)

    def _new_issues_matching(
        self,
        before: QualityReport,
        predicate: Callable[[MergedQualityIssue], bool],
    ) -> tuple[MergedQualityIssue, ...]:
        before_keys = {
            issue.identity_key for issue in before.issues if predicate(issue)
        }
        return tuple(
            issue
            for issue in self.issues
            if predicate(issue) and issue.identity_key not in before_keys
        )

    def new_hard_failures(
        self, before: QualityReport
    ) -> tuple[MergedQualityIssue, ...]:
        return self._new_issues_matching(before, lambda i: i.is_hard_gate)

    def new_critical_issues(
        self, before: QualityReport
    ) -> tuple[MergedQualityIssue, ...]:
        return self._new_issues_matching(
            before, lambda i: i.severity is Severity.CRITICAL
        )

    def new_major_issues(self, before: QualityReport) -> tuple[MergedQualityIssue, ...]:
        return self._new_issues_matching(before, lambda i: i.severity is Severity.MAJOR)
