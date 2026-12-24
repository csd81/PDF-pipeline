"""MTQA v2 evaluation orchestration over deterministic and optional checks."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from p0_core.quality.consistency import ChapterConsistencyAnalyzer, ChapterConsistencyResult
from p0_core.quality.deduplication import deduplicate_issues
from p0_core.quality.math_validation import MathValidator
from p0_core.quality.models import (
    Category,
    DiagnosticScores,
    QualityIssue,
    QualityReport,
    RepairState,
)
from p0_core.quality.policy import QualityPolicy
from p0_core.quality.routing import build_quality_report
from p0_core.quality.scoring import score_issues
from p0_core.quality.structural import (
    StructuralValidator,
    empty_source_document_issue,
    has_source_content,
    parse_segment_input,
)
from p0_core.quality.terminology import TerminologyValidator

_WORD_TOKEN_RE = re.compile(r"[0-9A-Za-z]+")


class SegmentValidatorHook(Protocol):
    """Extension point for P1 validators (e.g., semantic.py, linguistic.py)."""

    def validate_segment(
        self,
        segment_id: str,
        source_text: str,
        target_text: str,
        *,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]: ...


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Full pipeline output: authoritative QualityReport plus chapter canonical term map."""

    report: QualityReport
    consistency: ChapterConsistencyResult | None = None
    mqm_parse_errors: tuple[str, ...] = ()


def count_source_words(text: str) -> int:
    """Deterministic English source word count used for MQM_1000 normalization."""
    return len(_WORD_TOKEN_RE.findall(text))


def _compute_p0_diagnostics(
    *,
    total_segments: int,
    issues: tuple[QualityIssue, ...],
    consistency: ChapterConsistencyResult | None,
) -> DiagnosticScores:
    """Compute diagnostic-only percentage metrics from P0 signals (never used for routing)."""
    if total_segments <= 0:
        return DiagnosticScores(
            completeness=100.0,
            terminology_consistency=100.0,
            mathematical_correctness=100.0,
            structural_preservation=100.0,
        )
    missing_or_empty = {
        i.segment_id
        for i in issues
        if i.rule_id in {"STRUCT_MISSING_SEGMENT", "STRUCT_EMPTY_TRANSLATION"}
    }
    math_failed = {i.segment_id for i in issues if i.category is Category.MATHEMATICS}
    struct_failed = {i.segment_id for i in issues if i.category is Category.STRUCTURE}

    def pct(failed_count: int) -> float:
        return round(max(0.0, (1.0 - failed_count / total_segments) * 100.0), 2)

    return DiagnosticScores(
        completeness=pct(len(missing_or_empty)),
        terminology_consistency=(
            round(consistency.consistency_ratio * 100.0, 2)
            if consistency is not None
            else None
        ),
        mathematical_correctness=pct(len(math_failed)),
        structural_preservation=pct(len(struct_failed)),
    )


class QualityEvaluator:
    """Orchestrates deterministic structural, math, terminology and consistency evaluation."""

    def __init__(
        self,
        policy: QualityPolicy,
        *,
        structural: StructuralValidator | None = None,
        math_validator: MathValidator | None = None,
        terminology: TerminologyValidator | None = None,
        consistency: ChapterConsistencyAnalyzer | None = None,
        extra_segment_validators: tuple[SegmentValidatorHook, ...] = (),
    ) -> None:
        self._policy = policy
        self._structural = (
            structural if structural is not None else StructuralValidator()
        )
        self._math = math_validator if math_validator is not None else MathValidator()
        self._terminology = terminology
        self._consistency = consistency
        self._extra_validators = extra_segment_validators

    def evaluate_chapter(
        self,
        *,
        document_id: str,
        document_revision: str,
        source_segments: Mapping[str, str],
        target_segments: Mapping[str, str],
        chapter_id: str | None = None,
        repair_state: RepairState | None = None,
    ) -> EvaluationResult:
        """Run the full MTQA v2 evaluation pipeline on a chapter or document."""
        raw_issues: list[QualityIssue] = []
        validation_complete = True

        # 0. Fail closed when segment mappings contain malformed/empty input.
        source_parsed = parse_segment_input(
            source_segments, role="source", document_revision=document_revision
        )
        target_parsed = parse_segment_input(
            target_segments, role="target", document_revision=document_revision
        )
        source_map = source_parsed.values
        target_map = target_parsed.values
        input_issues = (*source_parsed.issues, *target_parsed.issues)
        raw_issues.extend(input_issues)
        if input_issues:
            validation_complete = False
        source_empty = not has_source_content(source_map)
        if source_empty:
            validation_complete = False

        # 1. Deterministic document-level segment coverage over validated text
        coverage_issues = self._structural.validate_document_coverage(
            source_map,
            target_map,
            document_revision=document_revision,
        )
        raw_issues.extend(coverage_issues)
        if source_empty and not any(
            issue.rule_id == "STRUCT_EMPTY_SOURCE_DOCUMENT" for issue in coverage_issues
        ):
            raw_issues.append(
                empty_source_document_issue(document_revision=document_revision)
            )

        # Paired segments present in both source and target
        paired_ids = sorted(set(source_map) & set(target_map))
        paired_segments: dict[str, tuple[str, str]] = {
            seg_id: (source_map[seg_id], target_map[seg_id]) for seg_id in paired_ids
        }

        # 2 & 3. Per-segment deterministic structural, math, terminology, and P1 hooks
        for seg_id in paired_ids:
            src_text, tgt_text = paired_segments[seg_id]
            if not src_text.strip() or not tgt_text.strip():
                continue
            raw_issues.extend(
                self._structural.validate_segment(
                    seg_id, src_text, tgt_text, document_revision=document_revision
                )
            )
            raw_issues.extend(
                self._math.validate_segment(
                    seg_id, src_text, tgt_text, document_revision=document_revision
                )
            )
            if self._terminology is not None:
                raw_issues.extend(
                    self._terminology.validate_segment(
                        seg_id, src_text, tgt_text, document_revision=document_revision
                    )
                )
            for hook in self._extra_validators:
                raw_issues.extend(
                    hook.validate_segment(
                        seg_id, src_text, tgt_text, document_revision=document_revision
                    )
                )

        # 4. Chapter-level terminology consistency
        consistency_result: ChapterConsistencyResult | None = None
        canonical_term_map: dict[str, str] | None = None
        if self._consistency is not None:
            consistency_result = self._consistency.analyze_chapter(
                paired_segments,
                document_revision=document_revision,
            )
            raw_issues.extend(consistency_result.issues)
            canonical_term_map = consistency_result.as_prompt_dict()

        # 6. Deduplication -> 7. Scoring -> 8. Authoritative routing
        merged_issues = deduplicate_issues(raw_issues, self._policy)
        word_counts = {
            seg_id: count_source_words(text) for seg_id, text in source_map.items()
        }
        scoring = score_issues(merged_issues, word_counts, self._policy)
        diagnostics = _compute_p0_diagnostics(
            total_segments=len(source_map),
            issues=tuple(raw_issues),
            consistency=consistency_result,
        )
        report = build_quality_report(
            document_id=document_id,
            document_revision=document_revision,
            chapter_id=chapter_id,
            scoring=scoring,
            policy=self._policy,
            validation_complete=validation_complete,
            diagnostics=diagnostics,
            repair_state=repair_state,
        )
        return EvaluationResult(
            report=report,
            consistency=consistency_result,
            mqm_parse_errors=(),
        )

    def bind_for_repair(
        self,
        *,
        document_id: str,
        document_revision: str,
        source_segments: Mapping[str, str],
        chapter_id: str | None = None,
    ) -> Any:
        """Return a ReportEvaluator adapter for use with quality.repair.run_repair_cycle."""
        return _BoundChapterEvaluator(
            evaluator=self,
            document_id=document_id,
            document_revision=document_revision,
            source_segments=source_segments,
            chapter_id=chapter_id,
        )


@dataclass(frozen=True, slots=True)
class _BoundChapterEvaluator:
    """Adapter binding immutable source context so repair.py can re-evaluate candidates."""

    evaluator: QualityEvaluator
    document_id: str
    document_revision: str
    source_segments: Mapping[str, str]
    chapter_id: str | None = None

    def evaluate(
        self,
        candidate_segments: Mapping[str, str],
        repair_state: RepairState,
    ) -> QualityReport:
        result = self.evaluator.evaluate_chapter(
            document_id=self.document_id,
            document_revision=self.document_revision,
            source_segments=self.source_segments,
            target_segments=candidate_segments,
            chapter_id=self.chapter_id,
            repair_state=repair_state,
        )
        return result.report
