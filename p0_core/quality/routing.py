from __future__ import annotations

from p0_core.quality.models import (
    Decision,
    DiagnosticScores,
    QualityReport,
    RepairState,
    SegmentQualitySummary,
    Severity,
)
from p0_core.quality.policy import QualityPolicy
from p0_core.quality.scoring import ScoringResult


def segments_requiring_repair(
    segment_summaries: tuple[SegmentQualitySummary, ...],
    policy: QualityPolicy,
) -> tuple[str, ...]:
    """Identify localized bad segments that must be repaired even if chapter MQM
    passes."""
    flagged: list[str] = []
    for seg in segment_summaries:
        if (
            seg.hard_failure_count > 0
            or (policy.repair_any_major_segment and seg.major_count > 0)
            or (
                seg.penalty > 0
                and seg.penalty >= policy.segment_repair_penalty_threshold
            )
        ):
            flagged.append(seg.segment_id)
    return tuple(flagged)


def decide_route(
    scoring: ScoringResult,
    policy: QualityPolicy,
    *,
    validation_complete: bool = True,
    repair_state: RepairState | None = None,
) -> tuple[Decision, tuple[str, ...]]:
    """Single authoritative routing function for
    PASS / REPAIR / REWORK / REJECT / MANUAL_REVIEW."""
    state = repair_state or RepairState()
    reasons: list[str] = []

    critical_count = sum(1 for i in scoring.issues if i.severity is Severity.CRITICAL)
    if policy.reject_on_critical and critical_count > 0:
        reasons.append(f"Confirmed critical error(s): {critical_count}.")
        return Decision.REJECT, tuple(reasons)

    if not validation_complete:
        reasons.append("Mandatory validation did not complete.")
        return Decision.MANUAL_REVIEW, tuple(reasons)

    hard_failures = [i for i in scoring.issues if i.is_hard_gate]
    if hard_failures:
        non_repairable = [i for i in hard_failures if not i.is_repairable]
        if non_repairable:
            reasons.append(f"Unrepairable hard-gate failure(s): {len(non_repairable)}.")
            return Decision.MANUAL_REVIEW, tuple(reasons)
        if state.repair_attempts >= policy.max_repair_attempts:
            reasons.append(
                f"Repair budget exhausted ({state.repair_attempts}/"
                f"{policy.max_repair_attempts}) with {len(hard_failures)} "
                "hard-gate failure(s)."
            )
            return Decision.MANUAL_REVIEW, tuple(reasons)
        reasons.append(f"Repairable hard-gate failure(s): {len(hard_failures)}.")
        return Decision.REPAIR, tuple(reasons)

    mqm = scoring.mqm_per_1000
    if mqm > policy.rework_limit:
        reasons.append(
            f"MQM_1000 ({mqm:.2f}) exceeds rework limit ({policy.rework_limit:.2f})."
        )
        return Decision.REJECT, tuple(reasons)

    if mqm > policy.repair_limit:
        if state.retranslation_attempts >= policy.max_retranslation_attempts:
            reasons.append(
                f"Retranslation budget exhausted ({state.retranslation_attempts}/"
                f"{policy.max_retranslation_attempts}) at MQM_1000={mqm:.2f}."
            )
            return Decision.MANUAL_REVIEW, tuple(reasons)
        reasons.append(
            f"MQM_1000 ({mqm:.2f}) in rework range "
            f"({policy.repair_limit:.2f}\u2013{policy.rework_limit:.2f})."
        )
        return Decision.REWORK, tuple(reasons)

    localized = segments_requiring_repair(scoring.segment_summaries, policy)
    if mqm > policy.pass_limit or localized:
        if state.repair_attempts >= policy.max_repair_attempts:
            reasons.append(
                f"Repair budget exhausted ({state.repair_attempts}/"
                f"{policy.max_repair_attempts}) with MQM_1000={mqm:.2f} "
                f"and {len(localized)} flagged segment(s)."
            )
            return Decision.MANUAL_REVIEW, tuple(reasons)
        if mqm > policy.pass_limit:
            reasons.append(
                f"MQM_1000 ({mqm:.2f}) exceeds pass limit ({policy.pass_limit:.2f})."
            )
        if localized:
            preview = ", ".join(localized[:5])
            if len(localized) > 5:
                preview += ", ..."
            reasons.append(
                f"Localized segment defect(s) in {len(localized)} segment(s): "
                f"{preview}."
            )
        return Decision.REPAIR, tuple(reasons)

    reasons.append(
        f"MQM_1000 ({mqm:.2f}) within pass limit ({policy.pass_limit:.2f}) "
        "with no hard failures."
    )
    return Decision.PASS, tuple(reasons)


def build_quality_report(
    *,
    document_id: str,
    document_revision: str,
    scoring: ScoringResult,
    policy: QualityPolicy,
    chapter_id: str | None = None,
    validation_complete: bool = True,
    diagnostics: DiagnosticScores | None = None,
    repair_state: RepairState | None = None,
) -> QualityReport:
    state = repair_state or RepairState()
    decision, reasons = decide_route(
        scoring,
        policy,
        validation_complete=validation_complete,
        repair_state=state,
    )
    return QualityReport(
        document_id=document_id,
        document_revision=document_revision,
        chapter_id=chapter_id,
        source_word_count=scoring.source_word_count,
        issues=scoring.issues,
        segment_summaries=scoring.segment_summaries,
        total_penalty=scoring.total_penalty,
        mqm_per_1000=scoring.mqm_per_1000,
        decision=decision,
        decision_reasons=reasons,
        validation_complete=validation_complete,
        diagnostics=diagnostics,
        repair_state=state,
    )
