"""Zero-cost QualityPolicy threshold calibration over cached benchmark reports."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from benchmarks.metrics import compute_metrics
from benchmarks.schema import CaseRunResult, RecordedIssue, to_coarse_decision
from p0_core.quality.models import (
    Category,
    Detector,
    MergedQualityIssue,
    QualityIssue,
    Severity,
)
from p0_core.quality.policy import QualityPolicy
from p0_core.quality.routing import decide_route
from p0_core.quality.scoring import score_issues


@dataclass(frozen=True, slots=True)
class SweepCandidate:
    pass_limit: float
    repair_limit: float
    rework_limit: float
    segment_repair_penalty_threshold: int
    repair_any_major_segment: bool
    routing_accuracy: float
    critical_miss_rate: float
    over_flag_rate: float
    review_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_limit": self.pass_limit,
            "repair_limit": self.repair_limit,
            "rework_limit": self.rework_limit,
            "segment_repair_penalty_threshold": self.segment_repair_penalty_threshold,
            "repair_any_major_segment": self.repair_any_major_segment,
            "routing_accuracy": self.routing_accuracy,
            "critical_miss_rate": self.critical_miss_rate,
            "over_flag_rate": self.over_flag_rate,
            "review_rate": self.review_rate,
        }


def _rehydrate_issue(rec: RecordedIssue) -> MergedQualityIssue:
    return MergedQualityIssue(
        primary=QualityIssue(
            segment_id=rec.segment_id,
            category=Category(rec.category),
            subtype=rec.subtype,
            severity=Severity(rec.severity),
            detector=Detector(rec.detector),
            source_span=rec.source_span,
            target_span=rec.target_span,
            explanation=rec.explanation,
            rule_id=rec.rule_id,
            is_hard_gate=rec.is_hard_gate,
            is_repairable=rec.is_repairable,
        )
    )


def replay_with_policy(
    results: Sequence[CaseRunResult],
    policy: QualityPolicy,
) -> tuple[CaseRunResult, ...]:
    """Re-score and re-route recorded issues under a candidate QualityPolicy."""
    replayed: list[CaseRunResult] = []
    for res in results:
        merged = tuple(_rehydrate_issue(i) for i in res.actual_issues)
        scoring = score_issues(merged, {"seg_1_target": max(1, res.source_word_count)}, policy)
        decision, _ = decide_route(scoring, policy, validation_complete=True)
        replayed.append(
            CaseRunResult(
                case_id=res.case_id,
                bucket=res.bucket,
                source_word_count=res.source_word_count,
                expected_decision=res.expected_decision,
                actual_decision=decision.value,
                actual_coarse_decision=to_coarse_decision(decision).value,
                mqm_per_1000=scoring.mqm_per_1000,
                total_penalty=scoring.total_penalty,
                expected_defects=res.expected_defects,
                actual_issues=res.actual_issues,
                repair_outcome=res.repair_outcome,
                from_cache=True,
            )
        )
    return tuple(replayed)


def _is_dominated(a: SweepCandidate, b: SweepCandidate) -> bool:
    """Return True if candidate b strictly dominates a on (critical_miss, over_flag, review)."""
    le = (
        b.critical_miss_rate <= a.critical_miss_rate
        and b.over_flag_rate <= a.over_flag_rate
        and b.review_rate <= a.review_rate
    )
    lt = (
        b.critical_miss_rate < a.critical_miss_rate
        or b.over_flag_rate < a.over_flag_rate
        or b.review_rate < a.review_rate
    )
    return le and lt


def sweep_policy_thresholds(
    results: Sequence[CaseRunResult],
    *,
    pass_limits: Sequence[float] = (0.0, 5.0, 10.0, 15.0),
    repair_limits: Sequence[float] = (15.0, 25.0, 50.0, 100.0),
    rework_limits: Sequence[float] = (25.0, 50.0, 100.0, 250.0),
    segment_thresholds: Sequence[int] = (1, 5, 10),
    repair_any_major_options: Sequence[bool] = (True, False),
) -> tuple[SweepCandidate, ...]:
    """Grid-search QualityPolicy cutoffs and return Pareto-optimal candidates."""
    candidates: list[SweepCandidate] = []
    for p_lim in pass_limits:
        for r_lim in repair_limits:
            if r_lim < p_lim:
                continue
            for rw_lim in rework_limits:
                if rw_lim < r_lim:
                    continue
                for seg_thr in segment_thresholds:
                    for any_maj in repair_any_major_options:
                        policy = QualityPolicy(
                            pass_limit=p_lim,
                            repair_limit=r_lim,
                            rework_limit=rw_lim,
                            segment_repair_penalty_threshold=seg_thr,
                            repair_any_major_segment=any_maj,
                        )
                        replayed = replay_with_policy(results, policy)
                        m = compute_metrics(replayed)
                        candidates.append(
                            SweepCandidate(
                                pass_limit=p_lim,
                                repair_limit=r_lim,
                                rework_limit=rw_lim,
                                segment_repair_penalty_threshold=seg_thr,
                                repair_any_major_segment=any_maj,
                                routing_accuracy=m["routing_accuracy"],
                                critical_miss_rate=m["critical_miss_rate"],
                                over_flag_rate=m["over_flag_rate"],
                                review_rate=m["review_rate"],
                            )
                        )

    pareto = [
        c for c in candidates if not any(_is_dominated(c, other) for other in candidates)
    ]
    pareto.sort(
        key=lambda c: (
            c.critical_miss_rate,
            c.over_flag_rate,
            -c.routing_accuracy,
            c.review_rate,
        )
    )
    return tuple(pareto)
