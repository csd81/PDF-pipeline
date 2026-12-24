from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from p0_core.quality.models import MergedQualityIssue, SegmentQualitySummary, Severity
from p0_core.quality.policy import QualityPolicy


@dataclass(frozen=True, slots=True)
class ScoringResult:
    """Aggregated chapter/document and segment-level penalties."""

    source_word_count: int
    total_penalty: int
    mqm_per_1000: float
    segment_summaries: tuple[SegmentQualitySummary, ...]
    issues: tuple[MergedQualityIssue, ...]


def compute_mqm_per_1000(total_penalty: int, source_word_count: int) -> float:
    if source_word_count <= 0:
        return 0.0 if total_penalty == 0 else float("inf")
    return round((total_penalty / source_word_count) * 1000.0, 4)


def score_issues(
    issues: Iterable[MergedQualityIssue],
    segment_word_counts: Mapping[str, int],
    policy: QualityPolicy,
) -> ScoringResult:
    """Aggregate deduplicated issues into segment absolute penalties and
    normalized MQM_1000."""
    issue_tuple = tuple(issues)
    by_segment: dict[str, list[MergedQualityIssue]] = defaultdict(list)
    for issue in issue_tuple:
        by_segment[issue.segment_id].append(issue)

    all_segment_ids = sorted(set(segment_word_counts.keys()) | set(by_segment.keys()))
    summaries: list[SegmentQualitySummary] = []
    total_penalty = 0
    for seg_id in all_segment_ids:
        seg_issues = tuple(by_segment.get(seg_id, ()))
        seg_penalty = sum(policy.penalty_for(i.severity) for i in seg_issues)
        total_penalty += seg_penalty
        summaries.append(
            SegmentQualitySummary(
                segment_id=seg_id,
                source_word_count=segment_word_counts.get(seg_id, 0),
                issues=seg_issues,
                penalty=seg_penalty,
                hard_failure_count=sum(1 for i in seg_issues if i.is_hard_gate),
                critical_count=sum(
                    1 for i in seg_issues if i.severity is Severity.CRITICAL
                ),
                major_count=sum(1 for i in seg_issues if i.severity is Severity.MAJOR),
                minor_count=sum(1 for i in seg_issues if i.severity is Severity.MINOR),
            )
        )
    total_words = sum(max(0, w) for w in segment_word_counts.values())
    mqm_1000 = compute_mqm_per_1000(total_penalty, total_words)
    return ScoringResult(
        source_word_count=total_words,
        total_penalty=total_penalty,
        mqm_per_1000=mqm_1000,
        segment_summaries=tuple(summaries),
        issues=issue_tuple,
    )
