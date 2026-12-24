from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from p0_core.quality.models import Category, MergedQualityIssue, QualityIssue, Severity
from p0_core.quality.policy import QualityPolicy

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.MAJOR: 1,
    Severity.MINOR: 2,
    Severity.NEUTRAL: 3,
}

# Compatible categories that may flag the same underlying defect from
# different detectors.
_COMPATIBLE_CATEGORIES: frozenset[frozenset[Category]] = frozenset(
    {
        frozenset({Category.ACCURACY, Category.TERMINOLOGY}),
        frozenset({Category.LINGUISTIC, Category.STYLE}),
        frozenset({Category.STRUCTURE, Category.LAYOUT}),
    }
)


def _categories_compatible(a: Category, b: Category) -> bool:
    return a is b or frozenset({a, b}) in _COMPATIBLE_CATEGORIES


def _spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool | None:
    """Return True/False if both char spans exist, or None if unavailable."""
    if a is None or b is None:
        return None
    return a[0] < b[1] and b[0] < a[1]


def _normalize_span_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _same_occurrence(a: QualityIssue, b: QualityIssue) -> bool:
    """Check whether two issues in the same segment refer to the same occurrence."""
    tgt_overlap = _spans_overlap(a.target_char_span, b.target_char_span)
    if tgt_overlap is not None:
        return tgt_overlap
    src_overlap = _spans_overlap(a.source_char_span, b.source_char_span)
    if src_overlap is not None:
        return src_overlap
    # Fallback when character offsets are unavailable: require matching
    # normalized text spans.
    a_tgt = _normalize_span_text(a.target_span)
    b_tgt = _normalize_span_text(b.target_span)
    if a_tgt and b_tgt and (a_tgt == b_tgt or a_tgt in b_tgt or b_tgt in a_tgt):
        return True
    a_src = _normalize_span_text(a.source_span)
    b_src = _normalize_span_text(b.source_span)
    return bool(a_src and b_src and a_src == b_src)


def _same_underlying_defect(a: QualityIssue, b: QualityIssue) -> bool:
    if a.segment_id != b.segment_id:
        return False
    if not _categories_compatible(a.category, b.category):
        return False
    if a.rule_id and b.rule_id and a.rule_id == b.rule_id:
        return _same_occurrence(a, b)
    if a.subtype == b.subtype:
        return _same_occurrence(a, b)
    # Different subtypes across compatible categories still require a matching
    # occurrence.
    return _same_occurrence(a, b)


def _issue_sort_key(
    issue: QualityIssue, policy: QualityPolicy
) -> tuple[int, int, float]:
    """Lower key wins primary authority: detector precedence -> severity -> confidence."""
    return (
        policy.precedence_of(issue.detector),
        _SEVERITY_RANK[issue.severity],
        -(issue.confidence if issue.confidence is not None else 0.0),
    )


def deduplicate_issues(
    issues: Iterable[QualityIssue],
    policy: QualityPolicy,
) -> tuple[MergedQualityIssue, ...]:
    """Merge duplicate detections into MergedQualityIssue while retaining
    corroborating evidence."""
    by_segment: dict[str, list[QualityIssue]] = defaultdict(list)
    for issue in issues:
        by_segment[issue.segment_id].append(issue)

    merged: list[MergedQualityIssue] = []
    for segment_id in sorted(by_segment):
        ordered = sorted(
            by_segment[segment_id], key=lambda i: _issue_sort_key(i, policy)
        )
        clusters: list[list[QualityIssue]] = []
        for candidate in ordered:
            placed = False
            for cluster in clusters:
                if _same_underlying_defect(cluster[0], candidate):
                    cluster.append(candidate)
                    placed = True
                    break
            if not placed:
                clusters.append([candidate])
        for cluster in clusters:
            merged.append(
                MergedQualityIssue(
                    primary=cluster[0],
                    supporting=tuple(cluster[1:]),
                )
            )
    return tuple(merged)
