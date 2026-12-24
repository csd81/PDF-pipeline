"""Confusion matrix, per-MQM P/R/F1, deterministic catch rate, and run diffs."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from benchmarks.schema import (
    DETERMINISTIC_DETECTORS,
    CaseRunResult,
    CoarseDecision,
    RecordedIssue,
)

COARSE_ORDER = (
    CoarseDecision.ACCEPT.value,
    CoarseDecision.REPAIR.value,
    CoarseDecision.REVIEW.value,
)


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


_SEVERITY_ORDER: dict[str, int] = {
    "critical": 0,
    "major": 1,
    "minor": 2,
    "neutral": 3,
}


def _defect_matches(expected: dict[str, Any], actual: RecordedIssue) -> bool:
    if expected["category"] != actual.category:
        return False
    exp_sev = str(expected.get("severity") or "").strip().casefold()
    act_sev = str(actual.severity or "").strip().casefold()
    # Actual severity must be at least as severe as the ground-truth defect.
    if (
        exp_sev in _SEVERITY_ORDER
        and act_sev in _SEVERITY_ORDER
        and _SEVERITY_ORDER[act_sev] > _SEVERITY_ORDER[exp_sev]
    ):
        return False
    span = str(expected.get("span_hu") or "").strip().casefold()
    if span:
        haystack = f"{actual.target_span} {actual.explanation}".casefold()
        if span not in haystack:
            return False
    return True


def compute_metrics(results: Sequence[CaseRunResult]) -> dict[str, Any]:
    """Compute full QA evaluation metrics from a sequence of CaseRunResults."""
    total = len(results)
    confusion: dict[str, dict[str, int]] = {
        exp: {act: 0 for act in COARSE_ORDER} for exp in COARSE_ORDER
    }

    exact_coarse = 0
    expected_non_accept = 0
    critical_misses = 0
    expected_accept = 0
    over_flags = 0

    # Per-category defect matching (greedy 1-to-1 per case)
    cat_tp: dict[str, int] = defaultdict(int)
    cat_fp: dict[str, int] = defaultdict(int)
    cat_fn: dict[str, int] = defaultdict(int)

    det_required_total = 0
    det_required_caught = 0

    repair_counts: dict[str, int] = defaultdict(int)
    by_bucket: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct_route": 0})

    for res in results:
        exp_dec = res.expected_decision
        act_dec = res.actual_coarse_decision
        confusion[exp_dec][act_dec] += 1

        by_bucket[res.bucket]["total"] += 1
        if exp_dec == act_dec:
            exact_coarse += 1
            by_bucket[res.bucket]["correct_route"] += 1

        if exp_dec == CoarseDecision.ACCEPT.value:
            expected_accept += 1
            if act_dec != CoarseDecision.ACCEPT.value:
                over_flags += 1
        else:
            expected_non_accept += 1
            if act_dec == CoarseDecision.ACCEPT.value:
                critical_misses += 1

        # Match expected defects against actual issues
        unmatched_actual = list(res.actual_issues)
        for exp_def in res.expected_defects:
            cat = exp_def["category"]
            matched_idx: int | None = None
            for idx, act_issue in enumerate(unmatched_actual):
                if _defect_matches(exp_def, act_issue):
                    matched_idx = idx
                    break
            if exp_def.get("required_detector") == "deterministic":
                det_required_total += 1
            if matched_idx is not None:
                matched_issue = unmatched_actual.pop(matched_idx)
                cat_tp[cat] += 1
                if (
                    exp_def.get("required_detector") == "deterministic"
                    and matched_issue.detector in DETERMINISTIC_DETECTORS
                ):
                    det_required_caught += 1
            else:
                cat_fn[cat] += 1

        for leftover in unmatched_actual:
            cat_fp[leftover.category] += 1

        if res.repair_outcome is not None:
            repair_counts[res.repair_outcome.status] += 1

    all_cats = sorted(set(cat_tp) | set(cat_fp) | set(cat_fn))
    per_category: dict[str, dict[str, Any]] = {}
    for cat in all_cats:
        tp, fp, fn = cat_tp[cat], cat_fp[cat], cat_fn[cat]
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * prec * rec, prec + rec)
        per_category[cat] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    repair_evaluated = sum(repair_counts.values())
    return {
        "total_cases": total,
        "routing_accuracy": _safe_div(exact_coarse, total),
        "critical_miss_rate": _safe_div(critical_misses, expected_non_accept),
        "critical_misses": critical_misses,
        "over_flag_rate": _safe_div(over_flags, expected_accept),
        "over_flags": over_flags,
        "review_rate": _safe_div(
            sum(confusion[e][CoarseDecision.REVIEW.value] for e in COARSE_ORDER), total
        ),
        "deterministic_catch_rate": _safe_div(det_required_caught, det_required_total),
        "deterministic_required": det_required_total,
        "deterministic_caught": det_required_caught,
        "confusion_matrix": confusion,
        "per_category": per_category,
        "by_bucket": {
            b: {
                "total": v["total"],
                "correct_route": v["correct_route"],
                "accuracy": _safe_div(v["correct_route"], v["total"]),
            }
            for b, v in sorted(by_bucket.items())
        },
        "repair": {
            "evaluated": repair_evaluated,
            "fixed_cleanly": repair_counts["fixed_cleanly"],
            "regressed": repair_counts["regressed"],
            "unchanged": repair_counts["unchanged"],
            "regression_rate": _safe_div(repair_counts["regressed"], repair_evaluated),
        },
    }


def diff_reports(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare headline metrics and per-case routing changes between two runs."""
    bm = before.get("metrics") or {}
    am = after.get("metrics") or {}
    scalar_keys = (
        "routing_accuracy",
        "critical_miss_rate",
        "over_flag_rate",
        "review_rate",
        "deterministic_catch_rate",
    )
    deltas = {
        k: round(float(am.get(k, 0.0)) - float(bm.get(k, 0.0)), 4)
        for k in scalar_keys
    }

    before_by_id = {r["case_id"]: r for r in (before.get("results") or ())}
    after_by_id = {r["case_id"]: r for r in (after.get("results") or ())}
    improved: list[str] = []
    regressed: list[str] = []
    for cid in sorted(set(before_by_id) & set(after_by_id)):
        b_ok = before_by_id[cid]["expected_decision"] == before_by_id[cid]["actual_coarse_decision"]
        a_ok = after_by_id[cid]["expected_decision"] == after_by_id[cid]["actual_coarse_decision"]
        if not b_ok and a_ok:
            improved.append(cid)
        elif b_ok and not a_ok:
            regressed.append(cid)

    return {
        "metric_deltas": deltas,
        "improved_cases": improved,
        "regressed_cases": regressed,
    }


def format_markdown_report(metrics: dict[str, Any], *, mode: str = "deterministic") -> str:
    """Render a concise Markdown summary of a benchmark run."""
    lines = [
        f"# QA Benchmark Report (`{mode}`)",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Cases | {metrics['total_cases']} |",
        f"| Routing Accuracy (3-way) | {metrics['routing_accuracy'] * 100:.1f}% |",
        f"| Critical Miss Rate (FN) | {metrics['critical_miss_rate'] * 100:.1f}% ({metrics['critical_misses']}) |",
        f"| Over-Flag Rate (FP) | {metrics['over_flag_rate'] * 100:.1f}% ({metrics['over_flags']}) |",
        f"| Human Review Volume | {metrics['review_rate'] * 100:.1f}% |",
        (
            f"| Deterministic Catch Rate | {metrics['deterministic_catch_rate'] * 100:.1f}% "
            f"({metrics['deterministic_caught']}/{metrics['deterministic_required']}) |"
        ),
        "",
        "## Routing Confusion Matrix (Expected \\ Actual)",
        "",
        "| Expected \\ Actual | accept | repair | review |",
        "| :--- | ---: | ---: | ---: |",
    ]
    cm = metrics["confusion_matrix"]
    for exp in COARSE_ORDER:
        row = cm[exp]
        lines.append(f"| **{exp}** | {row['accept']} | {row['repair']} | {row['review']} |")

    if metrics["per_category"]:
        lines.extend([
            "",
            "## Per-Category MQM Precision / Recall / F1",
            "",
            "| Category | TP | FP | FN | Precision | Recall | F1 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for cat, stats in metrics["per_category"].items():
            lines.append(
                f"| `{cat}` | {stats['tp']} | {stats['fp']} | {stats['fn']} "
                f"| {stats['precision']:.3f} | {stats['recall']:.3f} | {stats['f1']:.3f} |"
            )

    if metrics["by_bucket"]:
        lines.extend([
            "",
            "## Accuracy by Dataset Bucket",
            "",
            "| Bucket | Correct / Total | Accuracy |",
            "| :--- | ---: | ---: |",
        ])
        for bucket, stats in metrics["by_bucket"].items():
            lines.append(
                f"| `{bucket}` | {stats['correct_route']} / {stats['total']} "
                f"| {stats['accuracy'] * 100:.1f}% |"
            )
    return "\n".join(lines) + "\n"
