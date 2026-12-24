from __future__ import annotations
from typing import Any
from p0_core.quality_adapter import run_custom_evaluators
from p0_core.semantic_qa import evaluate_semantic_qa


def evaluate(res: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    doc = res["doc"]
    source_lang = str(doc.get("source_language") or config.get("source_language") or "en")
    target_lang = str(doc.get("target_language") or config.get("target_language") or "hu")
    decisions = res.get("decisions") or {}

    sem = res.get("semantic_qa")
    pure_mock = bool(config.get("mock_mode")) and not callable(config.get("translator"))
    if pure_mock and not isinstance(sem, dict):
        sem = {"status": "passed", "passed": True, "issues": [], "reverse_checked": []}
    if not isinstance(sem, dict):
        unoverridden = [
            seg for seg in doc.get("segments", [])
            if str(seg.get("segment_id") or "") not in decisions
            and str(seg.get("classification") or "translatable").strip().casefold() != "protected"
            and not seg.get("furniture")
        ]
        sem = evaluate_semantic_qa(
            unoverridden,
            source_language=source_lang,
            target_language=target_lang,
            config=config,
            project=res.get("project"),
            phase="p6_translate",
            decisions=decisions,
        )
    issues = list(sem.get("issues", []))

    custom_issues, custom_passed = run_custom_evaluators(
        doc, config, ("translation_qa", "mqm_judge", "benchmark_evaluator"),
    )
    issues.extend(custom_issues)
    passed = bool(sem.get("passed")) and custom_passed

    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "issues": issues,
        "reverse_checked": sem.get("reverse_checked", []),
    }
