from __future__ import annotations
from typing import Any
from core.pre_translation import scan_leaked_instructions
from core.quality_adapter import quality_qa_issues, run_custom_evaluators
from core.semantic_qa import evaluate_semantic_qa


def evaluate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "proofread_qa_failed"}]}
    cfg = config or {}
    issues: list[dict[str, Any]] = []
    doc = res["doc"]
    if doc.get("lock_id") != res["trans"].get("lock_id"):
        issues.append({"code": "lock_id_propagation_failed"})
    if len(doc.get("segments", [])) != len(res["trans"].get("segments", [])):
        issues.append({"code": "segment_count_mismatch"})
    for seg in doc.get("segments", []):
        if not isinstance(seg.get("section"), str):
            issues.append({"code": "missing_section_field", "id": seg.get("segment_id")})

    content_segments = [seg for seg in doc.get("segments", []) if not seg.get("furniture")]
    pure_mock = (
        bool(cfg.get("mock_mode"))
        and not callable(cfg.get("proofreader"))
        and not callable(cfg.get("translator"))
    )
    if not pure_mock:
        decisions = res.get("decisions") or {}
        trans_by_id = {
            str(t.get("segment_id") or ""): str(t.get("target_text") or "")
            for t in (res.get("trans", {}).get("segments") or [])
            if isinstance(t, dict) and t.get("segment_id")
        }
        # Semantic evaluation already covers unchanged translation drafts; only
        # re-judge segments whose target text actually changed during proofreading.
        semantic_segments = [
            seg for seg in content_segments
            if str(seg.get("segment_id") or "") not in decisions
            and str(seg.get("classification") or "translatable").strip().casefold() != "protected"
            and (
                str(seg.get("segment_id") or "") not in trans_by_id
                or str(seg.get("target_text") or "") != trans_by_id[str(seg.get("segment_id") or "")]
            )
        ]
        sem = evaluate_semantic_qa(
            semantic_segments,
            source_language=str(doc.get("source_language") or cfg.get("source_language") or "en"),
            target_language=str(doc.get("target_language") or cfg.get("target_language") or "hu"),
            config=cfg,
            project=res.get("project"),
            phase="translate",
            decisions=decisions,
        )
        issues.extend(sem.get("issues", []))
        issues.extend(quality_qa_issues(
            content_segments, cfg,
            source_language=str(doc.get("source_language") or cfg.get("source_language") or "en"),
            target_language=str(doc.get("target_language") or cfg.get("target_language") or "hu"),
        ))
    for seg in content_segments:
        for leak in scan_leaked_instructions(seg.get("target_text")):
            issues.append({"code": leak["code"], "id": seg.get("segment_id"), "message": leak["message"]})

    custom_issues, custom_passed = run_custom_evaluators(
        doc, cfg, ("proofread_qa", "mqm_judge", "benchmark_evaluator"),
    )
    issues.extend(custom_issues)

    passed = not issues and custom_passed
    return {"status": "passed" if passed else "failed", "passed": passed, "issues": issues}
