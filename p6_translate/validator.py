from __future__ import annotations
from typing import Any
from p0_core.numeric_validation import numeric__equal
from p0_core.pre_translation import check_protected_and_glossary
from p0_core.quality_adapter import quality_hard_issues


def validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "translation_failed"}]}
    cfg = config or {}
    source_lang = str(cfg.get("source_language") or "en")
    target_lang = str(cfg.get("target_language") or "hu")
    issues: list[dict[str, Any]] = []
    src_ids = [s["segment_id"] for s in res["rich"]["segments"]]
    tgt_ids = [s["segment_id"] for s in res["doc"]["segments"]]
    if src_ids != tgt_ids:
        issues.append({"code": "segment_id_mismatch"})
    content_segments = [s for s in res["doc"]["segments"] if not s.get("furniture")]
    for s in content_segments:
        if s["source_text"].strip() and not s["target_text"].strip():
            issues.append({"code": "empty_translation", "id": s["segment_id"]})
    # Pure offline mock skeleton (no translator callable) emits placeholder targets
    # such as "[HU] <source>"; translation-fidelity gates are not meaningful for them.
    pure_mock = bool(cfg.get("mock_mode")) and not callable(cfg.get("translator"))
    if not pure_mock:
        for s in content_segments:
            if not numeric__equal(s["source_text"], s["target_text"], source_lang=source_lang, target_lang=target_lang):
                issues.append({"code": "numeric_mismatch", "id": s["segment_id"]})
        effective_glossary = res.get("glossary") or res.get("doc", {}).get("glossary") or cfg.get("glossary")
        issues.extend(
            check_protected_and_glossary(
                content_segments,
                glossary=effective_glossary,
                decisions=res.get("decisions"),
            )
        )
        issues.extend(quality_hard_issues(
            content_segments, cfg, source_language=source_lang, target_language=target_lang,
            decisions=res.get("decisions"),
        ))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
