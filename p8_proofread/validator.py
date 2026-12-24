from __future__ import annotations
from typing import Any
from p0_core.numeric_validation import numeric__equal
from p0_core.pre_translation import check_protected_and_glossary, extract_protected_tokens
from p0_core.semantic_qa import negation_mismatch
from p0_core.quality_adapter import quality_hard_issues


def validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "proofread_failed"}]}
    cfg = config or {}
    doc = res["doc"]
    source_lang = str(doc.get("source_language") or cfg.get("source_language") or "en")
    target_lang = str(doc.get("target_language") or cfg.get("target_language") or "hu")
    issues: list[dict[str, Any]] = []
    trans_ids = [s["segment_id"] for s in res["trans"]["segments"]]
    doc_ids = [s["segment_id"] for s in doc["segments"]]
    if trans_ids != doc_ids:
        issues.append({"code": "segment_id_mismatch"})
    content_segments = [s for s in doc["segments"] if not s.get("furniture")]
    trans_by_id = {str(t.get("segment_id") or ""): t for t in res["trans"].get("segments", []) if isinstance(t, dict)}
    pure_mock = (
        bool(cfg.get("mock_mode"))
        and not callable(cfg.get("proofreader"))
        and not callable(cfg.get("translator"))
    )
    for s in content_segments:
        if s["segment_id"] in res["decisions"] and s["target_text"] != res["decisions"][s["segment_id"]]:
            issues.append({"code": "human_decision_overwritten", "id": s["segment_id"]})
        if s["source_text"].strip() and not s["target_text"].strip():
            issues.append({"code": "empty_translation", "id": s["segment_id"]})
        if pure_mock:
            continue
        if not numeric__equal(s["source_text"], s["target_text"], source_lang=source_lang, target_lang=target_lang):
            issues.append({"code": "numeric_mismatch", "id": s["segment_id"]})
        prior = trans_by_id.get(str(s["segment_id"]) or "")
        prior_target = str(prior.get("target_text") or "") if prior else ""
        if prior_target and prior_target != s["target_text"]:
            if not numeric__equal(prior_target, s["target_text"], source_lang=target_lang, target_lang=target_lang):
                issues.append({"code": "proofread_numeric_regression", "id": s["segment_id"]})
            if negation_mismatch(prior_target, s["target_text"], target_lang, target_lang):
                issues.append({"code": "proofread_negation_regression", "id": s["segment_id"]})
            for token in extract_protected_tokens(prior_target):
                raw_token = str(token.get("token") or "")
                if raw_token and raw_token not in s["target_text"]:
                    issues.append({"code": "proofread_protected_regression", "id": s["segment_id"], "token": raw_token})
                    break
    if not pure_mock:
        effective_glossary = (
            res.get("trans", {}).get("glossary") or doc.get("glossary") or cfg.get("glossary")
        )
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
