"""Live deterministic validation for reviewer drafts backed by core."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.numeric_validation import numeric__equal
from pipeline.pre_translation import check_protected_and_glossary
from pipeline.quality_adapter import quality_hard_issues
from pipeline.semantic_qa import negation_mismatch


def validate_candidate_text(
    *,
    segment_id: str,
    source_text: str,
    candidate_text: str,
    source_language: str = "en",
    target_language: str = "hu",
    glossary: Mapping[str, Any] | None = None,
    terminology_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run fast deterministic pipeline gates on a single reviewer draft."""
    src = str(source_text or "")
    cand = str(candidate_text or "").strip()
    if not cand:
        return {
            "passed": False,
            "issues": [{"code": "empty_translation", "message": "Proposed translation cannot be empty."}],
            "checks": {
                "non_empty": False,
                "numbers": False,
                "protected": False,
                "glossary": False,
                "math_terminology": False,
                "negation": False,
            },
        }

    issues: list[dict[str, Any]] = []

    numbers_ok = numeric__equal(
        src, cand, source_lang=source_language, target_lang=target_language
    )
    if not numbers_ok:
        issues.append({
            "code": "numeric_mismatch",
            "message": "Numeric values differ from the source text.",
        })

    seg = [{"segment_id": segment_id, "source_text": src, "target_text": cand}]
    pg_issues = check_protected_and_glossary(seg, glossary=glossary or {})
    protected_ok = not any(
        i.get("code") in {"protected_token_missing", "named_entity_missing"}
        for i in pg_issues
    )
    glossary_ok = not any(i.get("code") == "glossary_term_missing" for i in pg_issues)
    issues.extend(pg_issues)

    hard_cfg: dict[str, Any] = {"glossary": dict(glossary or {})}
    if terminology_dir is not None:
        hard_cfg["terminology_dir"] = str(terminology_dir)
    hard_issues = quality_hard_issues(
        seg,
        hard_cfg,
        source_language=source_language,
        target_language=target_language,
    )
    math_term_ok = len(hard_issues) == 0
    issues.extend(hard_issues)

    neg_ok = not negation_mismatch(
        src, cand, source_language=source_language, target_language=target_language
    )
    if not neg_ok:
        issues.append({
            "code": "semantic_negation_mismatch",
            "message": "Negation polarity appears to differ from the source sentence.",
        })

    # Deduplicate by (code, token/source_term/message)
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for issue in issues:
        code = str(issue.get("code") or "issue")
        detail = str(
            issue.get("token")
            or issue.get("source_term")
            or issue.get("entity")
            or issue.get("message")
            or ""
        )
        key = (code, detail)
        if key not in seen:
            seen.add(key)
            deduped.append({
                "code": code,
                "message": str(issue.get("message") or detail or code),
                "severity": str(issue.get("severity") or "major"),
            })

    return {
        "passed": len(deduped) == 0,
        "issues": deduped,
        "checks": {
            "non_empty": True,
            "numbers": numbers_ok,
            "protected": protected_ok,
            "glossary": glossary_ok,
            "math_terminology": math_term_ok,
            "negation": neg_ok,
        },
    }


__all__ = ["validate_candidate_text"]
