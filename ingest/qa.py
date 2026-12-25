"""Composed QA evaluator for the unified ingest stage."""
from __future__ import annotations

from typing import Any

from . import extract_qa as p1_qa
from . import vision_qa as p2_qa
from . import document_model_qa as model_qa
from . import document_qa as p3_qa
from . import reconstruct_qa as p4_qa
from . import verify_rich_qa as rich_qa, verify_ocr_qa as verify_qa


def evaluate_page(
    res: dict[str, Any], page: dict[str, Any], config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(model_qa.evaluate_page(page).get("issues", []))
    if res.get("mode") in {"pdf", "pdf_strict"}:
        issues.extend(p3_qa.evaluate_page(res.get("p3", {}), page).get("issues", []))
        if res.get("strict"):
            issues.extend(p4_qa.evaluate_page(res.get("p4", {}), page, config).get("issues", []))
            issues.extend(verify_qa.evaluate_page(res.get("p5", {}), page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(
    res: dict[str, Any], config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed", "passed": False,
            "issues": [{"code": res.get("error", "ingest_qa_failed")}],
        }
    if res.get("mode") == "digital":
        return model_qa.evaluate(res.get("doc", {}))
    issues: list[dict[str, Any]] = []
    issues.extend(p1_qa.evaluate(res.get("p1", {})).get("issues", []))
    issues.extend(p2_qa.evaluate(res.get("p2", {})).get("issues", []))
    issues.extend(p3_qa.evaluate(res.get("p3", {})).get("issues", []))
    if res.get("strict"):
        issues.extend(p4_qa.evaluate(res.get("p4", {}), config).get("issues", []))
        issues.extend(verify_qa.evaluate(res.get("p5", {})).get("issues", []))
        rich = res.get("rich") or {}
        if rich.get("doc") and rich.get("model") and rich.get("lock"):
            issues.extend(rich_qa.evaluate(rich).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
