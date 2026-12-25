from __future__ import annotations
from typing import Any


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    objects = page.get("objects")
    if not isinstance(objects, list):
        issues.append({"code": "page_objects_missing", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    doc = res["doc"]
    issues: list[dict[str, Any]] = []
    stats = doc.get("stats", {})
    pages = doc.get("pages", [])
    objects = [o for p in pages for o in p.get("objects", [])]
    if stats.get("page_count") != len(pages):
        issues.append({"code": "page_count_mismatch"})
    if stats.get("object_count") != len(objects):
        issues.append({"code": "object_count_mismatch"})
    verification = res.get("pdf_verification") or {}
    if res.get("pdf_status") == "published":
        if not verification.get("verified"):
            issues.append({"code": "published_pdf_unverified", "error": verification.get("error", "")})
        if verification.get("layout_issues"):
            issues.append({"code": "published_pdf_layout_issues", "count": len(verification["layout_issues"])})
        if verification.get("missing_diacritics"):
            issues.append({"code": "published_pdf_missing_diacritics"})
        if verification.get("tofu"):
            issues.append({"code": "published_pdf_missing_glyph"})
    elif res.get("pdf_mode") == "required":
        issues.append({"code": "required_pdf_missing", "pdf_status": res.get("pdf_status")})
    expansion = res.get("expansion") or {}
    if expansion.get("exceeded"):
        issues.append({"code": "expansion_budget_exceeded", "count": len(expansion["exceeded"])})
    return {
        "status": "passed" if not issues else "failed",
        "passed": not issues,
        "issues": issues,
        "measurements": {
            "document_expansion_ratio": expansion.get("document_ratio"),
            "max_expansion_ratio": expansion.get("max_ratio"),
            "pdf_font_count": len(verification.get("fonts", [])),
        },
    }
