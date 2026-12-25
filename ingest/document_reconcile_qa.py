from __future__ import annotations
from typing import Any


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    for item in res["doc"].get("unresolved", []):
        if item.get("page") == pno:
            issues.append({"code": "page_unresolved_discrepancy", "page": pno, "detail": item.get("code")})
    objects = page.get("objects", [])
    if not isinstance(objects, list):
        issues.append({"code": "objects_missing", "page": pno})
    else:
        for obj in objects:
            if not isinstance(obj, dict) or not obj.get("id"):
                issues.append({"code": "object_missing_id", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    doc = res["doc"]
    issues: list[dict[str, Any]] = []
    if not doc.get("pages"):
        issues.append({"code": "reconcile_empty"})
    if doc.get("unresolved"):
        issues.append({"code": "unresolved_discrepancies", "count": len(doc["unresolved"])})
    for item in doc.get("discrepancies", []):
        if item.get("resolution") in (None, "", "unresolved"):
            issues.append({"code": "unresolved_discrepancy", "page": item.get("page")})
    expected = [p["page"] for p in res["extracted"].get("pages", [])]
    actual = [p.get("page") for p in doc.get("pages", [])]
    if expected != actual:
        issues.append({"code": "content_coverage_failed"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
