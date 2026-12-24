from __future__ import annotations
from typing import Any

def evaluate_page(page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    seen: set[str] = set()
    for obj in page.get("objects", []) or []:
        oid = obj.get("id") if isinstance(obj, dict) else None
        if oid in seen:
            issues.append({"code": "duplicate_object_id", "page": pno, "id": oid})
        seen.add(oid)
        if isinstance(obj, dict) and obj.get("page") != pno:
            issues.append({"code": "ownership_violation", "page": pno, "id": oid})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(model: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    if model.get("page_count", 0) != len(model.get("pages", [])) or model.get("page_count", 0) <= 0:
        issues.append({"code": "model_qa_failed"})
    pages = [p.get("page") for p in model.get("pages", [])]
    if (not pages or any(not isinstance(p, int) or isinstance(p, bool) or p < 1 for p in pages)
            or pages != sorted(set(pages))):
        issues.append({"code": "non_sequential_pages"})
    for p in model.get("pages", []):
        for o in p.get("objects", []):
            if o.get("page") != p.get("page"):
                issues.append({"code": "ownership_violation", "id": o.get("id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
