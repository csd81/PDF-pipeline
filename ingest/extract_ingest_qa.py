from __future__ import annotations
from typing import Any


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    inventory_pages = {p.get("page") for p in res.get("inventory", {}).get("pages", []) if isinstance(p, dict)}
    if page.get("page") not in inventory_pages:
        issues.append({"code": "unexpected_page", "page": page.get("page")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    ok = bool(res.get("passed") and res.get("inventory", {}).get("page_count", 0) >= 1)
    issues: list[dict[str, Any]] = []
    if not ok:
        issues.append({"code": "ingest_qa_failed"})
    elif res.get("inventory", {}).get("archive_hash_verified") is not True:
        issues.append({"code": "archive_hash_not_verified"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
