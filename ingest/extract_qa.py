from __future__ import annotations
from typing import Any
from . import extract_ingest_qa as ingest_qa, extract_native_qa as native_qa


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(ingest_qa.evaluate_page(res.get("ingest", {}), page).get("issues", []))
    native_page = None
    for item in res.get("extract", {}).get("doc", {}).get("pages", []):
        if item.get("page") == page.get("page"):
            native_page = item
            break
    if native_page is not None:
        issues.extend(native_qa.evaluate_page(res["extract"], native_page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "extract_qa_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(ingest_qa.evaluate(res["ingest"]).get("issues", []))
    issues.extend(native_qa.evaluate(res["extract"]).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
