from __future__ import annotations
from typing import Any
from . import document_reconcile_qa as reconcile_qa, document_model_qa as model_qa


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    rec = res.get("reconcile", {})
    rec_doc = rec.get("doc", {})
    for item in rec_doc.get("pages", []):
        if item.get("page") == page.get("page"):
            issues.extend(reconcile_qa.evaluate_page(rec, item).get("issues", []))
            break
    issues.extend(model_qa.evaluate_page(page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "document_qa_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(reconcile_qa.evaluate(res.get("reconcile", {})).get("issues", []))
    issues.extend(model_qa.evaluate(res.get("doc", {})).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
