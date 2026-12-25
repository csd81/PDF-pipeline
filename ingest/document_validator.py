from __future__ import annotations
from typing import Any
from . import document_reconcile_validator as reconcile_validator, document_model_validator as model_validator


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    rec = res.get("reconcile", {})
    rec_doc = rec.get("doc", {})
    extracted_by_page = {p.get("page"): p for p in rec.get("extracted", {}).get("pages", [])}
    rec_page = None
    for item in rec_doc.get("pages", []):
        if item.get("page") == page.get("page"):
            rec_page = item
            break
    if rec_page is not None and page.get("page") in extracted_by_page:
        issues.extend(
            reconcile_validator.validate_page(rec, rec_page, extracted_by_page[page.get("page")]).get("issues", [])
        )
    issues.extend(model_validator.validate_page(page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "document_failed")}]}
    issues: list[dict[str, Any]] = []
    rec = res.get("reconcile", {})
    issues.extend(reconcile_validator.validate(rec).get("issues", []))
    model_res = res.get("model", {})
    issues.extend(model_validator.validate(
        res.get("doc", {}),
        {
            "roundtrip_ok": res.get("roundtrip_ok", False),
            "project": res.get("project"),
            "asset_dir": res.get("asset_dir"),
        },
    ).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
