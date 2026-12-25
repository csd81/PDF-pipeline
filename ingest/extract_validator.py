from __future__ import annotations
from typing import Any
from . import extract_ingest_validator as ingest_validator, extract_native_validator as native_validator


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    ingest_res = res.get("ingest", {})
    extract_res = res.get("extract", {})
    issues.extend(ingest_validator.validate_page(ingest_res, page).get("issues", []))
    native_page = None
    for item in extract_res.get("doc", {}).get("pages", []):
        if item.get("page") == page.get("page"):
            native_page = item
            break
    if native_page is not None:
        issues.extend(native_validator.validate_page(extract_res, native_page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "extract_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(ingest_validator.validate(res["ingest"]).get("issues", []))
    issues.extend(native_validator.validate(res["extract"]).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
