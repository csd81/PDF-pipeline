"""Composed structural validator for the unified ingest stage."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import extract_validator as p1_val
from . import vision_validator as p2_val
from . import document_model_validator as model_validator
from . import document_validator as p3_val
from . import reconstruct_validator as p4_val
from . import verify_rich_validator as rich_validator, verify_ocr_validator as verify_validator


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(model_validator.validate_page(page).get("issues", []))
    if res.get("mode") in {"pdf", "pdf_strict"}:
        pno = page.get("page")
        for vis_page in res.get("p2", {}).get("doc", {}).get("pages", []):
            if vis_page.get("page") != pno:
                continue
            ext_page = next(
                (
                    p for p in res.get("p1", {}).get("extract", {}).get("doc", {}).get("pages", [])
                    if p.get("page") == pno
                ),
                None,
            )
            if ext_page is not None:
                issues.extend(p2_val.validate_page(res.get("p2", {}), vis_page, ext_page).get("issues", []))
        issues.extend(p3_val.validate_page(res.get("p3", {}), page).get("issues", []))
        if res.get("strict"):
            issues.extend(p4_val.validate_page(res.get("p4", {}), page).get("issues", []))
            issues.extend(verify_validator.validate_page(res.get("p5", {}), page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        issue: dict[str, Any] = {"code": res.get("error", "ingest_failed")}
        if res.get("compile_error"):
            issue["message"] = str(res["compile_error"])[:300]
        return {"status": "failed", "passed": False, "issues": [issue]}
    if res.get("mode") == "digital":
        return model_validator.validate(
            res.get("doc", {}),
            {
                "roundtrip_ok": res.get("roundtrip_ok", False),
                "project": res.get("project"),
                "asset_dir": res.get("out_dir"),
            },
        )
    issues: list[dict[str, Any]] = []
    issues.extend(p1_val.validate(res.get("p1", {})).get("issues", []))
    issues.extend(p2_val.validate(res.get("p2", {})).get("issues", []))
    issues.extend(p3_val.validate(res.get("p3", {})).get("issues", []))
    model_issues = model_validator.validate(
        res.get("doc", {}),
        {
            "roundtrip_ok": res.get("roundtrip_ok", True),
            "project": res.get("project"),
            "asset_dir": (Path(res["out_dir"]) / "assets") if res.get("out_dir") else None,
        },
    ).get("issues", [])
    for issue in model_issues:
        if issue not in issues:
            issues.append(issue)
    if res.get("strict"):
        issues.extend(p4_val.validate(res.get("p4", {})).get("issues", []))
        issues.extend(verify_validator.validate(res.get("p5", {})).get("issues", []))
        rich = res.get("rich") or {}
        if rich.get("doc") and rich.get("model") and rich.get("lock"):
            issues.extend(rich_validator.validate(rich).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
