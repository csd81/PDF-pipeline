from __future__ import annotations
from typing import Any
from . import build_validator, md_validator


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    build_res = res.get("build") if isinstance(res.get("build"), dict) else res
    issues.extend(build_validator.validate_page(build_res, page).get("issues", []))
    md = res.get("md")
    if isinstance(md, dict):
        issues.extend(md_validator.validate_page(md, page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if "build" in res and not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "export_failed")}]}
    issues: list[dict[str, Any]] = []
    build_res = res.get("build") if isinstance(res.get("build"), dict) else res
    issues.extend(build_validator.validate(build_res).get("issues", []))
    if isinstance(res.get("md"), dict):
        issues.extend(md_validator.validate(res["md"]).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
