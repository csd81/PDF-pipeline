from __future__ import annotations
from typing import Any
from . import verify_ocr_validator as verify_validator, verify_rich_validator as rich_validator


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(verify_validator.validate_page(res.get("verify", {}), page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "verify_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(verify_validator.validate(res.get("verify", {})).get("issues", []))
    issues.extend(rich_validator.validate(res.get("rich", {})).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
