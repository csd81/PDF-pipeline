from __future__ import annotations
from typing import Any
from . import verify_ocr_qa as verify_qa, verify_rich_qa as rich_qa


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(verify_qa.evaluate_page(res.get("verify", {}), page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "verify_qa_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(verify_qa.evaluate(res.get("verify", {})).get("issues", []))
    issues.extend(rich_qa.evaluate(res.get("rich", {})).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
