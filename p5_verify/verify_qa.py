from __future__ import annotations
from typing import Any
from p0_core.io_utils import read_json

def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not res.get("passed"):
        issues.append({"code": res.get("error") or "lock_qa_failed", "page": pno})
    else:
        lock = res.get("lock") or {}
        if lock.get("verified_objects") != lock.get("object_count"):
            issues.append({"code": "object_verification_count_mismatch", "page": pno})
        if not isinstance(page.get("objects", []), list):
            issues.append({"code": "page_objects_missing", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "lock_qa_failed"}]}
    lock = res["lock"]
    issues: list[dict[str, Any]] = []
    if not lock.get("lock_id"):
        issues.append({"code": "missing_lock_id"})
    if lock.get("verified_objects") != lock.get("object_count"):
        issues.append({"code": "object_verification_count_mismatch"})
    try:
        locked = read_json(res["locked_model"])
        if locked != res["model"]:
            issues.append({"code": "locked_model_content_mismatch"})
    except (OSError, ValueError):
        issues.append({"code": "locked_model_unreadable"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
