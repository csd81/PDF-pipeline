from __future__ import annotations
from typing import Any
from p0_core.io_utils import canonical_json_hash, sha256_file

def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not res.get("passed"):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "verification_failed", "page": pno}]}
    lock = res.get("lock") or {}
    if not lock.get("lock_id"):
        issues.append({"code": "missing_lock_id", "page": pno})
    objects = page.get("objects", [])
    if not isinstance(objects, list):
        issues.append({"code": "page_objects_invalid", "page": pno})
    else:
        seen: set[str] = set()
        for obj in objects:
            oid = obj.get("id") if isinstance(obj, dict) else None
            if not oid or oid in seen:
                issues.append({"code": "invalid_page_object_id", "page": pno, "id": oid})
            seen.add(str(oid))
        if lock.get("verified_objects") is not None and lock.get("object_count", 0) < len(objects):
            issues.append({"code": "verified_object_count_too_low", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        issue: dict[str, Any] = {"code": res.get("error") or "verification_failed"}
        if res.get("missing"):
            issue["missing"] = res["missing"]
        if res.get("missing_math"):
            issue["missing_math"] = res["missing_math"]
        return {"status": "failed", "passed": False, "issues": [issue]}
    issues: list[dict[str, Any]] = []
    lock = res["lock"]
    locked_model = res["locked_model"]
    if not lock.get("lock_id"):
        issues.append({"code": "missing_lock_id"})
    else:
        unsigned = {k: v for k, v in lock.items() if k != "lock_id"}
        if canonical_json_hash(unsigned) != lock["lock_id"]:
            issues.append({"code": "lock_id_mismatch"})
    if lock.get("status") != "passed":
        issues.append({"code": "lock_status_not_passed"})
    if lock.get("missing_objects"):
        issues.append({"code": "lock_has_missing_objects"})
    if not locked_model.is_file():
        issues.append({"code": "missing_locked_model"})
    else:
        if sha256_file(locked_model) != lock.get("document_model_sha256"):
            issues.append({"code": "lock_hash_mismatch"})
        if locked_model.stat().st_mode & 0o222:
            issues.append({"code": "locked_model_writable"})
    if sha256_file(res["src_model"]) != lock.get("document_model_sha256"):
        issues.append({"code": "source_model_changed_since_lock"})
    if sha256_file(res["rec_pdf"]) != lock.get("reconstruction_pdf_sha256"):
        issues.append({"code": "reconstruction_hash_mismatch"})
    if sha256_file(res["source_pdf"]) != lock.get("source_pdf_sha256"):
        issues.append({"code": "source_pdf_hash_mismatch"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
