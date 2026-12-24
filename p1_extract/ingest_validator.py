from __future__ import annotations
from typing import Any
from p0_core.io_utils import sha256_file


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not isinstance(pno, int) or pno < 1:
        issues.append({"code": "invalid_page_number", "page": pno})
    for key in ("width", "height"):
        value = page.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or float(value) <= 0:
            issues.append({"code": f"invalid_page_{key}", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error", "ingest_failed")}]}
    inv = res["inventory"]
    issues = []
    if inv.get("page_count", 0) < 1:
        issues.append({"code": "empty_pdf"})
    if not inv.get("source_sha256"):
        issues.append({"code": "missing_hash"})
    input_hash = inv.get("input_sha256") or inv.get("source_sha256")
    archived = res.get("archived")
    actual_hash = sha256_file(archived) if archived and archived.is_file() else ""
    if not actual_hash or actual_hash != input_hash:
        issues.append({"code": "archive_hash_mismatch"})
    if inv.get("archived_sha256") and inv.get("archived_sha256") != input_hash:
        issues.append({"code": "inventory_archive_hash_mismatch"})
    pages = inv.get("pages", [])
    if len(pages) != inv.get("page_count"):
        issues.append({"code": "inventory_page_count_mismatch"})
    numbers = [p.get("page") for p in pages if isinstance(p, dict)]
    if numbers != list(range(1, len(pages) + 1)):
        issues.append({"code": "inventory_pages_non_sequential"})
    selected = inv.get("selected_pages")
    if selected is not None:
        if (not isinstance(selected, list) or not selected
                or any(not isinstance(p, int) or isinstance(p, bool) or p not in numbers for p in selected)
                or selected != sorted(set(selected))):
            issues.append({"code": "invalid_selected_pages"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
