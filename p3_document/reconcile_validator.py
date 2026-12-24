from __future__ import annotations

from p0_core.geometry import is_number as _is_number
from typing import Any


def validate_page(res: dict[str, Any], page: dict[str, Any], extracted_page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if pno != extracted_page.get("page"):
        issues.append({"code": "page_mismatch", "page": pno})
    objects = page.get("objects")
    if not isinstance(objects, list):
        issues.append({"code": "objects_not_list", "page": pno})
        objects = []
    width = float(page.get("width") or 0)
    height = float(page.get("height") or 0)
    seen: set[str] = set()
    for obj in objects:
        if not isinstance(obj, dict):
            issues.append({"code": "invalid_object", "page": pno})
            continue
        oid = obj.get("id")
        if not isinstance(oid, str) or not oid or oid in seen:
            issues.append({"code": "invalid_or_duplicate_object_id", "page": pno, "id": oid})
        seen.add(str(oid))
        if not isinstance(obj.get("kind"), str) or not obj.get("kind"):
            issues.append({"code": "invalid_object_kind", "page": pno, "id": oid})
        if not isinstance(obj.get("text", ""), str):
            issues.append({"code": "invalid_object_text", "page": pno, "id": oid})
        bbox = obj.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(_is_number(v) for v in bbox):
            issues.append({"code": "invalid_object_bbox", "page": pno, "id": oid})
        elif bbox[2] < bbox[0] or bbox[3] < bbox[1]:
            issues.append({"code": "inverted_object_bbox", "page": pno, "id": oid})
        elif width and height and (bbox[0] < -1 or bbox[1] < -1 or bbox[2] > width + 1 or bbox[3] > height + 1):
            issues.append({"code": "object_bbox_out_of_bounds", "page": pno, "id": oid})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    doc = res["doc"]
    ext_pages = {p["page"]: p for p in res["extracted"].get("pages", [])}
    issues: list[dict[str, Any]] = []
    if not doc.get("pages"):
        issues.append({"code": "reconcile_empty"})
    if doc.get("page_count") != len(doc.get("pages", [])) or len(doc.get("pages", [])) != len(ext_pages):
        issues.append({"code": "reconcile_page_coverage_failed"})
    for item in doc.get("unresolved", []):
        issues.append({"code": "unresolved_discrepancy", **{k: v for k, v in item.items() if k != "code"}, "detail": item.get("code")})
    for page in doc.get("pages", []):
        ext_page = ext_pages.get(page.get("page"))
        if ext_page is None:
            issues.append({"code": "unexpected_page", "page": page.get("page")})
            continue
        issues.extend(validate_page(res, page, ext_page)["issues"])
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
