from __future__ import annotations

from core.geometry import is_number as _is_number
from pathlib import Path
from typing import Any


def validate_page(res: dict[str, Any], page: dict[str, Any], extracted_page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if pno != extracted_page.get("page"):
        issues.append({"code": "page_correspondence_mismatch", "page": pno})
    snapshot = page.get("snapshot")
    if snapshot is not None or page.get("vision_used"):
        if not isinstance(snapshot, str) or not snapshot:
            issues.append({"code": "missing_snapshot_reference", "page": pno})
        else:
            snapshot_path = Path(res.get("snapshot_root", "")) / snapshot
            if not snapshot_path.is_file():
                issues.append({"code": "missing_snapshot", "page": pno})
            elif not snapshot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
                issues.append({"code": "invalid_snapshot_png", "page": pno})
    sha = page.get("snapshot_sha256")
    if sha is not None and (not isinstance(sha, str) or len(sha) != 64):
        issues.append({"code": "invalid_snapshot_sha256", "page": pno})
    for key in ("snapshot_width_px", "snapshot_height_px", "snapshot_dpi"):
        value = page.get(key)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            issues.append({"code": f"invalid_{key}", "page": pno})
    regions = page.get("regions")
    if not isinstance(regions, list):
        issues.append({"code": "regions_not_list", "page": pno})
        regions = []
    seen: set[str] = set()
    width = float(extracted_page.get("width") or 0)
    height = float(extracted_page.get("height") or 0)
    for region in regions:
        if not isinstance(region, dict):
            issues.append({"code": "invalid_region", "page": pno})
            continue
        rid = region.get("id")
        if not isinstance(rid, str) or not rid or rid in seen:
            issues.append({"code": "invalid_or_duplicate_region_id", "page": pno, "id": rid})
        seen.add(str(rid))
        if not isinstance(region.get("kind"), str) or not region.get("kind"):
            issues.append({"code": "invalid_region_kind", "page": pno, "id": rid})
        if not isinstance(region.get("text", ""), str):
            issues.append({"code": "invalid_region_text", "page": pno, "id": rid})
        bbox = region.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(_is_number(v) for v in bbox):
            issues.append({"code": "invalid_region_bbox", "page": pno, "id": rid})
        elif bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            issues.append({"code": "inverted_region_bbox", "page": pno, "id": rid})
        elif width and height and (bbox[0] < -1 or bbox[1] < -1 or bbox[2] > width + 1 or bbox[3] > height + 1):
            issues.append({"code": "region_bbox_out_of_bounds", "page": pno, "id": rid})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        issue: dict[str, Any] = {"code": res.get("error", "vision_failed")}
        if "page" in res:
            issue["page"] = res["page"]
        return {"status": "failed", "passed": False, "issues": [issue]}
    doc = res["doc"]
    extracted = res["extracted"]
    issues: list[dict[str, Any]] = list(res.get("verification_issues") or [])
    ext_pages = {p["page"]: p for p in extracted.get("pages", [])}
    if not doc.get("pages"):
        issues.append({"code": "vision_no_pages"})
    if doc.get("page_count") != len(doc.get("pages", [])) or len(doc.get("pages", [])) != len(ext_pages):
        issues.append({"code": "vision_coverage_failed"})
    seen_ids: set[str] = set()
    for page in doc.get("pages", []):
        ext_page = ext_pages.get(page.get("page"))
        if ext_page is None:
            issues.append({"code": "unexpected_page", "page": page.get("page")})
            continue
        report = validate_page(res, page, ext_page)
        for issue in report["issues"]:
            if issue.get("code") == "invalid_or_duplicate_region_id" and issue.get("id") in seen_ids:
                issue = {**issue, "code": "duplicate_region_id_across_pages"}
            if issue.get("id") is not None:
                seen_ids.add(str(issue.get("id")))
            issues.append(issue)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
