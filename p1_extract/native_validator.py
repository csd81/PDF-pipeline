from __future__ import annotations

from p0_core.geometry import is_number as _is_number
from typing import Any


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not isinstance(pno, int) or pno < 1:
        issues.append({"code": "invalid_page_number", "page": pno})
    if not _is_number(page.get("width")) or float(page.get("width", 0)) <= 0:
        issues.append({"code": "invalid_page_width", "page": pno})
    if not _is_number(page.get("height")) or float(page.get("height", 0)) <= 0:
        issues.append({"code": "invalid_page_height", "page": pno})
    inv_pages = {p.get("page"): p for p in res.get("inventory", {}).get("pages", [])}
    ref = inv_pages.get(pno)
    if ref is not None and not issues:
        if abs(float(page["width"]) - float(ref["width"])) > 0.5 or abs(float(page["height"]) - float(ref["height"])) > 0.5:
            issues.append({"code": "page_geometry_mismatch", "page": pno})
    if "rotation" in page and (not isinstance(page.get("rotation"), int) or isinstance(page.get("rotation"), bool)):
        issues.append({"code": "invalid_page_rotation", "page": pno})
    links = page.get("links")
    if links is not None:
        if not isinstance(links, list):
            issues.append({"code": "links_not_list", "page": pno})
        else:
            for link in links:
                if not isinstance(link, dict):
                    issues.append({"code": "invalid_link_record", "page": pno})
                    continue
                bbox = link.get("bbox")
                if bbox is not None and (not isinstance(bbox, list) or len(bbox) != 4
                                         or not all(_is_number(v) for v in bbox)):
                    issues.append({"code": "invalid_link_bbox", "page": pno})
    blocks = page.get("blocks")
    if not isinstance(blocks, list):
        issues.append({"code": "blocks_not_list", "page": pno})
        blocks = []
    fonts = page.get("fonts")
    if not isinstance(fonts, list):
        issues.append({"code": "fonts_not_list", "page": pno})
        fonts = []
    elif any(not isinstance(font, str) or not font.strip() for font in fonts):
        issues.append({"code": "invalid_font_name", "page": pno})
    elif len(fonts) != len(set(fonts)):
        issues.append({"code": "duplicate_font_entry", "page": pno})
    if blocks and not fonts:
        issues.append({"code": "font_inventory_missing_for_text", "page": pno})
    coverage = page.get("coverage")
    if isinstance(coverage, dict):
        if coverage.get("text_block_count") != len(blocks):
            issues.append({"code": "text_coverage_count_mismatch", "page": pno})
        if coverage.get("font_count") != len(fonts):
            issues.append({"code": "font_coverage_count_mismatch", "page": pno})
    width = float(page.get("width") or 0)
    height = float(page.get("height") or 0)
    images = page.get("images", [])
    if not isinstance(images, list):
        issues.append({"code": "images_not_list", "page": pno})
        images = []
    if isinstance(coverage, dict):
        if coverage.get("image_count") != len(images):
            issues.append({"code": "visual_coverage_count_mismatch", "page": pno})
        for flag in ("text_complete", "visual_complete", "font_complete"):
            if coverage.get(flag) is not True:
                issues.append({"code": f"{flag.replace('_complete', '')}_coverage_incomplete", "page": pno})
    else:
        issues.append({"code": "coverage_record_missing", "page": pno})
    for image in images:
        if not isinstance(image, dict):
            issues.append({"code": "invalid_image_asset", "page": pno})
            continue
        aid = image.get("id")
        if not isinstance(aid, str) or not aid:
            issues.append({"code": "invalid_image_id", "page": pno})
        if not isinstance(image.get("sha256"), str) or len(image.get("sha256", "")) != 64:
            issues.append({"code": "invalid_asset_sha256", "page": pno, "id": aid})
        bbox = image.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(_is_number(v) for v in bbox):
            issues.append({"code": "invalid_image_bbox", "page": pno, "id": aid})
        else:
            if width and height and (bbox[0] < -1 or bbox[1] < -1 or bbox[2] > width + 1 or bbox[3] > height + 1):
                issues.append({"code": "image_bbox_out_of_bounds", "page": pno, "id": aid})
    seen: set[str] = set()
    for block in blocks:
        if not isinstance(block, dict):
            issues.append({"code": "invalid_block", "page": pno})
            continue
        bid = block.get("id")
        if not isinstance(bid, str) or not bid or bid in seen:
            issues.append({"code": "invalid_or_duplicate_block_id", "page": pno, "id": bid})
        seen.add(str(bid))
        if not isinstance(block.get("text"), str):
            issues.append({"code": "invalid_block_text", "page": pno, "id": bid})
        bbox = block.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(_is_number(v) for v in bbox):
            issues.append({"code": "invalid_block_bbox", "page": pno, "id": bid})
        elif bbox[2] < bbox[0] or bbox[3] < bbox[1]:
            issues.append({"code": "inverted_block_bbox", "page": pno, "id": bid})
        elif width and height and (bbox[0] < -1 or bbox[1] < -1 or bbox[2] > width + 1 or bbox[3] > height + 1):
            issues.append({"code": "block_bbox_out_of_bounds", "page": pno, "id": bid})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error", "extract_failed")}]}
    doc = res["doc"]
    issues: list[dict[str, Any]] = []
    inv = res.get("inventory", {})
    expected_pages = inv.get("selected_pages") or [p.get("page") for p in inv.get("pages", [])]
    expected_count = len(expected_pages)
    if not doc.get("pages"):
        issues.append({"code": "no_extracted_pages"})
    if "extraction_errors" in doc and not isinstance(doc.get("extraction_errors"), list):
        issues.append({"code": "extraction_errors_not_list"})
    if "pdf_metadata" in doc and not isinstance(doc.get("pdf_metadata"), dict):
        issues.append({"code": "pdf_metadata_not_object"})
    if doc.get("page_count") != len(doc.get("pages", [])):
        issues.append({"code": "page_count_mismatch"})
    if len(doc.get("pages", [])) != expected_count:
        issues.append({"code": "inventory_page_count_mismatch", "expected": expected_count, "actual": len(doc.get("pages", []))})
    if [p.get("page") for p in doc.get("pages", [])] != sorted(expected_pages):
        issues.append({"code": "selected_page_coverage_mismatch"})
    summary = doc.get("coverage")
    if isinstance(summary, dict):
        pages_list = doc.get("pages", [])
        if summary.get("page_count") != len(pages_list):
            issues.append({"code": "coverage_page_count_mismatch"})
        if summary.get("text_block_count") != sum(len(p.get("blocks", [])) for p in pages_list):
            issues.append({"code": "coverage_text_total_mismatch"})
        if summary.get("image_count") != sum(len(p.get("images", [])) for p in pages_list):
            issues.append({"code": "coverage_image_total_mismatch"})
        if summary.get("font_count") != sum(len(p.get("fonts", [])) for p in pages_list):
            issues.append({"code": "coverage_font_total_mismatch"})
    seen_ids: set[str] = set()
    for page in doc.get("pages", []):
        page_report = validate_page(res, page)
        for issue in page_report["issues"]:
            if issue.get("code") in {"invalid_or_duplicate_block_id"}:
                if issue.get("id") in seen_ids:
                    issue = {**issue, "code": "duplicate_block_id_across_pages"}
                seen_ids.add(str(issue.get("id")))
            issues.append(issue)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
