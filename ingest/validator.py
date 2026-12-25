"""Consolidated structural validator and QA evaluator for the unified ingest stage."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from core.geometry import is_number as _is_number, validate_bbox_on_page
from core.io_utils import canonical_json_hash, read_json, sha256_file
from pipeline.layout_adapter import validate_pdf_layout
from pipeline.pre_translation import extract_protected_tokens



def _bbox_issue(
    bbox: Any, width: float, height: float, *, prefix: str, page: Any,
    item_id: Any = None, strict_positive_area: bool = False,
) -> dict[str, Any] | None:
    err = validate_bbox_on_page(bbox, width, height, strict_positive_area=strict_positive_area)
    if err is None:
        return None
    code = f"{prefix}_bbox_out_of_bounds" if err == "out_of_bounds" else f"{err}_{prefix}_bbox"
    issue: dict[str, Any] = {"code": code, "page": page}
    if item_id is not None:
        issue["id"] = item_id
    return issue

# --- extract_ingest_validator ---
def extract_ingest_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not isinstance(pno, int) or pno < 1:
        issues.append({"code": "invalid_page_number", "page": pno})
    for key in ("width", "height"):
        value = page.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or float(value) <= 0:
            issues.append({"code": f"invalid_page_{key}", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def extract_ingest_val_validate(res: dict[str, Any]) -> dict[str, Any]:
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

# --- extract_ingest_qa ---
def extract_ingest_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    inventory_pages = {p.get("page") for p in res.get("inventory", {}).get("pages", []) if isinstance(p, dict)}
    if page.get("page") not in inventory_pages:
        issues.append({"code": "unexpected_page", "page": page.get("page")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def extract_ingest_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
    ok = bool(res.get("passed") and res.get("inventory", {}).get("page_count", 0) >= 1)
    issues: list[dict[str, Any]] = []
    if not ok:
        issues.append({"code": "ingest_qa_failed"})
    elif res.get("inventory", {}).get("archive_hash_verified") is not True:
        issues.append({"code": "archive_hash_not_verified"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- extract_native_validator ---
def extract_native_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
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
        bbox_err = _bbox_issue(block.get("bbox"), width, height, prefix="block", page=pno, item_id=bid)
        if bbox_err is not None:
            issues.append(bbox_err)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def extract_native_val_validate(res: dict[str, Any]) -> dict[str, Any]:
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
        page_report = extract_native_val_validate_page(res, page)
        for issue in page_report["issues"]:
            if issue.get("code") in {"invalid_or_duplicate_block_id"}:
                if issue.get("id") in seen_ids:
                    issue = {**issue, "code": "duplicate_block_id_across_pages"}
                seen_ids.add(str(issue.get("id")))
            issues.append(issue)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- extract_native_qa ---
def extract_native_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    inv = res.get("inventory", {})
    expected_pages = set(inv.get("selected_pages") or [p.get("page") for p in inv.get("pages", [])])
    if pno not in expected_pages:
        issues.append({"code": "unexpected_page", "page": pno})
    blocks = page.get("blocks", [])
    if not isinstance(blocks, list):
        issues.append({"code": "blocks_missing", "page": pno})
    else:
        for block in blocks:
            text = block.get("text", "") if isinstance(block, dict) else ""
            if "\ufffd" in str(text):
                issues.append({"code": "replacement_character_in_text", "page": pno, "id": block.get("id")})
    out_dir = res.get("out_dir")
    for image in page.get("images", []) or []:
        if not isinstance(image, dict) or not out_dir:
            continue
        asset_path = Path(out_dir) / "assets" / str(image.get("asset_file") or "")
        if not image.get("asset_file") or not asset_path.is_file():
            issues.append({"code": "missing_image_asset_file", "page": pno, "id": image.get("id")})
        elif sha256_file(asset_path) != image.get("sha256"):
            issues.append({"code": "image_asset_hash_mismatch", "page": pno, "id": image.get("id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def extract_native_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error", "extract_qa_failed")}]}
    doc = res["doc"]
    issues: list[dict[str, Any]] = []
    if not doc.get("pages"):
        issues.append({"code": "no_pages_extracted"})
    inv = res.get("inventory", {})
    expected_pages = inv.get("selected_pages") or [p.get("page") for p in inv.get("pages", [])]
    if doc.get("page_count") != len(expected_pages):
        issues.append({"code": "page_count_mismatch"})
    if [p.get("page") for p in doc.get("pages", [])] != sorted(expected_pages):
        issues.append({"code": "selected_page_coverage_mismatch"})
    for page in doc.get("pages", []):
        report = extract_native_qa_evaluate_page(res, page)
        issues.extend(report["issues"])
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- extract_validator ---
def extract_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    ingest_res = res.get("ingest", {})
    extract_res = res.get("extract", {})
    issues.extend(extract_ingest_val_validate_page(ingest_res, page).get("issues", []))
    native_page = None
    for item in extract_res.get("doc", {}).get("pages", []):
        if item.get("page") == page.get("page"):
            native_page = item
            break
    if native_page is not None:
        issues.extend(extract_native_val_validate_page(extract_res, native_page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def extract_val_validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "extract_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(extract_ingest_val_validate(res["ingest"]).get("issues", []))
    issues.extend(extract_native_val_validate(res["extract"]).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- extract_qa ---
def extract_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(extract_ingest_qa_evaluate_page(res.get("ingest", {}), page).get("issues", []))
    native_page = None
    for item in res.get("extract", {}).get("doc", {}).get("pages", []):
        if item.get("page") == page.get("page"):
            native_page = item
            break
    if native_page is not None:
        issues.extend(extract_native_qa_evaluate_page(res["extract"], native_page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def extract_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "extract_qa_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(extract_ingest_qa_evaluate(res["ingest"]).get("issues", []))
    issues.extend(extract_native_qa_evaluate(res["extract"]).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- vision_validator ---
def vision_val_validate_page(res: dict[str, Any], page: dict[str, Any], extracted_page: dict[str, Any]) -> dict[str, Any]:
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
        bbox_err = _bbox_issue(
            region.get("bbox"), width, height, prefix="region", page=pno, item_id=rid, strict_positive_area=True,
        )
        if bbox_err is not None:
            issues.append(bbox_err)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def vision_val_validate(res: dict[str, Any]) -> dict[str, Any]:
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
        report = vision_val_validate_page(res, page, ext_page)
        for issue in report["issues"]:
            if issue.get("code") == "invalid_or_duplicate_region_id" and issue.get("id") in seen_ids:
                issue = {**issue, "code": "duplicate_region_id_across_pages"}
            if issue.get("id") is not None:
                seen_ids.add(str(issue.get("id")))
            issues.append(issue)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- vision_qa ---
def vision_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    snapshot = page.get("snapshot")
    if snapshot is not None or page.get("vision_used"):
        snapshot_path = Path(res.get("snapshot_root", "")) / str(snapshot or "")
        if not snapshot or not snapshot_path.is_file():
            issues.append({"code": "snapshot_missing", "page": pno})
        else:
            try:
                data = snapshot_path.read_bytes()
            except OSError:
                issues.append({"code": "snapshot_unreadable", "page": pno})
                data = b""
            if data and not data.startswith(b"\x89PNG\r\n\x1a\n"):
                issues.append({"code": "snapshot_invalid_png", "page": pno})
            if data:
                expected_sha = page.get("snapshot_sha256")
                if isinstance(expected_sha, str) and expected_sha:
                    if hashlib.sha256(data).hexdigest() != expected_sha:
                        issues.append({"code": "snapshot_hash_mismatch", "page": pno})
                if len(data) >= 24 and data.startswith(b"\x89PNG\r\n\x1a\n"):
                    width_px = int.from_bytes(data[16:20], "big")
                    height_px = int.from_bytes(data[20:24], "big")
                    if page.get("snapshot_width_px") is not None and page.get("snapshot_width_px") != width_px:
                        issues.append({"code": "snapshot_dimensions_mismatch", "page": pno})
                    if page.get("snapshot_height_px") is not None and page.get("snapshot_height_px") != height_px:
                        issues.append({"code": "snapshot_dimensions_mismatch", "page": pno})
    regions = page.get("regions")
    if not isinstance(regions, list):
        issues.append({"code": "regions_not_list", "page": pno})
    else:
        for region in regions:
            if not isinstance(region, dict) or not isinstance(region.get("id"), str) or not region.get("id"):
                issues.append({"code": "region_missing_id", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def vision_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error", "vision_qa_failed")}]}
    doc = res["doc"]
    issues: list[dict[str, Any]] = []
    if not doc.get("pages"):
        issues.append({"code": "vision_no_pages"})
    for page in doc.get("pages", []):
        issues.extend(vision_qa_evaluate_page(res, page)["issues"])
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- document_reconcile_validator ---
def reconcile_val_validate_page(res: dict[str, Any], page: dict[str, Any], extracted_page: dict[str, Any]) -> dict[str, Any]:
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
        bbox_err = _bbox_issue(obj.get("bbox"), width, height, prefix="object", page=pno, item_id=oid)
        if bbox_err is not None:
            issues.append(bbox_err)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def reconcile_val_validate(res: dict[str, Any]) -> dict[str, Any]:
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
        issues.extend(reconcile_val_validate_page(res, page, ext_page)["issues"])
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- document_reconcile_qa ---
def reconcile_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    for item in res["doc"].get("unresolved", []):
        if item.get("page") == pno:
            issues.append({"code": "page_unresolved_discrepancy", "page": pno, "detail": item.get("code")})
    objects = page.get("objects", [])
    if not isinstance(objects, list):
        issues.append({"code": "objects_missing", "page": pno})
    else:
        for obj in objects:
            if not isinstance(obj, dict) or not obj.get("id"):
                issues.append({"code": "object_missing_id", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def reconcile_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
    doc = res["doc"]
    issues: list[dict[str, Any]] = []
    if not doc.get("pages"):
        issues.append({"code": "reconcile_empty"})
    if doc.get("unresolved"):
        issues.append({"code": "unresolved_discrepancies", "count": len(doc["unresolved"])})
    for item in doc.get("discrepancies", []):
        if item.get("resolution") in (None, "", "unresolved"):
            issues.append({"code": "unresolved_discrepancy", "page": item.get("page")})
    expected = [p["page"] for p in res["extracted"].get("pages", [])]
    actual = [p.get("page") for p in doc.get("pages", [])]
    if expected != actual:
        issues.append({"code": "content_coverage_failed"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- document_model_validator ---
def model_val_validate_page(page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not isinstance(pno, int) or pno < 1:
        issues.append({"code": "invalid_page_number", "page": pno})
    width = float(page.get("width") or 0)
    height = float(page.get("height") or 0)
    if width <= 0 or height <= 0:
        issues.append({"code": "invalid_page_geometry", "page": pno})
    for obj in page.get("objects", []) or []:
        oid = obj.get("id") if isinstance(obj, dict) else None
        if not oid:
            issues.append({"code": "object_missing_id", "page": pno})
        bbox = obj.get("bbox") if isinstance(obj, dict) else None
        if isinstance(bbox, list) and len(bbox) == 4 and width and height:
            if bbox[0] < -1 or bbox[1] < -1 or bbox[2] > width + 1 or bbox[3] > height + 1:
                issues.append({"code": "object_bounds_violation", "id": oid})
    for asset in page.get("assets", []) or []:
        if not isinstance(asset, dict) or not asset.get("source_file"):
            issues.append({"code": "invalid_page_asset", "page": pno})
            continue
        sha = asset.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            issues.append({"code": "invalid_asset_sha256", "page": pno, "id": asset.get("id")})
        bbox = asset.get("bbox")
        if bbox is not None and (not isinstance(bbox, list) or len(bbox) != 4):
            issues.append({"code": "invalid_asset_bbox", "page": pno, "id": asset.get("id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def model_val_validate(model: dict[str, Any], res: dict[str, Any] | None = None) -> dict[str, Any]:
    seen: set[str] = set()
    issues: list[dict[str, Any]] = []
    if res is not None and not res.get("roundtrip_ok", False):
        issues.append({"code": "json_roundtrip_not_lossless"})
    project = Path(res["project"]) if res is not None and res.get("project") else None
    asset_dir = Path(res["asset_dir"]) if res is not None and res.get("asset_dir") else None
    for p in model.get("pages", []):
        for issue in model_val_validate_page(p)["issues"]:
            if issue not in issues:
                issues.append(issue)
        width = float(p.get("width") or 0)
        height = float(p.get("height") or 0)
        orders: list[int] = []
        for o in p.get("objects", []):
            oid = o.get("id")
            if not oid or oid in seen:
                issues.append({"code": "invalid_or_duplicate_id", "id": oid})
            seen.add(oid)
            if o.get("page") != p.get("page"):
                issues.append({"code": "object_page_ownership_mismatch", "id": oid})
            bbox = o.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                issues.append({"code": "invalid_bbox", "id": oid})
            elif width and height and (bbox[0] < -1 or bbox[1] < -1 or bbox[2] > width + 1 or bbox[3] > height + 1):
                issues.append({"code": "object_bounds_violation", "id": oid})
            order = o.get("reading_order")
            if not isinstance(order, int) or isinstance(order, bool) or order < 1:
                issues.append({"code": "invalid_reading_order", "id": oid})
            else:
                orders.append(order)
            if project is not None and isinstance(o.get("asset_path"), str) and o["asset_path"]:
                path = project / o["asset_path"]
                if not path.is_file():
                    issues.append({"code": "object_asset_missing", "id": oid})
        expected_order = list(range(1, len(p.get("objects", [])) + 1))
        if orders and (sorted(orders) != expected_order or len(orders) != len(set(orders))):
            issues.append({"code": "non_contiguous_reading_order", "page": p.get("page")})
        if [o.get("reading_order") for o in p.get("objects", [])] != list(range(1, len(p.get("objects", [])) + 1)):
            issues.append({"code": "reading_order_sequence_mismatch", "page": p.get("page")})
        for asset in p.get("assets", []) or []:
            if not isinstance(asset, dict):
                continue
            asset_path = asset.get("asset_path")
            if project is not None:
                if not isinstance(asset_path, str) or not asset_path:
                    issues.append({"code": "asset_path_missing", "page": p.get("page"), "id": asset.get("id")})
                else:
                    path = project / asset_path
                    if asset_dir is not None and asset.get("source_file"):
                        staged_path = asset_dir / str(asset["source_file"])
                        if staged_path.is_file():
                            path = staged_path
                    if not path.is_file():
                        issues.append({"code": "asset_path_unresolved", "page": p.get("page"), "id": asset.get("id")})
                    elif asset.get("sha256") and sha256_file(path) != asset.get("sha256"):
                        issues.append({"code": "asset_hash_mismatch", "page": p.get("page"), "id": asset.get("id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- document_model_qa ---
def model_qa_evaluate_page(page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    seen: set[str] = set()
    for obj in page.get("objects", []) or []:
        oid = obj.get("id") if isinstance(obj, dict) else None
        if oid in seen:
            issues.append({"code": "duplicate_object_id", "page": pno, "id": oid})
        seen.add(oid)
        if isinstance(obj, dict) and obj.get("page") != pno:
            issues.append({"code": "ownership_violation", "page": pno, "id": oid})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def model_qa_evaluate(model: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    if model.get("page_count", 0) != len(model.get("pages", [])) or model.get("page_count", 0) <= 0:
        issues.append({"code": "model_qa_failed"})
    pages = [p.get("page") for p in model.get("pages", [])]
    if (not pages or any(not isinstance(p, int) or isinstance(p, bool) or p < 1 for p in pages)
            or pages != sorted(set(pages))):
        issues.append({"code": "non_sequential_pages"})
    for p in model.get("pages", []):
        for o in p.get("objects", []):
            if o.get("page") != p.get("page"):
                issues.append({"code": "ownership_violation", "id": o.get("id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- document_validator ---
def document_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    rec = res.get("reconcile", {})
    rec_doc = rec.get("doc", {})
    extracted_by_page = {p.get("page"): p for p in rec.get("extracted", {}).get("pages", [])}
    rec_page = None
    for item in rec_doc.get("pages", []):
        if item.get("page") == page.get("page"):
            rec_page = item
            break
    if rec_page is not None and page.get("page") in extracted_by_page:
        issues.extend(
            reconcile_val_validate_page(rec, rec_page, extracted_by_page[page.get("page")]).get("issues", [])
        )
    issues.extend(model_val_validate_page(page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def document_val_validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "document_failed")}]}
    issues: list[dict[str, Any]] = []
    rec = res.get("reconcile", {})
    issues.extend(reconcile_val_validate(rec).get("issues", []))
    issues.extend(model_val_validate(
        res.get("doc", {}),
        {
            "roundtrip_ok": res.get("roundtrip_ok", False),
            "project": res.get("project"),
            "asset_dir": res.get("asset_dir"),
        },
    ).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- document_qa ---
def document_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    rec = res.get("reconcile", {})
    rec_doc = rec.get("doc", {})
    for item in rec_doc.get("pages", []):
        if item.get("page") == page.get("page"):
            issues.extend(reconcile_qa_evaluate_page(rec, item).get("issues", []))
            break
    issues.extend(model_qa_evaluate_page(page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def document_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "document_qa_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(reconcile_qa_evaluate(res.get("reconcile", {})).get("issues", []))
    issues.extend(model_qa_evaluate(res.get("doc", {})).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- reconstruct_validator ---
def reconstruct_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    try:
        tex = Path(res["tex_path"]).read_text(encoding="utf-8")
    except OSError:
        return {"status": "failed", "passed": False, "issues": [{"code": "missing_tex"}]}
    if f"% PAGE {pno}" not in tex:
        issues.append({"code": "missing_page_marker", "page": pno})
    for obj in page.get("objects", []) or []:
        oid = obj.get("id") if isinstance(obj, dict) else None
        if not isinstance(oid, str) or not oid:
            issues.append({"code": "invalid_object_id", "page": pno})
        elif f"% OBJ {oid}" not in tex:
            issues.append({"code": "missing_object_marker", "page": pno, "id": oid})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def reconstruct_val_validate(res: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    if res.get("source_sha256_matches") is False:
        issues.append({"code": "source_hash_mismatch"})
    if not res.get("passed"):
        issue: dict[str, Any] = {"code": res.get("error") or "reconstruction_failed"}
        if res.get("compile_error"):
            issue["message"] = str(res["compile_error"])[:300]
        issues.append(issue)
        return {"status": "failed", "passed": False, "issues": issues}
    if not Path(res["tex_path"]).is_file() or not Path(res["tex_path"]).read_text(encoding="utf-8").strip():
        issues.append({"code": "missing_tex"})
    if not Path(res["pdf_path"]).is_file() or not Path(res["pdf_path"]).read_bytes().startswith(b"%PDF"):
        issues.append({"code": "invalid_pdf"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- reconstruct_qa ---
def reconstruct_qa__object_has_image(tex: str, oid: Any) -> bool:
    marker = f"% OBJ {oid}"
    start = tex.find(marker)
    if start < 0:
        return False
    end_candidates = [
        pos for pos in (
            tex.find("% OBJ ", start + len(marker)),
            tex.find("% NOTE ", start + len(marker)),
            tex.find("\\null", start + len(marker)),
            tex.find("\\clearpage", start + len(marker)),
        ) if pos >= 0
    ]
    end = min(end_candidates) if end_candidates else len(tex)
    return "\\includegraphics" in tex[start:end]


def reconstruct_qa__page_diagnostics(
    res: dict[str, Any], page: dict[str, Any], *, tex: str | None = None,
) -> list[dict[str, Any]]:
    if not res.get("passed"):
        return [{"code": res.get("error") or "reconstruction_qa_failed"}]
    if tex is None:
        try:
            tex = res["tex_path"].read_text(encoding="utf-8")
        except OSError:
            return [{"code": "missing_tex"}]
    issues: list[dict[str, Any]] = []
    objects = [o for o in page.get("objects", []) if isinstance(o, dict)]
    missing_ids = [o.get("id") for o in objects if f"% OBJ {o.get('id')}" not in tex]
    if missing_ids:
        issues.append({"code": "missing_object_in_tex", "ids": missing_ids})
    image_ids = {str(o.get("id")) for o in objects if reconstruct_qa__object_has_image(tex, o.get("id"))}
    missing_math = [
        {"id": o.get("id"), "token": token["token"]}
        for o in objects if str(o.get("id")) not in image_ids
        for token in extract_protected_tokens(o.get("text") or "")
        if token["kind"].startswith("math") and token["token"] not in tex
    ]
    if missing_math:
        issues.append({"code": "missing_math_in_tex", "tokens": missing_math})
    return issues


def reconstruct_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    issues = reconstruct_qa__page_diagnostics(res, page)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def reconstruct_qa_evaluate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed",
            "passed": False,
            "issues": [{"code": res.get("error") or "reconstruction_qa_failed"}],
        }
    try:
        tex = res["tex_path"].read_text(encoding="utf-8")
    except OSError:
        return {"status": "failed", "passed": False, "issues": [{"code": "missing_tex"}]}
    pages = res["model"].get("pages", [])
    missing_ids: list[Any] = []
    missing_math: list[dict[str, str]] = []
    page_issues: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        for issue in reconstruct_qa__page_diagnostics(res, page, tex=tex):
            code = issue.get("code")
            if code == "missing_object_in_tex":
                missing_ids.extend(issue.get("ids") or [])
            elif code == "missing_math_in_tex":
                missing_math.extend(issue.get("tokens") or [])
            else:
                page_issues.append(issue)
    issues: list[dict[str, Any]] = []
    if missing_ids:
        issues.append({"code": "missing_object_in_tex", "ids": missing_ids})
    if missing_math:
        issues.append({"code": "missing_math_in_tex", "tokens": missing_math})
    issues.extend(page_issues)
    if pages:
        marker_pages = [p.get("page") for p in pages]
        if any(f"% PAGE {pno}" not in tex for pno in marker_pages):
            issues.append({"code": "missing_page_markers"})
        if tex.count("\\clearpage") + 1 < len(pages):
            issues.append({"code": "reconstruction_page_count_too_low"})
        projection = {
            "pages": [
                {**page, "objects": [{**o, "target_text": o.get("text", "")} for o in page.get("objects", [])]}
                for page in pages
            ]
        }
        layout = validate_pdf_layout(res["pdf_path"], projection)
        if layout.get("issues"):
            issues.append({"code": "reconstruction_layout_fidelity_failed", "issues": layout["issues"][:5]})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- verify_ocr_validator ---
def verify_ocr_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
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


def verify_ocr_val_validate(res: dict[str, Any]) -> dict[str, Any]:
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

# --- verify_ocr_qa ---
def verify_ocr_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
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


def verify_ocr_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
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

# --- verify_rich_validator ---
def verify_rich_val_validate(res: dict[str, Any]) -> dict[str, Any]:
    expected = [o["id"] for p in res["model"]["pages"] for o in p["objects"]]
    actual = [s["segment_id"] for s in res["doc"]["segments"]]
    issues = []
    if expected != actual:
        issues.append({"code": "id_roundtrip_mismatch"})
    if res["doc"].get("page_count") != res["model"].get("page_count"):
        issues.append({"code": "page_count_mismatch"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- verify_rich_qa ---
def verify_rich_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    lock_id = res.get("lock", {}).get("lock_id")
    if not lock_id or res["doc"].get("lock_id") != lock_id:
        issues.append({"code": "lock_id_propagation_failed"})
    expected_text = [o["text"] for p in res["model"]["pages"] for o in p["objects"]]
    actual_text = [s["source_text"] for s in res["doc"]["segments"]]
    if expected_text != actual_text:
        issues.append({"code": "source_text_roundtrip_mismatch"})
    for seg in res["doc"]["segments"]:
        tokens = {str(t.get("token") or "") for t in seg.get("protected_tokens") or [] if isinstance(t, dict)}
        missing = sorted(tok for tok in tokens if tok not in seg.get("source_text", ""))
        if missing:
            issues.append({"code": "protected_content_roundtrip_mismatch", "id": seg.get("segment_id"), "tokens": missing})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- verify_aggregate_validator ---
def verify_agg_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(verify_ocr_val_validate_page(res.get("verify", {}), page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def verify_agg_val_validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "verify_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(verify_ocr_val_validate(res.get("verify", {})).get("issues", []))
    issues.extend(verify_rich_val_validate(res.get("rich", {})).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- verify_aggregate_qa ---
def verify_agg_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(verify_ocr_qa_evaluate_page(res.get("verify", {}), page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def verify_agg_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "verify_qa_failed")}]}
    issues: list[dict[str, Any]] = []
    issues.extend(verify_ocr_qa_evaluate(res.get("verify", {})).get("issues", []))
    issues.extend(verify_rich_qa_evaluate(res.get("rich", {})).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


# ---------------------------------------------------------------------------
# Public stage gate entry points
# ---------------------------------------------------------------------------

def _multi_component_page(
    res: dict[str, Any], page: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    components = res.get("components") or []
    try:
        index = int(page.get("source_index") or 0) - 1
    except (TypeError, ValueError):
        return None
    if index < 0 or index >= len(components):
        return None
    component = components[index]
    if not isinstance(component, dict):
        return None
    local_page_no = page.get("source_page")
    for candidate in (component.get("doc") or {}).get("pages", []):
        if isinstance(candidate, dict) and candidate.get("page") == local_page_no:
            return component, candidate
    return None


def _adapt_page_issues(
    issues: list[dict[str, Any]], *, global_page: Any, local_page: Any,
) -> list[dict[str, Any]]:
    adapted: list[dict[str, Any]] = []
    for issue in issues:
        if isinstance(issue, dict) and issue.get("page") == local_page:
            issue = {**issue, "page": global_page}
        adapted.append(issue)
    return adapted


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(model_val_validate_page(page).get("issues", []))
    if res.get("mode") == "multi":
        mapped = _multi_component_page(res, page)
        if mapped is not None:
            component, component_page = mapped
            component_issues = validate_page(component, component_page).get("issues", [])
            issues.extend(_adapt_page_issues(
                component_issues, global_page=page.get("page"), local_page=component_page.get("page"),
            ))
        return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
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
                issues.extend(vision_val_validate_page(res.get("p2", {}), vis_page, ext_page).get("issues", []))
        issues.extend(document_val_validate_page(res.get("p3", {}), page).get("issues", []))
        if res.get("strict"):
            issues.extend(reconstruct_val_validate_page(res.get("p4", {}), page).get("issues", []))
            issues.extend(verify_ocr_val_validate_page(res.get("p5", {}), page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        issue: dict[str, Any] = {"code": res.get("error", "ingest_failed")}
        if res.get("compile_error"):
            issue["message"] = str(res["compile_error"])[:300]
        return {"status": "failed", "passed": False, "issues": [issue]}
    if res.get("mode") == "digital":
        return model_val_validate(
            res.get("doc", {}),
            {
                "roundtrip_ok": res.get("roundtrip_ok", False),
                "project": res.get("project"),
                "asset_dir": res.get("out_dir"),
            },
        )
    if res.get("mode") == "multi":
        issues: list[dict[str, Any]] = []
        for component in res.get("components") or []:
            if isinstance(component, dict):
                issues.extend(validate(component).get("issues", []))
        issues.extend(model_val_validate(
            res.get("doc", {}),
            {"roundtrip_ok": res.get("roundtrip_ok", False), "project": None},
        ).get("issues", []))
        return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
    issues: list[dict[str, Any]] = []
    issues.extend(extract_val_validate(res.get("p1", {})).get("issues", []))
    issues.extend(vision_val_validate(res.get("p2", {})).get("issues", []))
    issues.extend(document_val_validate(res.get("p3", {})).get("issues", []))
    model_issues = model_val_validate(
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
        issues.extend(reconstruct_val_validate(res.get("p4", {})).get("issues", []))
        issues.extend(verify_ocr_val_validate(res.get("p5", {})).get("issues", []))
        rich = res.get("rich") or {}
        if rich.get("doc") and rich.get("model") and rich.get("lock"):
            issues.extend(verify_rich_val_validate(rich).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate_page(
    res: dict[str, Any], page: dict[str, Any], config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    issues.extend(model_qa_evaluate_page(page).get("issues", []))
    if res.get("mode") == "multi":
        mapped = _multi_component_page(res, page)
        if mapped is not None:
            component, component_page = mapped
            component_issues = evaluate_page(component, component_page, config).get("issues", [])
            issues.extend(_adapt_page_issues(
                component_issues, global_page=page.get("page"), local_page=component_page.get("page"),
            ))
        return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
    if res.get("mode") in {"pdf", "pdf_strict"}:
        issues.extend(document_qa_evaluate_page(res.get("p3", {}), page).get("issues", []))
        if res.get("strict"):
            issues.extend(reconstruct_qa_evaluate_page(res.get("p4", {}), page, config).get("issues", []))
            issues.extend(verify_ocr_qa_evaluate_page(res.get("p5", {}), page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(
    res: dict[str, Any], config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed", "passed": False,
            "issues": [{"code": res.get("error", "ingest_qa_failed")}],
        }
    if res.get("mode") == "digital":
        return model_qa_evaluate(res.get("doc", {}))
    if res.get("mode") == "multi":
        issues: list[dict[str, Any]] = []
        for component in res.get("components") or []:
            if isinstance(component, dict):
                issues.extend(evaluate(component, config).get("issues", []))
        issues.extend(model_qa_evaluate(res.get("doc", {})).get("issues", []))
        return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
    issues: list[dict[str, Any]] = []
    issues.extend(extract_qa_evaluate(res.get("p1", {})).get("issues", []))
    issues.extend(vision_qa_evaluate(res.get("p2", {})).get("issues", []))
    issues.extend(document_qa_evaluate(res.get("p3", {})).get("issues", []))
    if res.get("strict"):
        issues.extend(reconstruct_qa_evaluate(res.get("p4", {}), config).get("issues", []))
        issues.extend(verify_ocr_qa_evaluate(res.get("p5", {})).get("issues", []))
        rich = res.get("rich") or {}
        if rich.get("doc") and rich.get("model") and rich.get("lock"):
            issues.extend(verify_rich_qa_evaluate(rich).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
evaluate_reconstruction = reconstruct_qa_evaluate
validate_reconstruction = reconstruct_val_validate

__all__ = [
    "evaluate", "evaluate_page", "evaluate_reconstruction", "validate",
    "validate_page", "validate_reconstruction",
]
