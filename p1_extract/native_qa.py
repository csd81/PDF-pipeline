from __future__ import annotations
from pathlib import Path
from typing import Any
from p0_core.io_utils import sha256_file


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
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


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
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
        report = evaluate_page(res, page)
        issues.extend(report["issues"])
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
