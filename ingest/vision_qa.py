from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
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


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error", "vision_qa_failed")}]}
    doc = res["doc"]
    issues: list[dict[str, Any]] = []
    if not doc.get("pages"):
        issues.append({"code": "vision_no_pages"})
    for page in doc.get("pages", []):
        issues.extend(evaluate_page(res, page)["issues"])
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
