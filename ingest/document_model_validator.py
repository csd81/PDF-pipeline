from __future__ import annotations
from pathlib import Path
from typing import Any
from core.io_utils import sha256_file


def validate_page(page: dict[str, Any]) -> dict[str, Any]:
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


def validate(model: dict[str, Any], res: dict[str, Any] | None = None) -> dict[str, Any]:
    seen: set[str] = set()
    issues: list[dict[str, Any]] = []
    if res is not None and not res.get("roundtrip_ok", False):
        issues.append({"code": "json_roundtrip_not_lossless"})
    project = Path(res["project"]) if res is not None and res.get("project") else None
    asset_dir = Path(res["asset_dir"]) if res is not None and res.get("asset_dir") else None
    for p in model.get("pages", []):
        for issue in validate_page(p)["issues"]:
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
