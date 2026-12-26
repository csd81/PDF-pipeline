"""Consolidated structural validator and QA evaluator for the unified ingest stage."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.geometry import is_number as _is_number, validate_bbox_on_page
from core.io_utils import sha256_file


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
    return [
        {**issue, "page": global_page}
        if isinstance(issue, dict) and issue.get("page") == local_page else issue
        for issue in issues
    ]


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not isinstance(pno, int) or isinstance(pno, bool) or pno < 1:
        issues.append({"code": "invalid_page_number", "page": pno})
    raw_width, raw_height = page.get("width"), page.get("height")
    width = float(raw_width) if _is_number(raw_width) else 0.0
    height = float(raw_height) if _is_number(raw_height) else 0.0
    if not _is_number(raw_width) or not _is_number(raw_height) or width <= 0 or height <= 0:
        issues.append({"code": "invalid_page_geometry", "page": pno})

    seen_ids: set[str] = set()
    orders: list[int] = []
    objects = page.get("objects")
    if not isinstance(objects, list):
        issues.append({"code": "objects_not_list", "page": pno})
        objects = []

    for obj in objects:
        if not isinstance(obj, dict):
            issues.append({"code": "invalid_object", "page": pno})
            continue
        oid = obj.get("id")
        if not isinstance(oid, str) or not oid or oid in seen_ids:
            issues.append({"code": "invalid_or_duplicate_id", "page": pno, "id": oid})
        seen_ids.add(str(oid))
        if "page" in obj and obj.get("page") != pno:
            issues.append({"code": "object_page_ownership_mismatch", "page": pno, "id": oid})
        if not isinstance(obj.get("kind"), str) or not obj.get("kind"):
            issues.append({"code": "invalid_object_kind", "page": pno, "id": oid})
        if not isinstance(obj.get("text", ""), str):
            issues.append({"code": "invalid_object_text", "page": pno, "id": oid})
        err = validate_bbox_on_page(obj.get("bbox"), width, height)
        if err is not None:
            code = "object_bbox_out_of_bounds" if err == "out_of_bounds" else f"{err}_object_bbox"
            issues.append({"code": code, "page": pno, "id": oid})
        order = obj.get("reading_order")
        if order is not None:
            if not isinstance(order, int) or isinstance(order, bool) or order < 1:
                issues.append({"code": "invalid_reading_order", "page": pno, "id": oid})
            else:
                orders.append(order)

    if orders and orders != list(range(1, len(objects) + 1)):
        issues.append({"code": "reading_order_sequence_mismatch", "page": pno})

    for asset in page.get("assets", []) or []:
        if not isinstance(asset, dict) or not asset.get("source_file"):
            issues.append({"code": "invalid_page_asset", "page": pno})
            continue
        sha = asset.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            issues.append({"code": "invalid_asset_sha256", "page": pno, "id": asset.get("id")})

    if res.get("mode") == "multi":
        mapped = _multi_component_page(res, page)
        if mapped is not None:
            component, component_page = mapped
            issues.extend(_adapt_page_issues(
                validate_page(component, component_page).get("issues", []),
                global_page=pno, local_page=component_page.get("page"),
            ))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if not res.get("passed"):
        issue: dict[str, Any] = {"code": res.get("error", "ingest_failed")}
        if res.get("compile_error"):
            issue["message"] = str(res["compile_error"])[:300]
        return {"status": "failed", "passed": False, "issues": [issue]}

    issues: list[dict[str, Any]] = []
    if res.get("mode") == "multi":
        for component in res.get("components") or []:
            if isinstance(component, dict):
                issues.extend(validate(component).get("issues", []))

    if not res.get("roundtrip_ok", True):
        issues.append({"code": "json_roundtrip_not_lossless"})

    doc = res.get("doc") or {}
    pages = doc.get("pages") or []
    if not pages:
        issues.append({"code": "no_pages_extracted"})
    if doc.get("page_count") != len(pages):
        issues.append({"code": "page_count_mismatch"})

    project = Path(res["project"]) if res.get("project") else None
    asset_dir = (Path(res["out_dir"]) / "assets") if res.get("out_dir") else None
    global_ids: set[str] = set()
    for page in pages:
        if not isinstance(page, dict):
            issues.append({"code": "invalid_page", "page": None})
            continue
        issues.extend(validate_page(res, page).get("issues", []))
        for obj in page.get("objects", []) or []:
            oid = obj.get("id") if isinstance(obj, dict) else None
            if oid:
                if oid in global_ids:
                    issues.append({"code": "duplicate_object_id_across_pages", "id": oid})
                global_ids.add(oid)
        if project is not None and res.get("mode") != "multi":
            for asset in page.get("assets", []) or []:
                if not isinstance(asset, dict):
                    continue
                asset_path = asset.get("asset_path")
                if not isinstance(asset_path, str) or not asset_path:
                    issues.append({
                        "code": "asset_path_missing", "page": page.get("page"), "id": asset.get("id"),
                    })
                    continue
                path = (
                    asset_dir / str(asset["source_file"])
                    if asset_dir and asset.get("source_file")
                    else project / asset_path
                )
                if not path.is_file():
                    path = project / asset_path
                if not path.is_file():
                    issues.append({
                        "code": "asset_path_unresolved", "page": page.get("page"), "id": asset.get("id"),
                    })
                elif asset.get("sha256") and sha256_file(path) != asset.get("sha256"):
                    issues.append({
                        "code": "asset_hash_mismatch", "page": page.get("page"), "id": asset.get("id"),
                    })

    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate_page(
    res: dict[str, Any], page: dict[str, Any], config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if res.get("mode") == "multi":
        mapped = _multi_component_page(res, page)
        if mapped is not None:
            component, component_page = mapped
            issues.extend(_adapt_page_issues(
                evaluate_page(component, component_page, config).get("issues", []),
                global_page=pno, local_page=component_page.get("page"),
            ))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(
    res: dict[str, Any], config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed", "passed": False,
            "issues": [{"code": res.get("error") or "ingest_qa_failed"}],
        }
    issues: list[dict[str, Any]] = []
    if res.get("mode") == "multi":
        for component in res.get("components") or []:
            if isinstance(component, dict):
                issues.extend(evaluate(component, config).get("issues", []))
    doc = res.get("doc") or {}
    pages = doc.get("pages") or []
    if doc.get("page_count", 0) != len(pages) or doc.get("page_count", 0) <= 0:
        issues.append({"code": "model_qa_failed"})
    page_nums = [p.get("page") if isinstance(p, dict) else None for p in pages]
    if (
        not page_nums
        or any(not isinstance(p, int) or isinstance(p, bool) or p < 1 for p in page_nums)
        or page_nums != sorted(set(page_nums))
    ):
        issues.append({"code": "non_sequential_pages"})
    for page in pages:
        if isinstance(page, dict):
            issues.extend(evaluate_page(res, page, config).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


__all__ = [
    "evaluate", "evaluate_page", "validate", "validate_page",
]
