from __future__ import annotations
from typing import Any
from p0_core.furniture import is_page_furniture
from p0_core.schema import ordered_page_objects


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    objects = page.get("objects")
    if not isinstance(objects, list):
        issues.append({"code": "page_objects_missing", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    source = res["source_md"].read_text(encoding="utf-8")
    target = res["target_md"].read_text(encoding="utf-8")
    for name, text in (("source", source), ("target", target)):
        if not text.startswith("# "):
            issues.append({"code": f"missing_title_{name}"})
        if "## Contents" in text and "](#" not in text:
            issues.append({"code": f"broken_toc_{name}"})
    objects = [
        o for page in res["doc"].get("pages", []) for o in ordered_page_objects(page)
        if not (isinstance(o, dict) and is_page_furniture(o, page))
    ]
    source_ids = [o.get("id") for o in objects if str(o.get("text") or "").strip()]
    target_ids = [o.get("id") for o in objects if str(o.get("target_text") or "").strip()]
    if source_ids != target_ids:
        issues.append({"code": "paragraph_alignment_mismatch"})
    source_images = [line for line in source.splitlines() if line.startswith("![")]
    target_images = [line for line in target.splitlines() if line.startswith("![")]
    if len(source_images) != len(target_images):
        issues.append({"code": "image_alignment_mismatch"})
    source_tables = [line for line in source.splitlines() if line.startswith("|")]
    target_tables = [line for line in target.splitlines() if line.startswith("|")]
    if len(source_tables) != len(target_tables):
        issues.append({"code": "table_alignment_mismatch"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
