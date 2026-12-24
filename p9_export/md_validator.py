from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from p0_core.furniture import is_page_furniture
from p0_core.schema import kind_group, ordered_page_objects, table_rows
from p0_core.text_utils import (
    FORBIDDEN_MARKDOWN_MARKERS,
    HEADING_RE,
    TOC_LINK_RE,
    math_coverage_key,
    slugify,
)

from .markdown_export import _md_cell

_TOC_LINK_RE = TOC_LINK_RE
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_SAFE_SCHEMES = ("http://", "https://", "mailto:", "tel:")
def _ordered_markdown_objects(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order single-page objects for validators invoked without pre-ordered objects."""
    if not objects:
        return []
    max_x1 = 0.0
    for obj in objects:
        box = obj.get("bbox") if isinstance(obj, dict) else None
        if isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                max_x1 = max(max_x1, float(box[2]))
            except (TypeError, ValueError):
                continue
    return ordered_page_objects({"width": max_x1, "objects": objects})


def _validate_markdown(path: Path, text_key: str, objects: list[dict[str, Any]],
                       out_dir: Path | None, *, _preordered: bool = False) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return [{"code": f"missing_{path.name}"}]
    if not text.strip():
        return [{"code": f"empty_{path.name}"}]
    ordered_objects = list(objects) if _preordered else _ordered_markdown_objects(objects)
    missing = []
    for o in ordered_objects:
        kind = str(o.get("kind") or "").strip().casefold()
        rows = (table_rows(o, "target_table") if text_key == "target_text" else table_rows(o)) if kind == "table" else []
        has_table_cells = any(str(cell).strip() for row in rows for cell in row)
        if has_table_cells:
            cells = [c for r in rows for c in r]
            if any(
                str(c).strip()
                and str(c) not in text
                and _md_cell(str(c)) not in text
                and math_coverage_key(c) not in math_coverage_key(text)
                for c in cells
            ):
                missing.append(o.get("id"))
            continue
        raw = str(o.get(text_key) or "").strip()
        if raw and raw not in text and math_coverage_key(raw) not in math_coverage_key(text):
            missing.append(o.get("id"))
    if missing:
        issues.append({"code": "incomplete_markdown", "file": path.name, "ids": missing})
    projected = math_coverage_key(text)
    cursor = 0
    ordered_ids: list[Any] = []
    for o in ordered_objects:
        kind = str(o.get("kind") or "").strip().casefold()
        table_rows_for_key = (
            table_rows(o, "target_table") if text_key == "target_text" else table_rows(o)
        ) if kind == "table" else []
        has_table_cells = any(str(cell).strip() for row in table_rows_for_key for cell in row)
        if kind_group(kind) in {"heading", "note"} or (kind == "table" and has_table_cells):
            continue
        raw = str(o.get(text_key) or "").strip()
        if not raw:
            continue
        key = math_coverage_key(raw)
        if not key:
            continue
        index = projected.find(key, cursor)
        if index < 0:
            ordered_ids.append(o.get("id"))
        else:
            cursor = index + len(key)
    if ordered_ids:
        issues.append({"code": "paragraph_order_mismatch", "file": path.name, "ids": ordered_ids})
    for pattern in FORBIDDEN_MARKDOWN_MARKERS:
        if pattern.search(text):
            issues.append({"code": "internal_marker_in_markdown", "file": path.name, "pattern": pattern.pattern})
    if '"reading_order"' in text or '"bbox"' in text:
        issues.append({"code": "metadata_not_stripped", "file": path.name})
    anchors: set[str] = set()
    used_slugs: dict[str, int] = {}
    for line in text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            anchors.add(slugify(match.group(2), used_slugs))
    for target in _TOC_LINK_RE.findall(text):
        if target not in anchors:
            issues.append({"code": "broken_toc_anchor", "file": path.name, "anchor": target})
    image_refs = _IMAGE_RE.findall(text)
    for ref in image_refs:
        if ref.startswith(("http://", "https://", "data:", "/")) or ".." in Path(ref).parts:
            issues.append({"code": "invalid_image_reference", "file": path.name, "ref": ref})
        elif out_dir is not None and not (Path(out_dir) / ref).is_file():
            issues.append({"code": "missing_image_file", "file": path.name, "ref": ref})
    for target in _LINK_RE.findall(text):
        if target.startswith("#"):
            continue
        if target.startswith(("http://", "https://", "mailto:", "tel:")):
            continue
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target):
            issues.append({"code": "unsafe_link_target", "file": path.name, "target": target})
            continue
        local = target.split("#", 1)[0]
        if local.startswith("/") or ".." in Path(local).parts:
            issues.append({"code": "invalid_local_link", "file": path.name, "target": target})
        elif out_dir is not None and local and not (Path(out_dir) / local).is_file():
            issues.append({"code": "broken_local_link", "file": path.name, "target": target})
    for line in text.splitlines():
        if line.startswith("[^fn") and "]:" in line and not line.split("]:", 1)[1].strip():
            issues.append({"code": "empty_footnote", "file": path.name})
    return issues


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not isinstance(pno, int) or pno < 1:
        issues.append({"code": "invalid_page_number", "page": pno})
    objects = page.get("objects")
    if not isinstance(objects, list):
        issues.append({"code": "page_objects_missing", "page": pno})
        objects = []
    try:
        source_text = res["source_md"].read_text(encoding="utf-8")
        target_text = res["target_md"].read_text(encoding="utf-8")
    except (OSError, KeyError):
        return {"status": "failed", "passed": False, "issues": [{"code": "missing_markdown"}]}
    source_key = math_coverage_key(source_text)
    target_key = math_coverage_key(target_text)
    for obj in objects:
        if not isinstance(obj, dict):
            issues.append({"code": "invalid_page_object", "page": pno})
            continue
        if is_page_furniture(obj, page):
            continue
        kind = str(obj.get("kind") or "").casefold()
        src_rows = table_rows(obj) if kind == "table" else []
        tgt_rows = table_rows(obj, "target_table") if kind == "table" else []
        src_has_cells = any(str(cell).strip() for row in src_rows for cell in row)
        tgt_has_cells = any(str(cell).strip() for row in tgt_rows for cell in row)
        src = str(obj.get("text") or "").strip()
        tgt = str(obj.get("target_text") or "").strip()
        if src_has_cells:
            if any(str(cell).strip() and math_coverage_key(cell) not in source_key
                   for row in src_rows for cell in row):
                issues.append({"code": "missing_source_object_in_markdown", "page": pno, "id": obj.get("id")})
        elif src and math_coverage_key(src) not in source_key:
            issues.append({"code": "missing_source_object_in_markdown", "page": pno, "id": obj.get("id")})
        if tgt_has_cells:
            if any(str(cell).strip() and math_coverage_key(cell) not in target_key
                   for row in tgt_rows for cell in row):
                issues.append({"code": "missing_target_object_in_markdown", "page": pno, "id": obj.get("id")})
        elif tgt and math_coverage_key(tgt) not in target_key:
            issues.append({"code": "missing_target_object_in_markdown", "page": pno, "id": obj.get("id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pages = res["doc"].get("pages", [])
    objects = [
        o for p in pages for o in ordered_page_objects(p)
        if not (isinstance(o, dict) and is_page_furniture(o, p))
    ]
    for key, file_key, path_key in (("text", "source_md", "source.md"), ("target_text", "target_md", "target.md")):
        issues.extend(_validate_markdown(
            res[file_key], key, objects, res.get("out_dir"), _preordered=True,
        ))
    for obj in objects:
        src = str(obj.get("text") or "").strip()
        tgt = str(obj.get("target_text") or "").strip()
        if bool(src) != bool(tgt):
            issues.append({"code": "paragraph_alignment_mismatch", "id": obj.get("id")})
    source_images = _IMAGE_RE.findall(res["source_md"].read_text(encoding="utf-8"))
    target_images = _IMAGE_RE.findall(res["target_md"].read_text(encoding="utf-8"))
    if source_images != target_images:
        issues.append({"code": "image_alignment_mismatch"})
    expected_images = list(res.get("figure_refs") or [])
    if expected_images and (source_images != expected_images or target_images != expected_images):
        issues.append({"code": "image_model_alignment_mismatch"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
