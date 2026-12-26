"""Consolidated structural validator and QA evaluator for the export stage."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any

from core.furniture import is_page_furniture
from core.geometry import validate_bbox_on_page
from core.io_utils import sha256_file
from core.schema import has_table_cells, kind_group, ordered_page_objects, table_rows
from core.text_utils import FORBIDDEN_MARKDOWN_MARKERS, broken_toc_anchors, math_coverage_key

from .markdown_export import _md_cell

_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_SAFE_SCHEMES = ("http://", "https://", "mailto:", "tel:")


def _check_docx(docx_path: Any) -> list[dict[str, Any]]:
    if docx_path is None or not Path(docx_path).is_file():
        return [{"code": "missing_target_docx"}]
    try:
        with zipfile.ZipFile(Path(docx_path), "r") as zf:
            if "word/document.xml" not in zf.namelist():
                return [{"code": "invalid_target_docx"}]
    except (OSError, zipfile.BadZipFile):
        return [{"code": "invalid_target_docx"}]
    return []


def _check_markdown(path: Path, text_key: str, objects: list[dict[str, Any]], out_dir: Path | None) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return [{"code": f"missing_{path.name}"}]
    if not text.strip():
        return [{"code": f"empty_{path.name}"}]
    issues: list[dict[str, Any]] = []
    if not text.startswith("# "):
        issues.append({"code": f"missing_title_{path.stem}"})
    projected = math_coverage_key(text)
    cursor = 0
    missing, out_of_order = [], []
    for obj in objects:
        kind = str(obj.get("kind") or "").strip().casefold()
        rows = (table_rows(obj, "target_table") if text_key == "target_text" else table_rows(obj)) if kind == "table" else []
        if has_table_cells(rows):
            if any(str(c).strip() and str(c) not in text and _md_cell(str(c)) not in text and math_coverage_key(c) not in projected for r in rows for c in r):
                missing.append(obj.get("id"))
            continue
        raw = str(obj.get(text_key) or "").strip()
        if not raw:
            continue
        key = math_coverage_key(raw)
        if raw not in text and key not in projected:
            missing.append(obj.get("id"))
        elif kind_group(kind) not in {"heading", "note"} and key:
            idx = projected.find(key, cursor)
            if idx < 0:
                out_of_order.append(obj.get("id"))
            else:
                cursor = idx + len(key)
    if missing:
        issues.append({"code": "incomplete_markdown", "file": path.name, "ids": missing})
    if out_of_order:
        issues.append({"code": "paragraph_order_mismatch", "file": path.name, "ids": out_of_order})
    for pat in FORBIDDEN_MARKDOWN_MARKERS:
        if pat.search(text):
            issues.append({"code": "internal_marker_in_markdown", "file": path.name})
    if '"reading_order"' in text or '"bbox"' in text:
        issues.append({"code": "metadata_not_stripped", "file": path.name})
    for anchor in broken_toc_anchors(text):
        issues.append({"code": "broken_toc_anchor", "file": path.name, "anchor": anchor})
    for ref in _IMAGE_RE.findall(text):
        if ref.startswith(("http://", "https://", "data:", "/")) or ".." in Path(ref).parts:
            issues.append({"code": "invalid_image_reference", "file": path.name, "ref": ref})
        elif out_dir is not None and not (Path(out_dir) / ref).is_file():
            issues.append({"code": "missing_image_file", "file": path.name, "ref": ref})
    for target in _LINK_RE.findall(text):
        if target.startswith(("#", *_SAFE_SCHEMES)):
            continue
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target):
            issues.append({"code": "unsafe_link_target", "file": path.name, "target": target})
            continue
        local = target.split("#", 1)[0]
        if local.startswith("/") or ".." in Path(local).parts:
            issues.append({"code": "invalid_local_link", "file": path.name, "target": target})
        elif out_dir is not None and local and not (Path(out_dir) / local).is_file():
            issues.append({"code": "broken_local_link", "file": path.name, "target": target})
    return issues


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not isinstance(pno, int) or pno < 1:
        issues.append({"code": "invalid_page_number", "page": pno})
    width, height = float(page.get("width") or 0), float(page.get("height") or 0)
    if width <= 0 or height <= 0:
        issues.append({"code": "invalid_page_geometry", "page": pno})
    objects = page.get("objects")
    if not isinstance(objects, list):
        return {"status": "failed", "passed": False, "issues": issues + [{"code": "page_objects_missing", "page": pno}]}
    build = res.get("build") if isinstance(res.get("build"), dict) else res
    out_dir = build.get("out_dir")
    for obj in objects:
        if not isinstance(obj, dict):
            issues.append({"code": "invalid_page_object", "page": pno})
            continue
        if not isinstance(obj.get("target_text"), str):
            issues.append({"code": "missing_target_text", "page": pno, "id": obj.get("id")})
        fig = obj.get("figure")
        if isinstance(fig, dict) and fig.get("asset_path") and out_dir and not (Path(out_dir) / str(fig["asset_path"])).is_file():
            issues.append({"code": "missing_page_figure_asset", "page": pno, "id": obj.get("id")})
        if "bbox" in obj and validate_bbox_on_page(obj.get("bbox"), width, height) == "out_of_bounds":
            issues.append({"code": "assembled_object_out_of_bounds", "page": pno, "id": obj.get("id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if "build" in res and not res.get("passed"):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error", "export_failed")}]}
    build = res.get("build") if isinstance(res.get("build"), dict) else res
    doc = build["doc"]
    issues = _check_docx(build.get("docx_path"))
    pages = doc.get("pages")
    if not isinstance(pages, list) or not pages:
        issues.append({"code": "build_invalid", "detail": "no pages assembled"})
        pages = []
    figure_ids: set[str] = set()
    for page in pages:
        issues.extend(validate_page(build, page).get("issues", []))
        for obj in page.get("objects") or []:
            fig = obj.get("figure") if isinstance(obj, dict) else None
            if isinstance(fig, dict):
                figure_ids.add(str(obj.get("id")))
                asset = fig.get("asset_path")
                if asset and build.get("out_dir"):
                    fpath = Path(build["out_dir"]) / str(asset)
                    if fpath.is_file() and fig.get("sha256") and sha256_file(fpath) != fig.get("sha256"):
                        issues.append({"code": "assembled_figure_hash_mismatch", "id": obj.get("id")})
    for fid in build.get("expected_figure_ids", []):
        if fid not in figure_ids:
            issues.append({"code": "missing_figure_assembly", "id": fid})
    if build.get("missing_translation"):
        issues.append({"code": "untranslated_objects", "ids": build["missing_translation"]})
    md = res.get("md")
    if isinstance(md, dict):
        objects = [o for p in pages for o in ordered_page_objects(p) if not (isinstance(o, dict) and is_page_furniture(o, p))]
        issues.extend(_check_markdown(md["source_md"], "text", objects, md.get("out_dir")))
        issues.extend(_check_markdown(md["target_md"], "target_text", objects, md.get("out_dir")))
        for obj in objects:
            if bool(str(obj.get("text") or "").strip()) != bool(str(obj.get("target_text") or "").strip()):
                issues.append({"code": "paragraph_alignment_mismatch", "id": obj.get("id")})
        src_imgs = _IMAGE_RE.findall(md["source_md"].read_text(encoding="utf-8"))
        tgt_imgs = _IMAGE_RE.findall(md["target_md"].read_text(encoding="utf-8"))
        if src_imgs != tgt_imgs:
            issues.append({"code": "image_alignment_mismatch"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if "build" in res and not res.get("passed"):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error", "export_qa_failed")}]}
    build = res.get("build") if isinstance(res.get("build"), dict) else res
    doc = build["doc"]
    stats = doc.get("stats", {})
    pages = doc.get("pages", [])
    issues: list[dict[str, Any]] = []
    if stats.get("page_count") != len(pages):
        issues.append({"code": "page_count_mismatch"})
    if stats.get("object_count") != sum(len(p.get("objects", [])) for p in pages):
        issues.append({"code": "object_count_mismatch"})
    md = res.get("md")
    if isinstance(md, dict):
        src_tbl = [l for l in md["source_md"].read_text(encoding="utf-8").splitlines() if l.startswith("|")]
        tgt_tbl = [l for l in md["target_md"].read_text(encoding="utf-8").splitlines() if l.startswith("|")]
        if len(src_tbl) != len(tgt_tbl):
            issues.append({"code": "table_alignment_mismatch"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


evaluate_page = validate_page

__all__ = ["evaluate", "evaluate_page", "validate", "validate_page"]
