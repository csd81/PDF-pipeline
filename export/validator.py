"""Consolidated structural validator and QA evaluator for the export stage."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any

from core.furniture import is_page_furniture
from core.io_utils import sha256_file
from core.schema import kind_group, ordered_page_objects, table_rows
from core.tex_utils import UNSAFE_TEX_RE
from core.text_utils import FORBIDDEN_MARKDOWN_MARKERS, HEADING_RE, TOC_LINK_RE, math_coverage_key, slugify

from .markdown_export import _md_cell

# --- build_validator ---
build_val_ALLOWED_PDF_STATUSES = {"published", "not_feasible", "not_requested"}
def build_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    if not isinstance(pno, int) or pno < 1:
        issues.append({"code": "invalid_page_number", "page": pno})
    width = float(page.get("width") or 0)
    height = float(page.get("height") or 0)
    if width <= 0 or height <= 0:
        issues.append({"code": "invalid_page_geometry", "page": pno})
    objects = page.get("objects")
    if not isinstance(objects, list):
        issues.append({"code": "page_objects_missing", "page": pno})
        objects = []
    out_dir = res.get("out_dir")
    for obj in objects:
        if not isinstance(obj, dict):
            issues.append({"code": "invalid_page_object", "page": pno})
            continue
        if not isinstance(obj.get("target_text"), str):
            issues.append({"code": "missing_target_text", "page": pno, "id": obj.get("id")})
        figure = obj.get("figure")
        if isinstance(figure, dict):
            asset_path = figure.get("asset_path")
            if asset_path and out_dir and not (Path(out_dir) / str(asset_path)).is_file():
                issues.append({"code": "missing_page_figure_asset", "page": pno, "id": obj.get("id")})
        vector_asset = obj.get("vector_asset")
        if vector_asset and out_dir and not (Path(out_dir) / str(vector_asset)).is_file():
            issues.append({"code": "missing_vector_equation_asset", "page": pno, "id": obj.get("id")})
        bbox = obj.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4 and width and height:
            if bbox[0] < -1 or bbox[1] < -1 or bbox[2] > width + 1 or bbox[3] > height + 1:
                issues.append({"code": "assembled_object_out_of_bounds", "page": pno, "id": obj.get("id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def build_val_validate(res: dict[str, Any]) -> dict[str, Any]:
    doc = res["doc"]
    issues: list[dict[str, Any]] = []
    docx_path = res.get("docx_path")
    if docx_path is None or not Path(docx_path).is_file():
        issues.append({"code": "missing_target_docx"})
    else:
        try:
            with zipfile.ZipFile(Path(docx_path), "r") as zf:
                if "word/document.xml" not in zf.namelist():
                    issues.append({"code": "invalid_target_docx"})
        except (OSError, zipfile.BadZipFile):
            issues.append({"code": "invalid_target_docx"})
    pages = doc.get("pages")
    if not isinstance(pages, list) or not pages:
        issues.append({"code": "build_invalid", "detail": "no pages assembled"})
        pages = []
    out_dir = res.get("out_dir")
    figure_ids: set[str] = set()
    for page in pages:
        width, height = float(page.get("width") or 0), float(page.get("height") or 0)
        for obj in page.get("objects", []):
            if not isinstance(obj.get("target_text"), str):
                issues.append({"code": "missing_target_text", "id": obj.get("id")})
            figure = obj.get("figure")
            if isinstance(figure, dict):
                figure_ids.add(str(obj.get("id")))
                labels = figure.get("labels")
                if not isinstance(labels, list):
                    issues.append({"code": "invalid_figure_assembly", "id": obj.get("id")})
                asset_path = figure.get("asset_path")
                if asset_path:
                    path = Path(out_dir) / str(asset_path) if out_dir else None
                    if path is None or not path.is_file():
                        issues.append({"code": "missing_assembled_figure_asset", "id": obj.get("id")})
                    elif figure.get("sha256") and sha256_file(path) != figure.get("sha256"):
                        issues.append({"code": "assembled_figure_hash_mismatch", "id": obj.get("id")})
            bbox = obj.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4 and width and height:
                if bbox[0] < -1 or bbox[1] < -1 or bbox[2] > width + 1 or bbox[3] > height + 1:
                    issues.append({"code": "assembled_object_out_of_bounds", "id": obj.get("id")})
    for figure_id in res.get("expected_figure_ids", []):
        if figure_id not in figure_ids:
            issues.append({"code": "missing_figure_assembly", "id": figure_id})
    if res.get("missing_translation"):
        issues.append({"code": "untranslated_objects", "ids": res["missing_translation"]})
    expansion = res.get("expansion") or {}
    if expansion.get("exceeded"):
        issues.append({"code": "expansion_budget_exceeded", "ids": expansion["exceeded"],
                       "max_ratio": expansion.get("max_ratio")})
    if res.get("layout_overflows"):
        issues.append({"code": "layout_flow_overflow", "overflows": res["layout_overflows"]})
    pdf_mode = res.get("pdf_mode")
    pdf_status = res.get("pdf_status")
    if pdf_mode == "invalid":
        issues.append({"code": "invalid_pdf_mode"})
    if pdf_status not in build_val_ALLOWED_PDF_STATUSES:
        issues.append({"code": "invalid_pdf_status", "pdf_status": pdf_status})
    if pdf_mode == "required" and pdf_status != "published":
        issues.append({"code": "required_pdf_not_published", "pdf_status": pdf_status})
    if pdf_mode == "not_requested" and pdf_status != "not_requested":
        issues.append({"code": "unexpected_pdf_status_for_mode", "pdf_status": pdf_status})
    if pdf_status == "published":
        pdf_path = res.get("pdf_path")
        if pdf_path is None or not Path(pdf_path).is_file():
            issues.append({"code": "missing_target_pdf"})
        elif not Path(pdf_path).read_bytes().startswith(b"%PDF"):
            issues.append({"code": "invalid_target_pdf"})
        verification = res.get("pdf_verification") or {}
        if not verification.get("verified"):
            issues.append({"code": "target_pdf_verification_failed", "error": verification.get("error", "")})
        if verification.get("missing_text_ids"):
            issues.append({"code": "target_pdf_text_mismatch", "ids": verification["missing_text_ids"]})
        if verification.get("missing_numbers"):
            issues.append({"code": "target_pdf_number_mismatch", "numbers": verification["missing_numbers"]})
        if verification.get("missing_protected"):
            issues.append({"code": "target_pdf_protected_content_mismatch", "tokens": verification["missing_protected"]})
        if verification.get("missing_math"):
            issues.append({"code": "target_pdf_math_mismatch", "tokens": verification["missing_math"]})
        if verification.get("missing_figure_refs"):
            issues.append({"code": "target_pdf_figure_reference_mismatch", "refs": verification["missing_figure_refs"]})
        if verification.get("page_correspondence_ok") is False:
            issues.append({"code": "target_pdf_page_correspondence_mismatch"})
        if verification.get("missing_diacritics"):
            issues.append({"code": "target_pdf_missing_diacritics", "chars": verification["missing_diacritics"]})
        if verification.get("tofu"):
            issues.append({"code": "target_pdf_missing_glyph"})
        if verification.get("layout_issues"):
            issues.append({"code": "target_pdf_layout_issue", "layout_issues": verification["layout_issues"]})
        tex_path = res.get("tex_path")
        if tex_path is None or not Path(tex_path).is_file():
            issues.append({"code": "missing_target_tex"})
        else:
            tex = Path(tex_path).read_text(encoding="utf-8")
            if "\\begin{document}" not in tex or "\\end{document}" not in tex:
                issues.append({"code": "invalid_target_tex_structure"})
            match = UNSAFE_TEX_RE.search(tex)
            if match:
                issues.append({"code": "unsafe_target_tex_command", "command": match.group(0)})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- build_qa ---
def build_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    objects = page.get("objects")
    if not isinstance(objects, list):
        issues.append({"code": "page_objects_missing", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def build_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
    doc = res["doc"]
    issues: list[dict[str, Any]] = []
    stats = doc.get("stats", {})
    pages = doc.get("pages", [])
    objects = [o for p in pages for o in p.get("objects", [])]
    if stats.get("page_count") != len(pages):
        issues.append({"code": "page_count_mismatch"})
    if stats.get("object_count") != len(objects):
        issues.append({"code": "object_count_mismatch"})
    verification = res.get("pdf_verification") or {}
    if res.get("pdf_status") == "published":
        if not verification.get("verified"):
            issues.append({"code": "published_pdf_unverified", "error": verification.get("error", "")})
        if verification.get("layout_issues"):
            issues.append({"code": "published_pdf_layout_issues", "count": len(verification["layout_issues"])})
        if verification.get("missing_diacritics"):
            issues.append({"code": "published_pdf_missing_diacritics"})
        if verification.get("tofu"):
            issues.append({"code": "published_pdf_missing_glyph"})
    elif res.get("pdf_mode") == "required":
        issues.append({"code": "required_pdf_missing", "pdf_status": res.get("pdf_status")})
    expansion = res.get("expansion") or {}
    if expansion.get("exceeded"):
        issues.append({"code": "expansion_budget_exceeded", "count": len(expansion["exceeded"])})
    return {
        "status": "passed" if not issues else "failed",
        "passed": not issues,
        "issues": issues,
        "measurements": {
            "document_expansion_ratio": expansion.get("document_ratio"),
            "max_expansion_ratio": expansion.get("max_ratio"),
            "pdf_font_count": len(verification.get("fonts", [])),
        },
    }

# --- md_validator ---
md_val__TOC_LINK_RE = TOC_LINK_RE
md_val__IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
md_val__LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
md_val__SAFE_SCHEMES = ("http://", "https://", "mailto:", "tel:")
def md_val__ordered_markdown_objects(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def md_val__validate_markdown(path: Path, text_key: str, objects: list[dict[str, Any]],
                       out_dir: Path | None, *, _preordered: bool = False) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return [{"code": f"missing_{path.name}"}]
    if not text.strip():
        return [{"code": f"empty_{path.name}"}]
    ordered_objects = list(objects) if _preordered else md_val__ordered_markdown_objects(objects)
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
    for target in md_val__TOC_LINK_RE.findall(text):
        if target not in anchors:
            issues.append({"code": "broken_toc_anchor", "file": path.name, "anchor": target})
    image_refs = md_val__IMAGE_RE.findall(text)
    for ref in image_refs:
        if ref.startswith(("http://", "https://", "data:", "/")) or ".." in Path(ref).parts:
            issues.append({"code": "invalid_image_reference", "file": path.name, "ref": ref})
        elif out_dir is not None and not (Path(out_dir) / ref).is_file():
            issues.append({"code": "missing_image_file", "file": path.name, "ref": ref})
    for target in md_val__LINK_RE.findall(text):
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


def md_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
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


def md_val_validate(res: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pages = res["doc"].get("pages", [])
    objects = [
        o for p in pages for o in ordered_page_objects(p)
        if not (isinstance(o, dict) and is_page_furniture(o, p))
    ]
    for key, file_key, path_key in (("text", "source_md", "source.md"), ("target_text", "target_md", "target.md")):
        issues.extend(md_val__validate_markdown(
            res[file_key], key, objects, res.get("out_dir"), _preordered=True,
        ))
    for obj in objects:
        src = str(obj.get("text") or "").strip()
        tgt = str(obj.get("target_text") or "").strip()
        if bool(src) != bool(tgt):
            issues.append({"code": "paragraph_alignment_mismatch", "id": obj.get("id")})
    source_images = md_val__IMAGE_RE.findall(res["source_md"].read_text(encoding="utf-8"))
    target_images = md_val__IMAGE_RE.findall(res["target_md"].read_text(encoding="utf-8"))
    if source_images != target_images:
        issues.append({"code": "image_alignment_mismatch"})
    expected_images = list(res.get("figure_refs") or [])
    if expected_images and (source_images != expected_images or target_images != expected_images):
        issues.append({"code": "image_model_alignment_mismatch"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- md_qa ---
def md_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    objects = page.get("objects")
    if not isinstance(objects, list):
        issues.append({"code": "page_objects_missing", "page": pno})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def md_qa_evaluate(res: dict[str, Any]) -> dict[str, Any]:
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


# ---------------------------------------------------------------------------
# Public stage gate entry points
# ---------------------------------------------------------------------------

validate_build = build_val_validate
evaluate_build = build_qa_evaluate
validate_md = md_val_validate
evaluate_md = md_qa_evaluate
_validate_markdown = md_val__validate_markdown


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    build_res = res.get("build") if isinstance(res.get("build"), dict) else res
    issues.extend(build_val_validate_page(build_res, page).get("issues", []))
    md = res.get("md")
    if isinstance(md, dict):
        issues.extend(md_val_validate_page(md, page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    if "build" in res and not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "export_failed")}]}
    issues: list[dict[str, Any]] = []
    build_res = res.get("build") if isinstance(res.get("build"), dict) else res
    issues.extend(build_val_validate(build_res).get("issues", []))
    if isinstance(res.get("md"), dict):
        issues.extend(md_val_validate(res["md"]).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    build_res = res.get("build") if isinstance(res.get("build"), dict) else res
    issues.extend(build_qa_evaluate_page(build_res, page).get("issues", []))
    md = res.get("md")
    if isinstance(md, dict):
        issues.extend(md_qa_evaluate_page(md, page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if "build" in res and not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "export_qa_failed")}]}
    issues: list[dict[str, Any]] = []
    build_res = res.get("build") if isinstance(res.get("build"), dict) else res
    issues.extend(build_qa_evaluate(build_res).get("issues", []))
    if isinstance(res.get("md"), dict):
        issues.extend(md_qa_evaluate(res["md"]).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


__all__ = [
    "_validate_markdown", "evaluate", "evaluate_build", "evaluate_md",
    "evaluate_page", "validate", "validate_build", "validate_md", "validate_page",
]
