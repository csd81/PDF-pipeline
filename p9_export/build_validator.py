from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

from p0_core.io_utils import sha256_file
from p0_core.tex_utils import UNSAFE_TEX_RE

ALLOWED_PDF_STATUSES = {"published", "not_feasible", "not_requested"}
def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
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


def validate(res: dict[str, Any]) -> dict[str, Any]:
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
    if pdf_status not in ALLOWED_PDF_STATUSES:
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
