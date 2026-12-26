"""OOXML (.docx) writer backed by python-docx for canonical DocumentModel / target_document JSON."""
from __future__ import annotations

import io
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from docx import Document
from docx.shared import Pt

from core.furniture import is_page_furniture
from core.io_utils import write_bytes_atomic
from core.schema import has_table_cells, kind_group, ordered_page_objects, table_rows

# Characters that are illegal in XML 1.0 (control chars, lone surrogates, non-characters).
_ILLEGAL_XML_CHARS = re.compile(
    r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]"
)


def _clean_xml(value: Any) -> str:
    return _ILLEGAL_XML_CHARS.sub("", str(value or ""))


def _add_paragraph(doc: Any, text: str, *, style: str | None = None) -> None:
    cleaned = _clean_xml(text).replace("\r\n", "\n").replace("\r", "\n")
    para = doc.add_paragraph(style=style)
    lines = cleaned.split("\n")
    for idx, line in enumerate(lines):
        if idx > 0:
            para.add_run().add_break()
        para.add_run(line)


def _add_table(doc: Any, rows: list[list[str]]) -> None:
    if not rows:
        return
    width = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=width)
    try:
        table.style = "Table Grid"
    except KeyError:
        pass
    for r_idx, row in enumerate(rows):
        padded = list(row) + [""] * (width - len(row))
        for c_idx, cell_val in enumerate(padded):
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            para = cell.paragraphs[0]
            lines = _clean_xml(cell_val).replace("\r\n", "\n").replace("\r", "\n").split("\n")
            for l_idx, line in enumerate(lines):
                if l_idx > 0:
                    para.add_run().add_break()
                para.add_run(line)


def render_docx_bytes(
    doc: Mapping[str, Any],
    *,
    text_key: str = "target_text",
) -> bytes:
    """Serialize a canonical DocumentModel / target_document dict to .docx bytes."""
    docx_doc = Document()
    if "Caption" in docx_doc.styles:
        docx_doc.styles["Caption"].font.italic = True
        docx_doc.styles["Caption"].font.size = Pt(9)
    notes: list[str] = []

    for page in doc.get("pages") or ():
        if not isinstance(page, Mapping):
            continue
        for obj in ordered_page_objects(page):
            if is_page_furniture(obj, dict(page)):
                continue
            kind = str(obj.get("kind") or "paragraph").strip().casefold()
            group = kind_group(kind)
            rows = (
                table_rows(obj, "target_table")
                if text_key == "target_text"
                else table_rows(obj)
            )
            if group == "table" and has_table_cells(rows):
                _add_table(docx_doc, rows)
                continue
            text = str(obj.get(text_key) or obj.get("text") or "").strip()
            if not text:
                continue
            if kind == "title":
                _add_paragraph(docx_doc, text, style="Title")
            elif group == "heading":
                if kind in {"heading3", "heading4", "heading5", "heading6"}:
                    style = "Heading 3"
                elif kind in {"section", "heading2"}:
                    style = "Heading 2"
                else:
                    style = "Heading 1"
                _add_paragraph(docx_doc, text, style=style)
            elif group == "caption":
                _add_paragraph(docx_doc, text, style="Caption")
            elif group == "note":
                notes.append(text)
            else:
                _add_paragraph(docx_doc, text)

    if notes:
        _add_paragraph(docx_doc, "Notes", style="Heading 1")
        for idx, note in enumerate(notes, start=1):
            _add_paragraph(docx_doc, f"[{idx}] {note}")

    buf = io.BytesIO()
    docx_doc.save(buf)
    return buf.getvalue()


def export_docx(
    doc: Mapping[str, Any],
    output_path: Path | str,
    *,
    text_key: str = "target_text",
) -> Path:
    """Write a canonical DocumentModel / target_document to a .docx file atomically."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(dest, render_docx_bytes(doc, text_key=text_key))
    return dest


__all__ = ["export_docx", "render_docx_bytes"]
