"""Zero-dependency OOXML (.docx) writer for canonical DocumentModel / target_document JSON."""
from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from p0_core.furniture import is_page_furniture
from p0_core.io_utils import write_bytes_atomic
from p0_core.schema import kind_group, ordered_page_objects, table_rows

# Characters that are illegal in XML 1.0 (control chars, lone surrogates, non-characters).
_ILLEGAL_XML_CHARS = re.compile(
    r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]"
)


def _xml_text(value: Any) -> str:
    cleaned = _ILLEGAL_XML_CHARS.sub("", str(value or ""))
    return escape(cleaned)

_CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>
"""

_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""

_DOC_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>
"""

_STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:basedOn w:val="Normal"/>
    <w:rPr><w:b/><w:sz w:val="36"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:rPr><w:b/><w:sz w:val="28"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:rPr><w:b/><w:sz w:val="24"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading3">
    <w:name w:val="heading 3"/>
    <w:basedOn w:val="Normal"/>
    <w:rPr><w:b/><w:sz w:val="22"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Caption">
    <w:name w:val="caption"/>
    <w:basedOn w:val="Normal"/>
    <w:rPr><w:i/><w:sz w:val="18"/></w:rPr>
  </w:style>
</w:styles>
"""


def _xml_paragraph(text: str, *, style: str = "") -> str:
    style_xml = f'<w:pPr><w:pStyle w:val="{_xml_text(style)}"/></w:pPr>' if style else ""
    lines = str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    runs: list[str] = []
    for idx, line in enumerate(lines):
        if idx > 0:
            runs.append("<w:r><w:br/></w:r>")
        runs.append(f'<w:r><w:t xml:space="preserve">{_xml_text(line)}</w:t></w:r>')
    return f"<w:p>{style_xml}{''.join(runs)}</w:p>"


def _xml_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    tr_xml: list[str] = []
    for row in rows:
        padded = list(row) + [""] * (width - len(row))
        cells = "".join(f"<w:tc>{_xml_paragraph(str(cell))}</w:tc>" for cell in padded)
        tr_xml.append(f"<w:tr>{cells}</w:tr>")
    return (
        "<w:tbl>"
        '<w:tblPr><w:tblBorders>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        "</w:tblBorders></w:tblPr>"
        + "".join(tr_xml)
        + "</w:tbl>"
    )


def render_docx_bytes(
    doc: Mapping[str, Any],
    *,
    text_key: str = "target_text",
) -> bytes:
    """Serialize a canonical DocumentModel / target_document dict to .docx bytes."""
    body_parts: list[str] = []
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
            has_table_cells = any(str(cell).strip() for row in rows for cell in row)
            if group == "table" and has_table_cells:
                body_parts.append(_xml_table(rows))
                continue
            text = str(obj.get(text_key) or obj.get("text") or "").strip()
            if not text:
                continue
            if kind == "title":
                body_parts.append(_xml_paragraph(text, style="Title"))
            elif group == "heading":
                if kind in {"heading3", "heading4", "heading5", "heading6"}:
                    style = "Heading3"
                elif kind in {"section", "heading2"}:
                    style = "Heading2"
                else:
                    style = "Heading1"
                body_parts.append(_xml_paragraph(text, style=style))
            elif group == "caption":
                body_parts.append(_xml_paragraph(text, style="Caption"))
            elif group == "note":
                notes.append(text)
            else:
                body_parts.append(_xml_paragraph(text))

    if notes:
        body_parts.append(_xml_paragraph("Notes", style="Heading1"))
        for idx, note in enumerate(notes, start=1):
            body_parts.append(_xml_paragraph(f"[{idx}] {note}"))

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}<w:sectPr/></w:body>"
        "</w:document>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", _RELS_XML)
        zf.writestr("word/_rels/document.xml.rels", _DOC_RELS_XML)
        zf.writestr("word/styles.xml", _STYLES_XML)
        zf.writestr("word/document.xml", doc_xml)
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
