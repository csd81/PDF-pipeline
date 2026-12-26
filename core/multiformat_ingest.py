"""Multi-format ingestion (.md, .docx, .txt) into canonical DocumentModel."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from markdown_it import MarkdownIt

from core.io_utils import sha256_file
from core.schema import flatten_table_rows

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".md", ".txt", ".docx"})
DIGITAL_EXTENSIONS = frozenset({".md", ".txt", ".docx"})

_MD_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)\s*$")
_DISPLAY_MATH_BLOCK_RE = re.compile(
    r"(?m)^[ \t]*\$\$.*?^[ \t]*\$\$[ \t]*$|^[ \t]*\$\$[^\n]*?\$\$[ \t]*$",
    re.DOTALL,
)
_MD_PARSER = MarkdownIt("commonmark").enable("table")

_MAX_DOCX_XML_BYTES = 25 * 1024 * 1024


def _make_object(
    index: int,
    *,
    kind: str,
    text: str,
    section: str,
    page: int = 1,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    y0 = 36.0 + (index - 1) * 24.0
    obj: dict[str, Any] = {
        "id": f"p{page}_b{index}",
        "page": page,
        "reading_order": index,
        "kind": kind,
        "text": text,
        "bbox": [36.0, y0, 559.0, y0 + 20.0],
        "section": section,
    }
    if extra:
        obj.update(extra)
    return obj


def _append_paragraph_chunks(raw: str, objects: list[dict[str, Any]], section: str) -> None:
    cursor = 0
    for match in _DISPLAY_MATH_BLOCK_RE.finditer(raw):
        if match.start() > cursor:
            text = " ".join(line.strip() for line in raw[cursor:match.start()].splitlines() if line.strip())
            if text:
                objects.append(_make_object(len(objects) + 1, kind="paragraph", text=text, section=section))
        equation = match.group(0).strip()
        if equation:
            objects.append(_make_object(len(objects) + 1, kind="equation", text=equation, section=section))
        cursor = match.end()
    if cursor < len(raw):
        text = " ".join(line.strip() for line in raw[cursor:].splitlines() if line.strip())
        if text:
            objects.append(_make_object(len(objects) + 1, kind="paragraph", text=text, section=section))


def _parse_markdown_segment(segment: str, objects: list[dict[str, Any]], section: str) -> str:
    tokens = _MD_PARSER.parse(segment)
    i = 0
    n = len(tokens)

    def add(kind: str, body: str, extra: dict[str, Any] | None = None) -> None:
        cleaned = body.strip()
        if cleaned or extra:
            objects.append(_make_object(len(objects) + 1, kind=kind, text=cleaned, section=section, extra=extra))

    while i < n:
        tok = tokens[i]
        if tok.type == "fence":
            fence = tok.markup or "```"
            info = (tok.info or "").strip()
            header = f"{fence}{info}" if info else fence
            body = tok.content.rstrip("\n")
            add("code", f"{header}\n{body}\n{fence}" if body else f"{header}\n{fence}")
        elif tok.type == "code_block":
            add("code", f"```\n{tok.content.rstrip(chr(10))}\n```")
        elif tok.type == "heading_open":
            level = int(tok.tag[1:]) if tok.tag.startswith("h") else 1
            heading_text = tokens[i + 1].content.strip() if i + 1 < n else ""
            section = heading_text
            add("title" if level == 1 and not objects else f"heading{level}", heading_text)
            i += 2
        elif tok.type == "table_open":
            rows: list[list[str]] = []
            cur_row: list[str] = []
            i += 1
            while i < n and tokens[i].type != "table_close":
                if tokens[i].type == "tr_open":
                    cur_row = []
                elif tokens[i].type in {"th_open", "td_open"} and i + 1 < n:
                    cur_row.append(tokens[i + 1].content.strip())
                elif tokens[i].type == "tr_close" and cur_row:
                    rows.append(cur_row)
                i += 1
            if rows:
                add("table", flatten_table_rows(rows), extra={"table": {"rows": rows}})
        elif tok.type == "paragraph_open" and i + 1 < n:
            inline_raw = tokens[i + 1].content.strip()
            img_match = _MD_IMAGE_RE.match(inline_raw)
            if img_match:
                add("figure", img_match.group(1).strip() or "Figure")
            elif _DISPLAY_MATH_BLOCK_RE.search(inline_raw):
                _append_paragraph_chunks(inline_raw, objects, section)
            else:
                add("paragraph", " ".join(line.strip() for line in inline_raw.splitlines() if line.strip()))
            i += 2
        i += 1
    return section


def _parse_markdown(text: str) -> list[dict[str, Any]]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    objects: list[dict[str, Any]] = []
    _parse_markdown_segment(normalized, objects, "")
    return objects


def _parse_txt(text: str) -> list[dict[str, Any]]:
    raw_blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    objects: list[dict[str, Any]] = []
    for block in raw_blocks:
        cleaned = " ".join(block.split())
        if cleaned:
            objects.append(
                _make_object(len(objects) + 1, kind="paragraph", text=cleaned, section="")
            )
    return objects


def _docx_paragraph_kind_style(style_name: str) -> str:
    val = str(style_name or "").casefold()
    if "title" in val:
        return "title"
    if "heading" in val:
        return "heading"
    return "paragraph"


def _parse_docx_package(path: Path) -> list[dict[str, Any]]:
    try:
        doc = Document(str(path))
    except Exception as exc:  # noqa: BLE001 - surface malformed DOCX packages as ValueError
        raise ValueError(f"Invalid DOCX package: {path.name}") from exc
    objects: list[dict[str, Any]] = []
    section = ""
    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            text = " ".join(item.text.split())
            if not text:
                continue
            kind = _docx_paragraph_kind_style(item.style.name if item.style is not None else "")
            if kind in {"title", "heading"}:
                section = text
            objects.append(
                _make_object(len(objects) + 1, kind=kind, text=text, section=section)
            )
        elif isinstance(item, Table):
            rows: list[list[str]] = []
            for tr in item.rows:
                row_cells: list[str] = []
                for tc in tr.cells:
                    cell_parts = [" ".join(p.text.split()) for p in tc.paragraphs]
                    row_cells.append(" ".join(p for p in cell_parts if p))
                if any(row_cells):
                    rows.append(row_cells)
            if rows:
                flat = flatten_table_rows(rows)
                objects.append(
                    _make_object(
                        len(objects) + 1,
                        kind="table",
                        text=flat,
                        section=section,
                        extra={"table": {"rows": rows}},
                    )
                )
    return objects


def _parse_docx(path: Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError(f"Invalid DOCX (missing word/document.xml): {path.name}")
        info = zf.getinfo("word/document.xml")
        if info.file_size > _MAX_DOCX_XML_BYTES:
            raise ValueError(f"DOCX document.xml exceeds size limit: {path.name}")
        xml_bytes = zf.read(info)
    prolog = xml_bytes[:65536].upper()
    if b"<!DOCTYPE" in prolog or b"<!ENTITY" in prolog:
        raise ValueError(f"DOCX XML DTD/entities are not allowed: {path.name}")
    return _parse_docx_package(path)


def ingest_to_document_model(source_path: Path | str) -> dict[str, Any]:
    """Parse a .md, .txt, or .docx file into a canonical DocumentModel dictionary."""
    path = Path(source_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")
    ext = path.suffix.lower()
    if ext not in DIGITAL_EXTENSIONS:
        raise ValueError(
            f"Unsupported digital format {ext!r}; expected one of {sorted(DIGITAL_EXTENSIONS)}"
        )

    if ext == ".md":
        objects = _parse_markdown(path.read_text(encoding="utf-8", errors="replace"))
    elif ext == ".txt":
        objects = _parse_txt(path.read_text(encoding="utf-8", errors="replace"))
    else:
        objects = _parse_docx(path)

    page_height = max(842.0, 72.0 + len(objects) * 24.0)
    return {
        "schema_version": 1,
        "phase": "ingest",
        "source_format": ext.lstrip("."),
        "source_filename": path.name,
        "source_sha256": sha256_file(path),
        "page_count": 1,
        "pages": [
            {
                "page": 1,
                "width": 595.0,
                "height": page_height,
                "objects": objects,
                "decisions": [],
                "assets": [],
            }
        ],
    }


__all__ = [
    "DIGITAL_EXTENSIONS",
    "SUPPORTED_EXTENSIONS",
    "ingest_to_document_model",
]
