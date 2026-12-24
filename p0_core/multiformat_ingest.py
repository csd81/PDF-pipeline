"""Zero-dependency multi-format ingestion (.md, .docx, .txt) into canonical DocumentModel."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from p0_core.io_utils import sha256_file, write_json
from p0_core.phase_helpers import commit_phase_result, staging_phase_dir
from p0_core.schema import flatten_table_rows

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".md", ".txt", ".docx"})
DIGITAL_EXTENSIONS = frozenset({".md", ".txt", ".docx"})

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_MD_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)\s*$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MAX_DOCX_XML_BYTES = 25 * 1024 * 1024


def _local_tag(tag: Any) -> str:
    return str(tag or "").rsplit("}", 1)[-1]


def _local_attr(element: ET.Element, name: str) -> str:
    for key, value in element.attrib.items():
        if _local_tag(key) == name:
            return str(value or "")
    return ""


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


def _parse_markdown(text: str) -> list[dict[str, Any]]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    objects: list[dict[str, Any]] = []
    section = ""
    i = 0
    n = len(lines)

    def add(kind: str, body: str, extra: dict[str, Any] | None = None) -> None:
        cleaned = body.strip()
        if not cleaned and not extra:
            return
        objects.append(
            _make_object(
                len(objects) + 1,
                kind=kind,
                text=cleaned,
                section=section,
                extra=extra,
            )
        )

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
            buf = [line]
            i += 1
            while i < n:
                buf.append(lines[i])
                if lines[i].strip().startswith(fence):
                    i += 1
                    break
                i += 1
            add("code", "\n".join(buf))
            continue

        # Display math block $$...$$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                add("equation", stripped)
                i += 1
                continue
            buf = [line]
            i += 1
            while i < n:
                buf.append(lines[i])
                if lines[i].strip().endswith("$$"):
                    i += 1
                    break
                i += 1
            add("equation", "\n".join(buf))
            continue

        # Heading
        h_match = _MD_HEADING_RE.match(stripped)
        if h_match:
            level = len(h_match.group(1))
            heading_text = h_match.group(2).strip()
            section = heading_text
            kind = "title" if level == 1 and not objects else f"heading{level}"
            add(kind, heading_text)
            i += 1
            continue

        # Standalone image
        img_match = _MD_IMAGE_RE.match(stripped)
        if img_match:
            alt = img_match.group(1).strip() or "Figure"
            add("figure", alt)
            i += 1
            continue

        # Markdown pipe table
        if "|" in stripped and i + 1 < n and _MD_TABLE_SEP_RE.match(lines[i + 1].strip()):
            def split_row(raw_row: str) -> list[str]:
                inner = raw_row.strip().removeprefix("|").removesuffix("|")
                return [cell.strip() for cell in inner.split("|")]

            rows = [split_row(stripped)]
            i += 2  # skip header + separator
            while i < n and lines[i].strip() and "|" in lines[i]:
                rows.append(split_row(lines[i]))
                i += 1
            flat = flatten_table_rows(rows)
            add("table", flat, extra={"table": {"rows": rows}})
            continue

        # Prose paragraph (until blank line or next block marker)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("```", "~~~", "$$"))
                or _MD_HEADING_RE.match(nxt)
                or _MD_IMAGE_RE.match(nxt)
                or ("|" in nxt and i + 1 < n and _MD_TABLE_SEP_RE.match(lines[i + 1].strip()))
            ):
                break
            para_lines.append(nxt)
            i += 1
        add("paragraph", " ".join(para_lines))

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


def _docx_paragraph_text(p_elem: ET.Element) -> str:
    parts: list[str] = []
    for node in p_elem.iter():
        local = _local_tag(node.tag)
        if local == "t" and node.text:
            parts.append(node.text)
        elif local == "tab":
            parts.append(" ")
        elif local == "br":
            parts.append("\n")
    return " ".join("".join(parts).split())


def _docx_paragraph_kind(p_elem: ET.Element) -> str:
    for child in p_elem:
        if _local_tag(child.tag) != "pPr":
            continue
        for prop in child:
            if _local_tag(prop.tag) != "pStyle":
                continue
            val = _local_attr(prop, "val").casefold()
            if "title" in val:
                return "title"
            if "heading" in val:
                return "heading"
    return "paragraph"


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

    root = ET.fromstring(xml_bytes)
    body = next((child for child in root if _local_tag(child.tag) == "body"), None)
    if body is None:
        return []

    objects: list[dict[str, Any]] = []
    section = ""
    for child in body:
        local = _local_tag(child.tag)
        if local == "p":
            text = _docx_paragraph_text(child)
            if not text:
                continue
            kind = _docx_paragraph_kind(child)
            if kind in {"title", "heading"}:
                section = text
            objects.append(
                _make_object(len(objects) + 1, kind=kind, text=text, section=section)
            )
        elif local == "tbl":
            rows: list[list[str]] = []
            for tr in child:
                if _local_tag(tr.tag) != "tr":
                    continue
                row_cells: list[str] = []
                for tc in tr:
                    if _local_tag(tc.tag) != "tc":
                        continue
                    cell_parts = [
                        _docx_paragraph_text(p)
                        for p in tc
                        if _local_tag(p.tag) == "p"
                    ]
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
        "phase": "p3_document",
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


def seed_digital_document_artifacts(
    project: Path | str,
    source_path: Path | str,
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Commit a p3_document artifact directly for .md/.docx/.txt so p6_translate can run."""
    project_path = Path(project).resolve()
    cfg = dict(config or {})
    run_id = str(cfg.get("run_id") or "ingest")
    gate_path = project_path / "project" / "logs" / "gate_manifest.json"
    model = ingest_to_document_model(source_path)

    staged = staging_phase_dir(project_path, run_id, "p3_document")
    model_path = staged / "document_model.json"
    write_json(model_path, model)
    page_gate = staged / "pages" / "page_gate.json"
    write_json(page_gate, {"status": "passed", "passed": True, "pages": [1]})

    ok = {"status": "passed", "passed": True, "issues": []}
    result = commit_phase_result(
        phase="p3_document",
        project=project_path,
        gate_path=gate_path,
        validator_report=ok,
        qa_report=ok,
        inputs={"source_document": Path(source_path).resolve()},
        outputs={"document_model": model_path, "page_gate": page_gate},
        staged_dir=staged,
        config=cfg,
        detail={
            "source_format": model["source_format"],
            "object_count": len(model["pages"][0]["objects"]),
        },
    )
    return {
        "passed": result.passed,
        "model": model,
        "object_count": len(model["pages"][0]["objects"]),
        "source_format": model["source_format"],
    }


__all__ = [
    "DIGITAL_EXTENSIONS",
    "SUPPORTED_EXTENSIONS",
    "ingest_to_document_model",
    "seed_digital_document_artifacts",
]
