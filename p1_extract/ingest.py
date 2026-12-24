from __future__ import annotations
import os
from pathlib import Path
from typing import Any
from p0_core.io_utils import sha256_bytes, sha256_file, write_bytes_atomic, write_json
from p0_core.page_selection import parse_page_selection
from p0_core.errors import InsufficientDiskSpaceError
from p0_core.page_strategy import analyze_page
from p0_core.resources import ensure_disk_capacity
from p0_core.pdf_access import PdfAccessError, open_authenticated_pdf, resolve_pdf_password


def ingest_pdf(project: Path, out_dir: Path, source_pdf: Path, config: dict[str, Any]) -> dict[str, Any]:
    raw = source_pdf.read_bytes()
    if not raw:
        return {"passed": False, "error": "empty_pdf"}
    input_sha256 = sha256_bytes(raw)
    archived = out_dir / "source.pdf"
    try:
        ensure_disk_capacity(archived, len(raw))
    except InsufficientDiskSpaceError as exc:
        return {"passed": False, "error": "insufficient_disk_space", "detail": exc.to_dict()}
    write_bytes_atomic(archived, raw)
    os.chmod(archived, 0o444)
    archived_sha256 = sha256_file(archived)
    if archived_sha256 != input_sha256:
        return {"passed": False, "error": "archive_hash_mismatch",
                "input_sha256": input_sha256, "archived_sha256": archived_sha256}
    password = resolve_pdf_password(config)
    pages: list[dict[str, Any]] = []
    structure_warnings: list[str] = []
    try:
        import pymupdf
        pymupdf.TOOLS.reset_mupdf_warnings()
        with open_authenticated_pdf(archived, password=password) as doc:
            for idx, page in enumerate(doc, 1):
                rect = page.rect
                if float(rect.width) <= 0 or float(rect.height) <= 0:
                    return {"passed": False, "error": "pdf_page_damaged", "page": idx}
                try:
                    page.get_pixmap(dpi=18)
                except Exception:  # noqa: BLE001 - damaged page content
                    return {"passed": False, "error": "pdf_page_damaged", "page": idx}
                analysis = analyze_page(page)
                pages.append({
                    "page": idx,
                    "width": float(rect.width),
                    "height": float(rect.height),
                    "rotation": int(page.rotation),
                    **analysis,
                })
        warnings_text = str(pymupdf.TOOLS.mupdf_warnings() or "")
        severe = ("syntax error", "broken object", "cannot load", "invalid object",
                  "unexpected end", "truncated", "damaged")
        if any(marker in warnings_text.casefold() for marker in severe):
            structure_warnings = [line for line in warnings_text.splitlines() if line.strip()]
    except PdfAccessError as exc:
        return {"passed": False, "error": exc.code}
    except Exception:  # noqa: BLE001 - parser boundary
        return {"passed": False, "error": "pdf_damaged"}
    if not pages:
        return {"passed": False, "error": "empty_pdf"}
    if structure_warnings:
        return {"passed": False, "error": "pdf_damaged", "warnings": structure_warnings[:5]}
    all_page_numbers = [p["page"] for p in pages]
    try:
        selected_pages = parse_page_selection(config.get("pages"))
    except ValueError:
        return {"passed": False, "error": "invalid_page_selection"}
    if selected_pages is None:
        selected_pages = all_page_numbers
    if not selected_pages or any(page not in all_page_numbers for page in selected_pages):
        return {"passed": False, "error": "invalid_page_selection"}
    inventory = {
        "schema_version": 1,
        "source_sha256": input_sha256,
        "input_sha256": input_sha256,
        "archived_sha256": archived_sha256,
        "archive_hash_verified": archived_sha256 == input_sha256,
        "size_bytes": len(raw),
        "page_count": len(pages),
        "source_page_count": len(pages),
        "selected_pages": selected_pages,
        "selected_page_count": len(selected_pages),
        "pages": pages,
    }
    inv_path = out_dir / "inventory.json"
    write_json(inv_path, inventory)
    return {"passed": True, "archived": archived, "inventory_path": inv_path, "inventory": inventory}
