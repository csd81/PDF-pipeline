from __future__ import annotations
import os
from pathlib import Path
from typing import Any
from core.geometry import page_origin_offset
from core.io_utils import read_json, sha256_bytes, sha256_file, write_bytes_atomic, write_json
from core.page_selection import parse_page_selection
from core.pdf_access import PdfAccessError, open_authenticated_pdf, resolve_pdf_password
from core.furniture import is_page_furniture
from core.page_strategy import analyze_page
from core.text_utils import coverage_key, sanitize_text
from pipeline.state import committed_artifact_path


def ingest_pdf(project: Path, out_dir: Path, source_pdf: Path, config: dict[str, Any]) -> dict[str, Any]:
    raw = source_pdf.read_bytes()
    if not raw:
        return {"passed": False, "error": "empty_pdf"}
    input_sha256 = sha256_bytes(raw)
    archived = out_dir / "source.pdf"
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
                pages.append({
                    "page": idx, "width": float(rect.width), "height": float(rect.height),
                    "rotation": int(page.rotation), **analyze_page(page),
                })
        warnings_text = str(pymupdf.TOOLS.mupdf_warnings() or "")
        severe = ("syntax error", "broken object", "cannot load", "invalid object",
                  "unexpected end", "truncated", "damaged")
        if any(marker in warnings_text.casefold() for marker in severe):
            structure_warnings = [line for line in warnings_text.splitlines() if line.strip()]
    except PdfAccessError as exc:
        return {"passed": False, "error": exc.code}
    except Exception:  # noqa: BLE001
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
        "schema_version": 1, "source_sha256": input_sha256, "input_sha256": input_sha256,
        "archived_sha256": archived_sha256, "archive_hash_verified": archived_sha256 == input_sha256,
        "size_bytes": len(raw), "page_count": len(pages), "source_page_count": len(pages),
        "selected_pages": selected_pages, "selected_page_count": len(selected_pages), "pages": pages,
    }
    inv_path = out_dir / "inventory.json"
    write_json(inv_path, inventory)
    return {"passed": True, "archived": archived, "inventory_path": inv_path, "inventory": inventory}


def _extract_drawing_rules(page: Any, *, dx: float = 0.0, dy: float = 0.0) -> list[list[float]]:
    try:
        drawings = page.get_drawings()
    except Exception:  # noqa: BLE001 - extraction boundary
        return []
    rules: list[list[float]] = []
    for drawing in drawings:
        rect = drawing.get("rect") if isinstance(drawing, dict) else None
        if rect is None:
            continue
        try:
            x0, y0 = float(rect.x0) - dx, float(rect.y0) - dy
            x1, y1 = float(rect.x1) - dx, float(rect.y1) - dy
        except (AttributeError, TypeError, ValueError):
            continue
        w, h = abs(x1 - x0), abs(y1 - y0)
        if (h <= 2.5 and w >= 2.0) or (w <= 2.5 and h >= 2.0):
            rules.append([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
    return rules


def _rules_in_bbox(rules: list[list[float]], bbox: list[float], margin: float = 2.5) -> int:
    return sum(
        1 for r in rules or ()
        if len(r) == 4
        and float(bbox[0]) - margin <= (float(r[0]) + float(r[2])) / 2.0 <= float(bbox[2]) + margin
        and float(bbox[1]) - margin <= (float(r[1]) + float(r[3])) / 2.0 <= float(bbox[3]) + margin
    )


_MATH_FONT_HINTS = (
    "CMMI", "CMSY", "CMEX", "CMMIB", "CMBSY", "MSBM", "MSAM", "STIX",
    "LATINMODERNMATH", "CAMBRIA MATH", "MATH", "XITS",
    "TEXGYRE", "EUCID", "MTMI", "MTSY", "DSMT", "RSFS", "EUFM", "EUSM",
)
_MATH_TEXT_SYMBOLS = frozenset("∂ΔΣ∑∏∫√∞≈≠≤≥±∓×÷·½¼¾⅓⅔αβγδεζηθικλμνξπρστυφχψωℓ")
_MAX_EQUATION_FRAGMENT_CHARS = 160


def _base_font_name(name: Any) -> str:
    return str(name or "").split("+")[-1].strip()


def _is_math_font(name: Any) -> bool:
    base = _base_font_name(name).upper()
    return any(hint in base for hint in _MATH_FONT_HINTS)


def _page_span_metadata(page: Any, *, dx: float = 0.0, dy: float = 0.0) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except (RuntimeError, ValueError, TypeError, AttributeError):
        return spans
    for block in blocks:
        if int(block.get("type") or 0) == 1:
            continue
        for line in block.get("lines", []) or []:
            line_spans = [sp for sp in (line.get("spans", []) or []) if isinstance(sp, dict)]
            if not line_spans:
                continue
            sizes = [float(sp.get("size") or 0.0) for sp in line_spans]
            base_size = max(sizes) if sizes else 0.0
            origins = [sp.get("origin") for sp in line_spans if isinstance(sp.get("origin"), (list, tuple)) and len(sp.get("origin")) >= 2]
            base_y = (float(origins[0][1]) - dy) if origins else 0.0
            for sp in line_spans:
                box = sp.get("bbox")
                if not (isinstance(box, (list, tuple)) and len(box) == 4):
                    continue
                size = float(sp.get("size") or 0.0)
                origin = sp.get("origin")
                oy = (
                    (float(origin[1]) - dy)
                    if isinstance(origin, (list, tuple)) and len(origin) >= 2
                    else (float(box[3]) - dy)
                )
                is_small = base_size > 0 and size < base_size * 0.85
                spans.append({
                    "text": sanitize_text(sp.get("text") or ""),
                    "font": str(sp.get("font") or ""),
                    "size": size,
                    "bbox": [
                        float(box[0]) - dx, float(box[1]) - dy,
                        float(box[2]) - dx, float(box[3]) - dy,
                    ],
                    "origin_y": oy,
                    "superscript": bool(is_small and oy < base_y - 1.5),
                    "subscript": bool(is_small and oy > base_y + 1.5),
                })
    return spans


def _block_math_metadata(block: dict[str, Any], spans: list[dict[str, Any]],
                         rules: list[list[float]]) -> dict[str, Any]:
    bbox = block["bbox"]
    x0, y0, x1, y1 = bbox
    inside: list[dict[str, Any]] = []
    for sp in spans:
        sb = sp["bbox"]
        cx, cy = (sb[0] + sb[2]) / 2.0, (sb[1] + sb[3]) / 2.0
        ix = max(0.0, min(x1, sb[2]) - max(x0, sb[0]))
        iy = max(0.0, min(y1, sb[3]) - max(y0, sb[1]))
        if (x0 - 1.5 <= cx <= x1 + 1.5 and y0 - 1.5 <= cy <= y1 + 1.5) or (
            ix * iy > 0.25 * max(1.0, (sb[2] - sb[0]) * (sb[3] - sb[1]))
        ):
            inside.append(sp)
    text_spans = [sp for sp in inside if any(not ch.isspace() for ch in str(sp.get("text") or ""))]
    visible_spans = text_spans or inside
    font_names = sorted({_base_font_name(sp["font"]) for sp in visible_spans if sp["font"]})
    font_sizes = sorted({round(sp["size"], 2) for sp in visible_spans if sp["size"] > 0})
    size_weight: dict[float, int] = {}
    name_weight: dict[str, int] = {}
    for sp in text_spans:
        chars = sum(1 for ch in str(sp.get("text") or "") if not ch.isspace())
        if chars <= 0:
            continue
        if sp["size"] > 0:
            size_weight[round(sp["size"], 2)] = size_weight.get(round(sp["size"], 2), 0) + chars
        if sp["font"]:
            base_name = _base_font_name(sp["font"])
            name_weight[base_name] = name_weight.get(base_name, 0) + chars
    primary_font_size = max(size_weight, key=size_weight.get) if size_weight else (
        max(font_sizes) if font_sizes else None
    )
    primary_font_name = max(name_weight, key=name_weight.get) if name_weight else ""
    math_fonts = sorted({sp["font"] for sp in inside if _is_math_font(sp["font"])})
    math_spans = sum(
        1 for sp in inside
        if _is_math_font(sp["font"]) or any(ch in _MATH_TEXT_SYMBOLS for ch in sp["text"])
    )
    superscripts = sum(1 for sp in inside if sp["superscript"])
    subscripts = sum(1 for sp in inside if sp["subscript"])
    vector_rules = _rules_in_bbox(rules, bbox, margin=2.5)
    horizontal_rules = 0
    vertical_rules = 0
    for rule in rules:
        cx, cy = (rule[0] + rule[2]) / 2.0, (rule[1] + rule[3]) / 2.0
        if not (x0 - 2.5 <= cx <= x1 + 2.5 and y0 - 2.5 <= cy <= y1 + 2.5):
            continue
        if (rule[2] - rule[0]) >= (rule[3] - rule[1]):
            horizontal_rules += 1
        else:
            vertical_rules += 1
    span_count = len(inside)
    ratio = round(math_spans / span_count, 4) if span_count else 0.0
    score = round(min(1.0, ratio + 0.15 * (superscripts + subscripts) + 0.2 * horizontal_rules
                      + (0.4 if math_fonts else 0.0)), 4)
    return {
        "font_names": font_names,
        "font_sizes": font_sizes,
        "primary_font_size": primary_font_size,
        "primary_font_name": primary_font_name,
        "math_fonts": math_fonts,
        "math_span_count": math_spans,
        "math_span_ratio": ratio,
        "superscript_span_count": superscripts,
        "subscript_span_count": subscripts,
        "vector_rule_count": vector_rules,
        "horizontal_rule_count": horizontal_rules,
        "vertical_rule_count": vertical_rules,
        "has_vector_grid": bool(horizontal_rules >= 2 and vertical_rules >= 2),
        "has_fraction_rule": bool(horizontal_rules >= 1),
        "math_score": score,
        "has_math": bool(math_fonts or math_spans or superscripts or subscripts or vector_rules or horizontal_rules),
        "math_candidate": bool(math_fonts or ratio >= 0.5 or (horizontal_rules >= 1 and math_spans >= 1)),
    }


def _is_math_fragment_block(block: dict[str, Any]) -> bool:
    """Identify short display-math fragments extracted as separate native blocks."""
    text = str(block.get("text") or "").strip()
    if not text or len(text) > _MAX_EQUATION_FRAGMENT_CHARS:
        return False
    if not block.get("math_candidate"):
        return False
    try:
        ratio = float(block.get("math_span_ratio") or 0.0)
    except (TypeError, ValueError):
        return False
    if ratio < 0.5:
        return False
    math_fonts = [str(name) for name in (block.get("math_fonts") or ()) if str(name).strip()]
    primary_font = str(block.get("primary_font_name") or "")
    # Require either a math-primary font, three distinct math fonts, or a very
    # high math-span ratio with at least two math fonts so author names,
    # footnotes, and prose with inline symbols stay paragraphs.
    return (
        _is_math_font(primary_font)
        or len(math_fonts) >= 3
        or (ratio >= 0.75 and len(math_fonts) >= 2)
    )


def _round_bbox(raw: Any, *, dx: float = 0.0, dy: float = 0.0) -> list[float]:
    x0, y0, x1, y1 = (float(v) for v in raw[:4])
    x0 -= dx
    x1 -= dx
    y0 -= dy
    y1 -= dy
    return [round(min(x0, x1), 3), round(min(y0, y1), 3), round(max(x0, x1), 3), round(max(y0, y1), 3)]



def _extract_images(doc: Any, page: Any, page_no: int, assets_dir: Path,
                    asset_paths: list[tuple[str, Path]],
                    errors: list[dict[str, Any]] | None = None,
                    *, dx: float = 0.0, dy: float = 0.0) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    try:
        infos = list(page.get_image_info(xrefs=True))
    except Exception as exc:  # noqa: BLE001 - extraction boundary
        if errors is not None:
            errors.append({"page": page_no, "code": "image_inventory_error", "detail": type(exc).__name__})
        return images
    saved: dict[int, tuple[str, int, int, str]] = {}
    for info in infos:
        xref = int(info.get("xref") or 0)
        if xref <= 0:
            continue
        if xref not in saved:
            try:
                extracted = doc.extract_image(xref)
            except Exception as exc:  # noqa: BLE001 - extraction boundary
                if errors is not None:
                    errors.append({"page": page_no, "code": "image_extract_failed", "xref": xref,
                                   "detail": type(exc).__name__})
                continue
            data = extracted.get("image")
            if not isinstance(data, (bytes, bytearray)) or not data:
                continue
            ext = str(extracted.get("ext") or "png").lower().replace("jpeg", "jpg")
            digest = sha256_bytes(bytes(data))
            filename = f"{digest[:16]}.{ext}"
            assets_dir.mkdir(parents=True, exist_ok=True)
            target = assets_dir / filename
            if not target.is_file():
                write_bytes_atomic(target, bytes(data))
            asset_key = f"asset_{digest[:16]}"
            if not any(existing_key == asset_key for existing_key, _ in asset_paths):
                asset_paths.append((asset_key, target))
            saved[xref] = (filename, int(extracted.get("width") or 0), int(extracted.get("height") or 0), digest)
        filename, width, height, digest = saved[xref]
        bbox = _round_bbox(info.get("bbox") or [0, 0, 0, 0], dx=dx, dy=dy)
        page_w, page_h = float(page.rect.width), float(page.rect.height)
        clipped = _round_bbox([
            max(0.0, min(page_w, bbox[0])),
            max(0.0, min(page_h, bbox[1])),
            max(0.0, min(page_w, bbox[2])),
            max(0.0, min(page_h, bbox[3])),
        ])
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            continue
        images.append({
            "id": f"p{page_no}_img{len(images) + 1}",
            "xref": xref,
            "bbox": clipped,
            "width": width,
            "height": height,
            "sha256": digest,
            "asset_file": filename,
        })
    return images


def _extract_links(page: Any, page_no: int, errors: list[dict[str, Any]] | None = None,
                   *, dx: float = 0.0, dy: float = 0.0) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    try:
        raw_links = list(page.get_links() or [])
    except Exception as exc:  # noqa: BLE001 - extraction boundary
        if errors is not None:
            errors.append({"page": page_no, "code": "link_extraction_failed", "detail": type(exc).__name__})
        return links
    for link in raw_links:
        if not isinstance(link, dict):
            continue
        bbox = link.get("from")
        links.append({
            "kind": str(link.get("kind") or ""),
            "page": link.get("page"),
            "uri": link.get("uri"),
            "file": link.get("file"),
            "bbox": _round_bbox(bbox, dx=dx, dy=dy) if bbox is not None else None,
        })
    return links


def _extract_embedded_files(
    doc: Any, assets_dir: Path, asset_paths: list[tuple[str, Path]],
    extraction_errors: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    embedded: list[dict[str, Any]] = []
    try:
        for name in list(doc.embfile_names() or []):
            info = doc.embfile_info(name) or {}
            data = doc.embfile_get(name)
            if not isinstance(data, (bytes, bytearray)):
                continue
            digest = sha256_bytes(bytes(data))
            ext = Path(str(name)).suffix.lower().lstrip(".") or "bin"
            filename = f"emb_{digest[:16]}.{ext}"
            assets_dir.mkdir(parents=True, exist_ok=True)
            target = assets_dir / filename
            if not target.is_file():
                write_bytes_atomic(target, bytes(data))
                asset_paths.append((f"embedded_{digest[:16]}", target))
            embedded.append({
                "name": str(name), "size_bytes": int(info.get("size") or len(data)),
                "sha256": digest, "asset_file": filename,
            })
    except Exception as exc:  # noqa: BLE001 - extraction boundary
        extraction_errors.append({"page": 0, "code": "embedded_files_failed", "detail": type(exc).__name__})
        return []
    return embedded


def _extract_page(
    doc: Any, page: Any, idx: int, assets_dir: Path, asset_paths: list[tuple[str, Path]],
    extraction_errors: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dx, dy = page_origin_offset(page)
    blocks: list[dict[str, Any]] = []
    spans = _page_span_metadata(page, dx=dx, dy=dy)
    rules = _extract_drawing_rules(page, dx=dx, dy=dy)
    page_height = float(page.rect.height)
    raw_text = sanitize_text(page.get_text("text") or "")
    for raw in page.get_text("blocks"):
        if len(raw) < 7 or int(raw[6]) != 0:
            continue
        text = sanitize_text(raw[4] or "").strip()
        if not text:
            continue
        block = {
            "id": f"p{idx}_b{len(blocks) + 1}", "kind": "paragraph",
            "text": text, "bbox": _round_bbox(raw[:4], dx=dx, dy=dy),
        }
        block.update(_block_math_metadata(block, spans, rules))
        if _is_math_fragment_block(block):
            block["kind"] = "equation"
        block["furniture"] = bool(is_page_furniture(block, {"height": page_height}))
        blocks.append(block)
    raw_font_list = [str(font[3]) for font in page.get_fonts() if len(font) > 3 and font[3]]
    fonts = sorted({name for name in raw_font_list if name})
    images = _extract_images(
        doc, page, idx, assets_dir, asset_paths, extraction_errors, dx=dx, dy=dy,
    )
    links = _extract_links(page, idx, extraction_errors, dx=dx, dy=dy)
    assets = [{"page": idx, **asset} for asset in images]
    extracted_text = " ".join(str(block.get("text") or "") for block in blocks)
    raw_xrefs = {
        int(info[0]) for info in page.get_images(full=True)
        if info and isinstance(info[0], (int, float)) and int(info[0]) > 0
    }
    extracted_xrefs = {int(image.get("xref") or 0) for image in images if int(image.get("xref") or 0) > 0}
    coverage = {
        "text_block_count": len(blocks), "image_count": len(images), "font_count": len(fonts),
        "has_text": bool(blocks), "has_visual": bool(images),
        "raw_text_chars": len(raw_text), "extracted_text_chars": len(extracted_text),
        "raw_image_count": len(raw_xrefs), "raw_font_count": len(set(raw_font_list)),
        "text_complete": coverage_key(raw_text) == coverage_key(extracted_text),
        "visual_complete": raw_xrefs == extracted_xrefs,
        "font_complete": set(raw_font_list) == set(fonts),
    }
    page_doc = {
        "page": idx,
        "origin": [round(dx, 3), round(dy, 3)],
        "origin_normalized": True,
        "width": round(float(page.rect.width), 3),
        "height": round(float(page.rect.height), 3), "rotation": int(page.rotation),
        "blocks": blocks, "fonts": fonts, "images": images, "links": links,
        "image_count": len(images), "coverage": coverage, **analyze_page(page),
    }
    return page_doc, assets


def _mark_repeated_furniture(pages: list[dict[str, Any]]) -> None:
    repeated: dict[str, set[int]] = {}
    for page in pages:
        height = float(page.get("height") or 0.0)
        for block in page.get("blocks", []):
            text = " ".join(str(block.get("text") or "").split()).casefold()
            bbox = block.get("bbox") or [0, 0, 0, 0]
            if not text or len(text) > 120 or height <= 0:
                continue
            if float(bbox[3]) <= height * 0.12 or float(bbox[1]) >= height * 0.88:
                repeated.setdefault(text, set()).add(int(page.get("page") or 0))
    repeated_texts = {text for text, pset in repeated.items() if len(pset) >= 2}
    for page in pages:
        height = float(page.get("height") or 0.0)
        for block in page.get("blocks", []):
            text = " ".join(str(block.get("text") or "").split()).casefold()
            bbox = block.get("bbox") or [0, 0, 0, 0]
            if not block.get("furniture") and text in repeated_texts and height > 0:
                if float(bbox[3]) <= height * 0.12 or float(bbox[1]) >= height * 0.88:
                    block["furniture"] = True


def _native_coverage(pages: list[dict[str, Any]], assets_out: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "page_count": len(pages),
        "text_block_count": sum(len(p.get("blocks", [])) for p in pages),
        "image_count": sum(len(p.get("images", [])) for p in pages),
        "font_count": sum(len(p.get("fonts", [])) for p in pages),
        "asset_count": len(assets_out),
        "pages_with_text": sum(1 for p in pages if p.get("blocks")),
        "pages_with_visuals": sum(1 for p in pages if p.get("images")),
        "born_digital_page_count": sum(1 for p in pages if p.get("page_type") == "born_digital"),
        "scanned_page_count": sum(1 for p in pages if p.get("page_type") == "scanned"),
        "native_first_page_count": sum(1 for p in pages if p.get("strategy") == "native_first"),
        "vision_ocr_page_count": sum(1 for p in pages if p.get("strategy") == "vision_ocr"),
    }


def _extract_single_page(
    pdf_path: Path, password: str | None, idx: int, assets_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[str, Path]], list[dict[str, Any]]]:
    local_asset_paths: list[tuple[str, Path]] = []
    local_errors: list[dict[str, Any]] = []
    with open_authenticated_pdf(pdf_path, password=password) as doc:
        page = doc[idx - 1]
        page_doc, assets = _extract_page(
            doc, page, idx, assets_dir, local_asset_paths, local_errors,
        )
    return page_doc, assets, local_asset_paths, local_errors


def extract_native(project: Path, out_dir: Path, config: dict[str, Any],
                   p1_dir: Path | None = None) -> dict[str, Any]:
    from pipeline.state import resolve_resource_limits
    from core.execution import run_bounded

    p1_dir = Path(p1_dir) if p1_dir is not None else committed_artifact_path(project, "ingest")
    inv = read_json(p1_dir / "inventory.json")
    selected_pages = sorted(inv.get("selected_pages") or [p.get("page") for p in inv.get("pages", [])])
    pdf_path = p1_dir / "source.pdf"
    password = resolve_pdf_password(config)
    pages: list[dict[str, Any]] = []
    assets_out: list[dict[str, Any]] = []
    asset_paths: list[tuple[str, Path]] = []
    assets_dir = out_dir / "assets"
    extraction_errors: list[dict[str, Any]] = []
    pdf_metadata: dict[str, str] = {}
    embedded: list[dict[str, Any]] = []
    cpu_workers = resolve_resource_limits(config)["cpu"]

    try:
        with open_authenticated_pdf(pdf_path, password=password) as doc:
            raw_meta = dict(doc.metadata or {})
            pdf_metadata = {key: str(raw_meta.get(key) or "") for key in ("title", "author", "producer", "creator")}
            embedded = _extract_embedded_files(doc, assets_dir, asset_paths, extraction_errors)
            if cpu_workers <= 1 or len(selected_pages) <= 1:
                for idx in selected_pages:
                    if 1 <= idx <= doc.page_count:
                        page_doc, assets = _extract_page(
                            doc, doc[idx - 1], idx, assets_dir, asset_paths, extraction_errors,
                        )
                        pages.append(page_doc)
                        assets_out.extend(assets)
    except PdfAccessError as exc:
        return {"passed": False, "error": exc.code}

    if cpu_workers > 1 and len(selected_pages) > 1:
        try:
            results = run_bounded(
                lambda idx: _extract_single_page(pdf_path, password, idx, assets_dir),
                selected_pages,
                cpu_workers,
            )
        except PdfAccessError as exc:
            return {"passed": False, "error": exc.code}
        seen_asset_keys = {key for key, _ in asset_paths}
        for page_doc, assets, local_paths, local_errors in results:
            pages.append(page_doc)
            assets_out.extend(assets)
            extraction_errors.extend(local_errors)
            for key, path in local_paths:
                if key not in seen_asset_keys:
                    seen_asset_keys.add(key)
                    asset_paths.append((key, path))

    _mark_repeated_furniture(pages)
    doc = {
        "schema_version": 1, "source_sha256": inv["source_sha256"],
        "pdf_metadata": pdf_metadata, "page_count": len(pages), "pages": pages,
        "assets": assets_out, "embedded_files": embedded,
        "extraction_errors": extraction_errors,
        "coverage": _native_coverage(pages, assets_out),
    }
    out_path = out_dir / "extracted.json"
    write_json(out_path, doc)
    return {"passed": True, "path": out_path, "doc": doc, "inventory": inv,
            "out_dir": out_dir, "asset_paths": asset_paths}
