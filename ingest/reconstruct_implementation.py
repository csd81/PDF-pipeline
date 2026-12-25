from __future__ import annotations
from pathlib import Path
from typing import Any
from core.errors import InsufficientDiskSpaceError
from core.io_utils import read_json, sha256_file, write_bytes_atomic, write_text_atomic
from core.resources import ensure_disk_capacity
from core.geometry import bbox_area, bbox_intersection
from core.layout_render import (
    VISUAL_KINDS,
    crop_vector_pdf,
    equation_needs_vector_fallback,
    expand_figure_bbox,
    fit_box_for_text,
    fit_font_size,
    font_for_measure,
    is_math_text,
    layout_preamble,
    pdf_text_lines_with_text,
    pdf_vector_rules,
    resolve_overlaps,
    rules_in_bbox,
    source_font_family,
    source_render_width,
    text_fits_box,
    textblock,
)
from core.phase_helpers import committed_artifact_path
from core.schema import kind_group
from core.text_utils import safe_filename_stem
from core.tex_utils import LATEX_POSTAMBLE, compile_tex_to_pdf, render_text_with_math


def _crop_visual_asset(source_pdf: Path, page_number: int, bbox: list[float], out_path: Path) -> bool:
    try:
        import pymupdf
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(str(source_pdf)) as doc:
            index = int(page_number) - 1
            if index < 0 or index >= doc.page_count:
                return False
            src_page = doc[index]
            dx, dy = float(src_page.rect.x0), float(src_page.rect.y0)
            bx0, by0, bx1, by1 = (float(v) for v in bbox[:4])
            clip = pymupdf.Rect(bx0 + dx, by0 + dy, bx1 + dx, by1 + dy) & src_page.rect
            if clip.is_empty or clip.width < 1 or clip.height < 1:
                return False
            write_bytes_atomic(out_path, src_page.get_pixmap(clip=clip, dpi=144).tobytes("png"))
            return out_path.is_file()
    except Exception:  # noqa: BLE001 - renderer boundary
        return False


def _bbox_iou(a: Any, b: Any) -> float:
    if not (isinstance(a, list) and len(a) == 4 and isinstance(b, list) and len(b) == 4):
        return 0.0
    try:
        inter = bbox_intersection(a, b)
        union = bbox_area(a) + bbox_area(b) - inter
    except (TypeError, ValueError):
        return 0.0
    return inter / union if union > 0 else 0.0


def _match_embedded_visual_asset(
    obj: dict[str, Any], page_assets: list[Any], project: Path | None,
    *, p1_assets_dir: Path | None = None,
) -> tuple[Path, list[float]] | None:
    if project is None and p1_assets_dir is None:
        return None
    obj_box = obj.get("bbox")
    best: tuple[float, Path, list[float]] | None = None
    for asset in page_assets:
        if not isinstance(asset, dict):
            continue
        asset_rel = asset.get("asset_path") or asset.get("source_file")
        if not isinstance(asset_rel, str) or not asset_rel:
            continue
        candidates = [project / asset_rel] if project is not None else []
        if p1_assets_dir is not None and asset.get("source_file"):
            candidates.append(Path(p1_assets_dir) / str(asset["source_file"]))
        if project is not None and asset.get("source_file"):
            candidates.append(project / "project/artifacts/ingest/assets" / str(asset["source_file"]))
        asset_path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if asset_path is None:
            continue
        asset_box = asset.get("bbox")
        if not isinstance(asset_box, list) or len(asset_box) != 4:
            asset_box = obj_box
        try:
            box = [float(v) for v in asset_box]
            score = _bbox_iou(obj_box, box)
        except (TypeError, ValueError):
            continue
        if score <= 0.0:
            continue
        if best is None or score > best[0]:
            best = (score, asset_path, box)
    if best is None or best[0] < 0.35:
        return None
    return best[1], best[2]


def render_latex(model: dict[str, Any], *, out_dir: Path | None = None,
                 source_pdf: Path | None = None,
                 project: Path | None = None,
                 p1_assets_dir: Path | None = None) -> tuple[str, list[tuple[str, Path]]]:
    pages = model.get("pages", [])
    first_page = pages[0] if pages else {}
    page_width = float(first_page.get("width") or 595.0)
    page_height = float(first_page.get("height") or 842.0)
    body: list[str] = []
    asset_paths: list[tuple[str, Path]] = []
    measure_font = font_for_measure()
    prev_size = (round(page_width, 2), round(page_height, 2))
    for page_index, page in enumerate(pages):
        pno = page.get("page", page_index + 1)
        width = float(page.get("width") or page_width)
        height = float(page.get("height") or page_height)
        entries: list[str] = [f"% PAGE {pno}"]
        if (round(width, 2), round(height, 2)) != prev_size:
            entries.append(f"\\pdfpagewidth={width:.2f}bp\\pdfpageheight={height:.2f}bp")
            prev_size = (round(width, 2), round(height, 2))
        objects = [o for o in page.get("objects", []) if isinstance(o, dict)]
        if not objects:
            entries.append("\\mbox{}")
        page_text_lines = pdf_text_lines_with_text(source_pdf, int(pno)) if source_pdf and source_pdf.is_file() else []
        vector_rules = pdf_vector_rules(source_pdf, int(pno)) if source_pdf and source_pdf.is_file() else []
        resolved = resolve_overlaps(objects, width, height)
        for obj in objects:
            oid = str(obj.get("id") or f"p{pno}_obj")
            x0, y0, x1, y1 = resolved.get(oid, [36.0, 36.0, max(37.0, width - 36.0), min(height - 36.0, 750.0)])
            box_w = max(1.0, x1 - x0)
            box_h = max(1.0, y1 - y0)
            text = str(obj.get("text") or "")
            kind = str(obj.get("kind") or "").strip().casefold()
            entries.append(f"% OBJ {oid}")
            safe_id = safe_filename_stem(oid)
            if kind in VISUAL_KINDS and out_dir is not None:
                embedded = _match_embedded_visual_asset(
                    obj, page.get("assets", []), project, p1_assets_dir=p1_assets_dir,
                )
                if embedded is not None:
                    embedded_path, embedded_box = embedded
                    suffix = embedded_path.suffix or ".png"
                    asset = out_dir / "assets" / f"{safe_id}{suffix}"
                    asset.parent.mkdir(parents=True, exist_ok=True)
                    write_bytes_atomic(asset, embedded_path.read_bytes())
                    asset_paths.append((f"asset_{safe_id}", asset))
                    cx0, cy0, cx1, cy1 = embedded_box
                    entries.append(textblock(
                        cx0, cy0, max(1.0, cx1 - cx0), max(1.0, cy1 - cy0),
                        f"\\includegraphics[width=\\linewidth,height={max(1.0, cy1 - cy0):.2f}bp,keepaspectratio]{{assets/{asset.name}}}",
                    ))
                    continue
                if source_pdf and source_pdf.is_file():
                    asset = out_dir / "assets" / f"{safe_id}.png"
                    crop_box = expand_figure_bbox(obj, page.get("objects", []), width, height, text_lines=page_text_lines)
                    if _crop_visual_asset(source_pdf, int(pno), crop_box, asset):
                        asset_paths.append((f"asset_{safe_id}", asset))
                        cx0, cy0, cx1, cy1 = crop_box
                        entries.append(textblock(
                            cx0, cy0, max(1.0, cx1 - cx0), max(1.0, cy1 - cy0),
                            f"\\includegraphics[width=\\linewidth,height={max(1.0, cy1 - cy0):.2f}bp,keepaspectratio]{{assets/{asset.name}}}",
                        ))
                        continue
            if not text.strip():
                continue
            is_equation = kind_group(kind) == "equation" or is_math_text(text)
            if (is_equation and out_dir is not None and source_pdf and source_pdf.is_file()
                    and equation_needs_vector_fallback(text, vector_rules=rules_in_bbox(vector_rules, [x0, y0, x1, y1]))):
                vector_asset = out_dir / "assets" / f"{safe_id}_vector.pdf"
                if vector_asset.parent.is_dir() or (vector_asset.parent.mkdir(parents=True, exist_ok=True) is None):
                    if crop_vector_pdf(source_pdf, int(pno), [x0, y0, x1, y1], vector_asset):
                        asset_paths.append((f"vector_{safe_id}", vector_asset))
                        entries.append(textblock(
                            x0, y0, box_w, box_h,
                            f"\\includegraphics[width=\\linewidth,height={box_h:.2f}bp,keepaspectratio]{{assets/{vector_asset.name}}}",
                        ))
                        continue
            other_boxes = [box for oid2, box in resolved.items() if oid2 != oid]
            primary_font_name = str(obj.get("primary_font_name") or "")
            font_names = " ".join(str(v) for v in ([primary_font_name] if primary_font_name else obj.get("font_names") or [])).casefold()
            primary_size = obj.get("primary_font_size")
            source_sizes = [
                float(v) for v in (obj.get("font_sizes") or [])
                if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0
            ]
            if isinstance(primary_size, (int, float)) and not isinstance(primary_size, bool) and float(primary_size) > 0:
                preferred_size = float(primary_size)
            else:
                preferred_size = max(source_sizes) if source_sizes else None
            bold = any(token in font_names for token in ("bold", "black", "heavy"))
            italic = any(token in font_names for token in ("italic", "oblique"))
            font_family = source_font_family(primary_font_name or font_names)
            object_font = font_for_measure(font_family, bold=bold, italic=italic) or measure_font
            if preferred_size is not None:
                box = [x0, y0, x1, y1]
                if text_fits_box(text, box_w, box_h, object_font, preferred_size):
                    font_size = preferred_size
                else:
                    font_size = fit_font_size(
                        text, box_w, box_h, object_font, min_size=min(4.0, preferred_size),
                        max_size=preferred_size,
                        width_scale=0.72 if is_equation else 1.08,
                        line_factor=1.08, height_scale=1.0,
                    )
            else:
                box, font_size = fit_box_for_text(
                    [x0, y0, x1, y1], text, other_boxes, width, height, object_font,
                    min_readable=4.0, expand=kind not in VISUAL_KINDS,
                    width_scale=0.72 if is_equation else 1.0,
                )
            resolved[oid] = box
            x0, y0, x1, y1 = box
            box_w, box_h = max(1.0, x1 - x0), max(1.0, y1 - y0)
            render_w = source_render_width(text, box_w, x0, width, object_font, font_size)
            rendered = render_text_with_math(text, inline_equations=True)
            entries.append(textblock(
                x0, y0, render_w, box_h, rendered, font_size=font_size,
                bold=bold, italic=italic, font_family=font_family,
            ))
        visual_ids = {
            safe_filename_stem(str(o.get("id") or ""))
            for o in objects
            if str(o.get("kind") or "").strip().casefold() in VISUAL_KINDS
        }
        if visual_ids and len(entries) > 2:
            header, rest = entries[:1], entries[1:]
            chunks: list[list[str]] = []
            current: list[str] = []
            for entry in rest:
                if entry.startswith("% OBJ ") and current:
                    chunks.append(current)
                    current = [entry]
                else:
                    current.append(entry)
            if current:
                chunks.append(current)
            background = [
                chunk for chunk in chunks
                if chunk and chunk[0].startswith("% OBJ ")
                and chunk[0][6:].strip() in visual_ids
                and any("\\includegraphics" in entry for entry in chunk)
            ]
            foreground = [chunk for chunk in chunks if chunk not in background]
            entries = header + [entry for chunk in background + foreground for entry in chunk]
        entries.append("\\null")
        body.append("\n\n".join(entries))
    tex = layout_preamble(page_width, page_height) + "\n\\clearpage\n".join(body) + LATEX_POSTAMBLE
    return tex, asset_paths


def reconstruct(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, p1_dir: Path | None = None, p3_dir: Path | None = None,
) -> dict[str, Any]:
    p1_root = Path(p1_dir) if p1_dir is not None else committed_artifact_path(project, "ingest")
    p3_root = Path(p3_dir) if p3_dir is not None else committed_artifact_path(project, "ingest")
    model = read_json(p3_root / "document_model.json")
    source_pdf = p1_root / "source.pdf"
    source_matches = source_pdf.is_file() and sha256_file(source_pdf) == model.get("source_sha256")
    tex_path = out_dir / "document.tex"
    pdf_path = out_dir / "document.pdf"
    tex, asset_paths = render_latex(
        model, out_dir=out_dir, source_pdf=source_pdf, project=project,
        p1_assets_dir=p1_root / "assets",
    )
    write_text_atomic(tex_path, tex)
    if not source_matches:
        return {
            "passed": False,
            "error": "source_hash_mismatch",
            "tex_path": tex_path,
            "pdf_path": pdf_path,
            "model": model,
            "source_sha256_matches": False,
            "asset_paths": asset_paths,
        }
    try:
        ensure_disk_capacity(pdf_path, 0, safety_bytes=int(config.get("min_free_disk_bytes") or 0))
    except InsufficientDiskSpaceError as exc:
        return {
            "passed": False,
            "error": "insufficient_disk_space",
            "compile_error": str(exc),
            "tex_path": tex_path,
            "pdf_path": pdf_path,
            "model": model,
            "source_sha256_matches": source_matches,
            "project": project,
            "asset_paths": asset_paths,
            "disk": exc.to_dict(),
        }
    ok, error = compile_tex_to_pdf(
        tex_path,
        pdf_path,
        out_dir,
        compiler=config.get("tex_compiler"),
        engine=str(config.get("tex_engine") or "tectonic"),
        timeout_s=float(config.get("tex_timeout_s") or 120.0),
    )
    return {
        "passed": ok,
        "error": "" if ok else "tex_compile_failed",
        "compile_error": error,
        "tex_path": tex_path,
        "pdf_path": pdf_path,
        "model": model,
        "source_sha256_matches": source_matches,
        "project": project,
        "asset_paths": asset_paths,
    }
