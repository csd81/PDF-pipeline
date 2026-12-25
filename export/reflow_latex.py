"""Two-column reflow layout engine and LaTeX generation for target PDF builds."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from core.furniture import is_page_furniture
from core.geometry import boxes_overlap, parse_bbox
from core.layout_render import (
    crop_vector_pdf, equation_needs_vector_fallback, fit_font_size,
    font_for_measure, is_math_text, layout_preamble, measure_text_height,
    pdf_text_lines_with_text, pdf_vector_rules, rules_in_bbox, textblock,
)
from core.schema import is_visual_kind, kind_group, table_rows
from core.tex_utils import LATEX_POSTAMBLE, is_equation_line, render_text_with_math
from core.execution import run_bounded
from core.text_utils import coverage_key, safe_filename_stem, token_overlap_ratio

class LayoutOverflowError(RuntimeError):
    """Raised when flowed text cannot fit in available column intervals."""

    def __init__(self, page: int, item_ids: list[str]) -> None:
        self.page = page
        self.item_ids = item_ids
        super().__init__(f"layout_flow_overflow page {page}: {', '.join(item_ids)}")


def _safe_comment(value: Any) -> str:
    return safe_filename_stem(value, fallback="")


def _render_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    spec = "l" * ncols
    body = []
    for row in rows:
        cells = [render_text_with_math(c) for c in row] + [""] * (ncols - len(row))
        body.append(" & ".join(cells) + r" \\")
    return "\\begin{tabular}{" + spec + "}\n" + "\n".join(body) + "\n\\end{tabular}\n"


def _target_figure_blocks(obj: dict[str, Any], figure: dict[str, Any], asset_path: str,
                          x0: float, y0: float, box_w: float, box_h: float,
                          font: Any) -> list[str]:
    label_texts = [
        str(label.get("target_text") or "").strip()
        for label in figure.get("labels", []) if isinstance(label, dict)
    ]
    label_texts = [text for text in label_texts if text]
    # Figure-object text is usually a vision description/alt text; the actual
    # figure asset is rendered, so only explicit translated labels are overlaid.
    extra = label_texts
    if not extra:
        return [textblock(
            x0, y0, box_w, box_h,
            f"\\includegraphics[width=\\linewidth,height={box_h:.2f}bp,keepaspectratio]{{{asset_path}}}",
        )]
    text_h = max(8.0, min(box_h * 0.4, box_h - 4.0))
    image_h = max(1.0, box_h - text_h - 1.0)
    blocks = [textblock(
        x0, y0, box_w, image_h,
        f"\\includegraphics[width=\\linewidth,height={image_h:.2f}bp,keepaspectratio]{{{asset_path}}}",
    )]
    combined = "\n".join(extra)
    font_size = fit_font_size(combined, box_w, text_h, font)
    blocks.append(textblock(
        x0, y0 + image_h + 1.0, box_w, text_h,
        render_text_with_math(combined),
        font_size=font_size,
    ))
    return blocks


_CAPTION_START_RE = re.compile(r"^\s*fig(?:ure)?\.?\s*([0-9]+|S)\b\.?\s*([A-Za-zÀ-ÿ])", re.IGNORECASE)
_CAPTION_TEXT_RE = re.compile(r"^\s*fig(?:ure)?\.?\s*([0-9]+|S)\b", re.IGNORECASE)


def _caption_groups(source_pdf: Path, page_number: int) -> dict[str, list[list[float]]]:
    groups: dict[str, list[list[float]]] = {}
    try:
        lines = pdf_text_lines_with_text(source_pdf, page_number)
    except Exception:  # noqa: BLE001
        return groups
    def is_caption_start(text: str) -> str | None:
        match = _CAPTION_START_RE.match(text)
        if not match:
            return None
        after = match.group(2)
        if after.islower():
            return None
        num = match.group(1).upper()
        return "5" if num == "S" else num
    for index, (box, text) in enumerate(lines):
        number = is_caption_start(text)
        if number is None:
            continue
        col_x0, col_x1 = box[0], box[2]
        col_lines = sorted(
            [
                (b, t) for b, t in lines
                if b[1] > box[1] + 0.5
                and min(col_x1, b[2]) - max(col_x0, b[0]) >= 0.4 * max(1.0, min(col_x1 - col_x0, b[2] - b[0]))
            ],
            key=lambda item: item[0][1],
        )
        group = [box]
        last_top = box[1]
        pitch: float | None = None
        for b, t in col_lines:
            if is_caption_start(t) is not None:
                break
            delta = b[1] - last_top
            if delta <= 0.5:
                continue
            if pitch is None:
                pitch = delta
            if delta > pitch * 1.55 + 0.5:
                break
            group.append(b)
            last_top = b[1]
        bbox = [
            min(b[0] for b in group), min(b[1] for b in group),
            max(b[2] for b in group), max(b[3] for b in group),
        ]
        groups.setdefault(number, []).append(bbox)
    return groups


def _overlap_tokens(a: Any, b: Any) -> float:
    return token_overlap_ratio(a, b, min_length=3)


def _figure_number(obj: dict[str, Any]) -> str | None:
    for key in ("text", "target_text"):
        text = str(obj.get(key) or "")
        match = re.search(r"^\s*(?:fig(?:ure)?\.?\s*([0-9]+)|([0-9]+)\.\s*ábra)", text, re.IGNORECASE)
        if match:
            return match.group(1) or match.group(2)
    return None


def _boxes_overlap(a: list[float], b: list[float], margin: float = 8.0) -> bool:
    return boxes_overlap(a, b, margin=margin)


def _subtract_intervals(
    intervals: list[tuple[float, float]], blocked: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    result = list(intervals)
    for b0, b1 in blocked:
        next_result: list[tuple[float, float]] = []
        for s, e in result:
            if b1 <= s or b0 >= e:
                next_result.append((s, e))
                continue
            if b0 > s:
                next_result.append((s, b0))
            if b1 < e:
                next_result.append((b1, e))
        result = next_result
    return [(s, e) for s, e in result if e - s > 4.0]


def _fits_column_width(text: str, width: float, size: float, font: Any) -> bool:
    """Return False if any unbreakable prose word exceeds the available column width."""
    if font is None:
        return True
    effective_width = max(4.0, width * 0.92)
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    for paragraph in re.split(r"\n\s*\n", raw):
        if not paragraph.strip():
            continue
        for line in paragraph.split("\n"):
            if is_equation_line(line):
                continue
            for word in line.split():
                if font.text_length(word, fontsize=size) > effective_width + 1e-6:
                    return False
    return True


def _flow_column_items(items: list[dict[str, Any]], intervals: list[tuple[float, float]],
                       x0: float, width: float, font: Any, base_size: float) -> list[tuple[dict[str, Any], float, float, float]] | None:
    if not items:
        return []
    placements: list[tuple[dict[str, Any], float, float, float]] = []
    interval_index = 0
    cursor = intervals[0][0] if intervals else 0.0
    for item in items:
        kind = str(item.get("kind") or "").casefold()
        scale = 1.45 if kind == "title" else (1.25 if kind_group(kind) == "heading" else (0.9 if kind_group(kind) == "note" else 1.0))
        size = max(1.5, round(base_size * scale, 2))
        target_text = str(item.get("target_text") or "")
        if not _fits_column_width(target_text, width, size, font):
            return None
        height = _estimate_flow_height(target_text, width, size, font) + 2.0
        placed = False
        while interval_index < len(intervals):
            start, end = intervals[interval_index]
            if cursor < start:
                cursor = start
            if cursor + height <= end + 0.5:
                placements.append((item, cursor, height, size))
                cursor += height
                placed = True
                break
            interval_index += 1
            if interval_index < len(intervals):
                cursor = intervals[interval_index][0]
        if not placed:
            return None
    return placements


def _estimate_flow_height(text: str, width: float, size: float, font: Any) -> float:
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p for p in re.split(r"\n\s*\n", raw) if p.strip()]
    total = 0.0
    for paragraph in paragraphs:
        normal: list[str] = []
        for line in paragraph.split("\n"):
            if is_equation_line(line):
                if normal:
                    total += measure_text_height(" ".join(normal), width, font, size)
                    normal = []
                total += size * 2.7
            else:
                normal.append(line.strip())
        if normal:
            total += measure_text_height(" ".join(normal), width, font, size)
        total += size * 0.35
    return max(size * 1.3, total)


def _caption_texts_by_number(
    source_pdf: Path | None, pno: int, caption_groups: dict[str, list[list[float]]],
) -> dict[str, str]:
    caption_texts: dict[str, str] = {}
    if source_pdf and source_pdf.is_file() and caption_groups:
        lines = pdf_text_lines_with_text(source_pdf, pno)
        for number, boxes in caption_groups.items():
            parts = [
                text for box, text in lines
                if any(box[1] >= b[1] - 1 and box[3] <= b[3] + 1 and _boxes_overlap(box, b, 2.0) for b in boxes)
            ]
            caption_texts[number] = " ".join(parts)
    return caption_texts


def _match_figure_caption_box(
    obj: dict[str, Any], num: str | None, width: float, height: float,
    caption_groups: dict[str, list[list[float]]],
) -> list[float] | None:
    if num and num in caption_groups:
        ref_x = float(obj.get("bbox", [0, 0, 0, 0])[0])
        return min(caption_groups[num], key=lambda b: abs((b[0] + b[2]) / 2 - ref_x))
    if caption_groups:
        fb = obj.get("bbox") or [0, 0, width, height]
        below = [
            b for boxes in caption_groups.values() for b in boxes
            if b[1] >= fb[1] and b[0] < fb[2] and b[2] > fb[0]
        ]
        if below:
            return min(below, key=lambda b: b[1] - fb[1])
    return None


def _collect_image_caption_anchors(
    objects: list[dict[str, Any]], page: dict[str, Any], width: float, height: float,
    caption_groups: dict[str, list[list[float]]], caption_texts: dict[str, str],
) -> tuple[list[dict[str, Any]], set[int]]:
    anchors: list[dict[str, Any]] = []
    caption_objects: set[int] = set()
    for oi, obj in enumerate(objects):
        if is_page_furniture(obj, page):
            continue
        figure = obj.get("figure") if isinstance(obj.get("figure"), dict) else {}
        asset_path = str(figure.get("asset_path") or "")
        kind = str(obj.get("kind") or "").casefold()
        if asset_path and kind_group(kind) == "figure":
            num = _figure_number(obj)
            box = _match_figure_caption_box(obj, num, width, height, caption_groups)
            img_box = (
                figure.get("bbox")
                if isinstance(figure.get("bbox"), list) and len(figure.get("bbox")) == 4
                else obj.get("bbox")
            )
            try:
                ib = [float(v) for v in img_box]
            except (TypeError, ValueError):
                ib = [36.0, 36.0, width - 36.0, height - 36.0]
            anchors.append({"kind": "image", "bbox": ib, "asset_path": asset_path,
                            "owner_ids": [str(obj.get("id"))]})
            fig_text = str(obj.get("text") or "")
            if box is not None and fig_text and (
                _overlap_tokens(fig_text, caption_texts.get(num or "", "")) >= 0.6
                or (num and num in caption_groups)
            ):
                anchors.append({
                    "kind": "caption", "bbox": box, "number": num,
                    "parts": [str(obj.get("target_text") or "").strip()],
                    "owner": oi, "owner_ids": [str(obj.get("id"))],
                })
            continue
        if not str(obj.get("target_text") or "").strip():
            continue
        bbox = parse_bbox(obj.get("bbox"))
        if not (bbox and caption_texts):
            continue
        matched_num = next(
            (
                num for num, ct in caption_texts.items()
                for b in caption_groups.get(num, [])
                if _boxes_overlap(bbox, b, 10.0) and _overlap_tokens(obj.get("text") or "", ct) >= 0.6
            ),
            None,
        )
        if matched_num:
            caption_objects.add(oi)
            existing = next(
                (a for a in anchors if a.get("kind") == "caption" and a.get("number") == matched_num),
                None,
            )
            if existing is not None:
                existing["parts"].append(str(obj.get("target_text") or "").strip())
                existing.setdefault("owner_ids", []).append(str(obj.get("id")))
            else:
                anchors.append({
                    "kind": "caption", "bbox": caption_groups[matched_num][0], "number": matched_num,
                    "parts": [str(obj.get("target_text") or "").strip()],
                    "owner": oi, "owner_ids": [str(obj.get("id"))],
                })
    return anchors, caption_objects


def _collect_equation_and_standalone_captions(
    objects: list[dict[str, Any]], page: dict[str, Any],
    fixed_anchors: list[dict[str, Any]], caption_objects: set[int],
) -> None:
    for oi, obj in enumerate(objects):
        if oi in caption_objects or is_page_furniture(obj, page):
            continue
        kind = str(obj.get("kind") or "").casefold()
        src = str(obj.get("text") or "")
        tgt = str(obj.get("target_text") or "").strip()
        bbox = obj.get("bbox")
        if tgt and (kind_group(kind) == "equation" or is_math_text(src)) and isinstance(bbox, list) and len(bbox) == 4:
            fixed_anchors.append({
                "kind": "equation", "bbox": [float(v) for v in bbox], "parts": [tgt],
                "owner": oi, "object": obj, "owner_ids": [str(obj.get("id"))],
            })
            caption_objects.add(oi)
    for oi, obj in enumerate(objects):
        if oi in caption_objects or is_page_furniture(obj, page):
            continue
        if any(a.get("kind") == "caption" and a.get("owner") == oi for a in fixed_anchors):
            continue
        figure = obj.get("figure") if isinstance(obj.get("figure"), dict) else {}
        if figure.get("asset_path"):
            continue
        kind = str(obj.get("kind") or "").casefold()
        bbox = obj.get("bbox")
        if kind_group(kind) == "caption" and str(obj.get("target_text") or "").strip() and isinstance(bbox, list) and len(bbox) == 4:
            fixed_anchors.append({
                "kind": "caption", "bbox": [float(v) for v in bbox],
                "parts": [str(obj.get("target_text") or "").strip()],
                "owner": oi, "owner_ids": [str(obj.get("id"))],
            })
            caption_objects.add(oi)


def _is_full_width_box(box: list[float], page_width: float) -> bool:
    return page_width > 0 and (float(box[2]) - float(box[0])) >= page_width * 0.62


def _page_has_two_columns(objects: list[dict[str, Any]], page: dict[str, Any], width: float) -> bool:
    narrow_boxes = [
        parse_bbox(o.get("bbox"))
        for o in objects
        if not is_page_furniture(o, page) and _object_has_content(o)
    ]
    narrow = [
        b for b in narrow_boxes
        if b is not None and not _is_full_width_box(b, width)
    ]
    return (
        any((b[0] + b[2]) / 2.0 < width * 0.5 for b in narrow)
        and any((b[0] + b[2]) / 2.0 >= width * 0.5 for b in narrow)
    )


def _collect_spanning_blocks(
    objects: list[dict[str, Any]], page: dict[str, Any], width: float,
    fixed_anchors: list[dict[str, Any]], caption_objects: set[int],
) -> None:
    """Keep full-width titles/abstracts/banners out of narrow two-column tracks."""
    if not _page_has_two_columns(objects, page, width):
        return
    for oi, obj in enumerate(objects):
        if oi in caption_objects or is_page_furniture(obj, page):
            continue
        figure = obj.get("figure") if isinstance(obj.get("figure"), dict) else {}
        if figure.get("asset_path"):
            continue
        tgt = str(obj.get("target_text") or "").strip()
        if not tgt:
            continue
        box = parse_bbox(obj.get("bbox"))
        if box is None or not _is_full_width_box(box, width):
            continue
        fixed_anchors.append({
            "kind": "spanning", "bbox": box, "parts": [tgt],
            "owner": oi, "object": obj, "owner_ids": [str(obj.get("id"))],
        })
        caption_objects.add(oi)


def _collect_fixed_anchors(
    objects: list[dict[str, Any]], page: dict[str, Any], width: float, height: float,
    caption_groups: dict[str, list[list[float]]], caption_texts: dict[str, str],
) -> tuple[list[dict[str, Any]], set[int]]:
    fixed_anchors, caption_objects = _collect_image_caption_anchors(
        objects, page, width, height, caption_groups, caption_texts,
    )
    _collect_equation_and_standalone_captions(objects, page, fixed_anchors, caption_objects)
    _collect_spanning_blocks(objects, page, width, fixed_anchors, caption_objects)
    return fixed_anchors, caption_objects


def _object_has_content(obj: dict[str, Any]) -> bool:
    return bool(str(obj.get("target_text") or "").strip()) or bool(
        isinstance(obj.get("figure"), dict) and obj["figure"].get("asset_path")
    )


def _compute_column_intervals(
    objects: list[dict[str, Any]], page: dict[str, Any], width: float, height: float,
    fixed_anchors: list[dict[str, Any]],
) -> tuple[dict[int, tuple[float, float]], dict[int, list[tuple[float, float]]], Any]:
    valid_boxes = [
        o for o in objects
        if isinstance(o.get("bbox"), list) and len(o["bbox"]) == 4
        and not is_page_furniture(o, page) and _object_has_content(o)
    ]
    has_two_columns = _page_has_two_columns(objects, page, width)
    column_boxes = [
        o for o in valid_boxes
        if not has_two_columns or not _is_full_width_box([float(v) for v in o["bbox"]], width)
    ]

    def col_index(obj: dict[str, Any]) -> int:
        bbox = obj.get("bbox")
        if not has_two_columns or not (isinstance(bbox, list) and len(bbox) == 4):
            return 0
        return 0 if (float(bbox[0]) + float(bbox[2])) / 2 < width * 0.5 else 1

    col_bounds: dict[int, tuple[float, float]] = {}
    for cidx in ({0, 1} if has_two_columns else {0}):
        boxes = [
            [float(v) for v in o["bbox"]]
            for o in column_boxes
            if col_index(o) == cidx
            and (not has_two_columns or not _is_full_width_box([float(v) for v in o["bbox"]], width))
        ]
        boxes.extend(
            anchor["bbox"]
            for anchor in fixed_anchors
            if col_index({"bbox": anchor["bbox"]}) == cidx
            and (not has_two_columns or not _is_full_width_box(anchor["bbox"], width))
        )
        if boxes:
            col_bounds[cidx] = (min(b[0] for b in boxes), max(b[2] for b in boxes))
    if not col_bounds:
        col_bounds[0] = (12.0, width - 12.0)
    if len(col_bounds) == 1:
        bbox_candidates = [
            float(o["bbox"][0]) for o in objects
            if isinstance(o.get("bbox"), list) and len(o["bbox"]) == 4
        ] + [float(col_bounds[0][0])]
        margin = min(36.0, max(0.0, min(bbox_candidates)))
        col_bounds[0] = (margin, max(margin + 10.0, width - margin))

    top_boxes = column_boxes if has_two_columns and column_boxes else valid_boxes
    top = min(float(o["bbox"][1]) for o in top_boxes) if top_boxes else 24.0
    bottom = height - 14.0
    intervals_by_col: dict[int, list[tuple[float, float]]] = {}
    for cidx, (cx0, cx1) in col_bounds.items():
        blocked = [
            (anchor["bbox"][1] - 3.0, anchor["bbox"][3] + 3.0)
            for anchor in fixed_anchors
            if min(cx1, anchor["bbox"][2]) - max(cx0, anchor["bbox"][0])
            > max(2.0, 0.1 * min(cx1 - cx0, anchor["bbox"][2] - anchor["bbox"][0]))
        ]
        intervals_by_col[cidx] = _subtract_intervals([(top, bottom)], blocked)
    return col_bounds, intervals_by_col, col_index


def _flow_placements(
    objects: list[dict[str, Any]], page: dict[str, Any], width: float, height: float,
    fixed_anchors: list[dict[str, Any]], caption_objects: set[int], measure_font: Any,
) -> tuple[dict[int, tuple[float, float]], list[tuple[int, dict[str, Any], float, float, float]], list[str]]:
    flow_items = [
        obj for oi, obj in enumerate(objects)
        if oi not in caption_objects
        and not is_page_furniture(obj, page)
        and not (isinstance(obj.get("figure"), dict) and obj["figure"].get("asset_path"))
        and str(obj.get("target_text") or "").strip()
        and not is_visual_kind(obj.get("kind"))
    ]
    col_bounds, intervals_by_col, col_index = _compute_column_intervals(
        objects, page, width, height, fixed_anchors,
    )
    placements: list[tuple[int, dict[str, Any], float, float, float]] = []
    overflow_ids: list[str] = []
    for cidx, (cx0, cx1) in col_bounds.items():
        col_width = max(10.0, cx1 - cx0)
        items = [o for o in flow_items if col_index(o) == cidx]
        intervals = intervals_by_col.get(cidx, [])
        chosen = None
        if items and intervals:
            sizes = [round(1.5 + 0.25 * step, 2) for step in range(33)]  # 1.5..9.5 ascending
            lo, hi = 0, len(sizes) - 1
            best_positions = None
            best_size = sizes[0]
            while lo <= hi:
                mid = (lo + hi) // 2
                size = sizes[mid]
                positions = _flow_column_items(items, intervals, cx0, col_width, measure_font, size)
                if positions is not None:
                    best_positions = positions
                    best_size = size
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best_positions is not None:
                chosen = best_positions
                size = best_size
        if chosen:
            placements.extend((cidx, item, y, h, size) for item, y, h, size in chosen)
        elif items:
            overflow_ids.extend(str(item.get("id") or "<unknown>") for item in items)
    return col_bounds, placements, overflow_ids


def _render_fixed_anchor(
    anchor: dict[str, Any], *, pno: int, source_pdf: Path | None,
    out_dir: Path | None, vector_asset_paths: list[tuple[str, Path]] | None,
    measure_font: Any, entries: list[str],
) -> None:
    ab = [float(v) for v in anchor["bbox"]]
    ax0, ay0, ax1, ay1 = ab
    box_w, box_h = max(1.0, ax1 - ax0), max(1.0, ay1 - ay0)
    for oid in anchor.get("owner_ids", []):
        entries.append(f"% OBJ {_safe_comment(oid)}")
    if anchor["kind"] == "image":
        entries.append(textblock(
            ax0, ay0, box_w, box_h,
            f"\\includegraphics[width=\\linewidth,height={box_h:.2f}bp,keepaspectratio]{{{anchor['asset_path']}}}",
        ))
        return
    caption_text = "\n".join(part for part in anchor.get("parts", []) if part)
    if not caption_text.strip():
        return
    if anchor["kind"] == "spanning":
        sp_obj = anchor.get("object") if isinstance(anchor.get("object"), dict) else {}
        sp_kind = str(sp_obj.get("kind") or "").casefold()
        target_rows = table_rows(sp_obj, "target_table") if kind_group(sp_kind) == "table" else []
        font_names = " ".join(str(v) for v in (sp_obj.get("font_names") or [])).casefold()
        bold = any(token in font_names for token in ("bold", "black", "heavy")) or sp_kind == "title"
        italic = any(token in font_names for token in ("italic", "oblique"))
        size = fit_font_size(caption_text, box_w, box_h, measure_font, min_size=1.0)
        rendered = (
            _render_table(target_rows)
            if target_rows
            else render_text_with_math(caption_text, inline_equations=False)
        )
        entries.append(textblock(
            ax0, ay0, box_w, box_h, rendered, font_size=size, bold=bold, italic=italic,
        ))
        return
    is_equation = anchor["kind"] == "equation"
    if is_equation and source_pdf and source_pdf.is_file() and out_dir is not None:
        eq_obj = anchor.get("object") if isinstance(anchor.get("object"), dict) else {}
        src_text = str(eq_obj.get("text") or "")
        if coverage_key(src_text) == coverage_key(caption_text):
            rules = pdf_vector_rules(source_pdf, pno)
            if equation_needs_vector_fallback(src_text, vector_rules=rules_in_bbox(rules, ab)):
                safe_id = _safe_comment(eq_obj.get("id") or f"eq_{anchor.get('owner', 0)}")
                asset = out_dir / "assets" / f"{safe_id}_vector.pdf"
                asset.parent.mkdir(parents=True, exist_ok=True)
                if crop_vector_pdf(source_pdf, pno, ab, asset):
                    if vector_asset_paths is not None:
                        vector_asset_paths.append((f"vector_{safe_id}", asset))
                    eq_obj["vector_asset"] = f"assets/{asset.name}"
                    entries.append(textblock(
                        ax0, ay0, box_w, box_h,
                        f"\\includegraphics[width=\\linewidth,height={box_h:.2f}bp,keepaspectratio]{{assets/{asset.name}}}",
                    ))
                    return
    size = fit_font_size(
        caption_text, box_w, box_h, measure_font, min_size=1.0,
        width_scale=0.72 if (is_equation or is_math_text(caption_text)) else 1.0,
    )
    rendered = render_text_with_math(caption_text, inline_equations=True)
    entries.append(textblock(
        ax0, ay0, box_w, box_h, rendered, font_size=size,
        align="center" if is_equation else "left",
    ))


def _layout_reflow_entries(page: dict[str, Any], source_pdf: Path | None,
                           measure_font: Any, *, out_dir: Path | None = None,
                           vector_asset_paths: list[tuple[str, Path]] | None = None) -> list[str]:
    pno = int(page.get("page") or 0)
    width = float(page.get("width") or 595.0)
    height = float(page.get("height") or 842.0)
    objects = [o for o in page.get("objects", []) if isinstance(o, dict)]
    caption_groups = _caption_groups(source_pdf, pno) if source_pdf and source_pdf.is_file() else {}
    caption_texts = _caption_texts_by_number(source_pdf, pno, caption_groups)
    fixed_anchors, caption_objects = _collect_fixed_anchors(
        objects, page, width, height, caption_groups, caption_texts,
    )
    col_bounds, placements, overflow_ids = _flow_placements(
        objects, page, width, height, fixed_anchors, caption_objects, measure_font,
    )
    if overflow_ids:
        raise LayoutOverflowError(pno, overflow_ids)
    entries: list[str] = [f"% PAGE {pno}"]
    for anchor in fixed_anchors:
        _render_fixed_anchor(
            anchor, pno=pno, source_pdf=source_pdf, out_dir=out_dir,
            vector_asset_paths=vector_asset_paths, measure_font=measure_font, entries=entries,
        )
    for _cidx, item, y, h, size in sorted(placements, key=lambda p: (p[0], p[2])):
        cx0, cx1 = col_bounds[_cidx]
        col_width = max(10.0, cx1 - cx0)
        entries.append(f"% OBJ {_safe_comment(item.get('id'))}")
        kind = str(item.get("kind") or "").casefold()
        text = str(item.get("target_text") or "")
        target_rows = table_rows(item, "target_table") if kind_group(kind) == "table" else []
        rendered = _render_table(target_rows) if target_rows else render_text_with_math(text, inline_equations=False)
        font_names = " ".join(str(v) for v in (item.get("font_names") or [])).casefold()
        bold = any(token in font_names for token in ("bold", "black", "heavy"))
        italic = any(token in font_names for token in ("italic", "oblique"))
        entries.append(textblock(
            cx0, y, col_width, h, rendered, font_size=size, bold=bold, italic=italic,
        ))
    if len(entries) == 1:
        entries.append("\\mbox{}")
    entries.append("\\null")
    return entries


def render_target_latex(doc: dict[str, Any], *, source_pdf: Path | None = None,
                        out_dir: Path | None = None,
                        vector_asset_paths: list[tuple[str, Path]] | None = None,
                        cpu_workers: int = 1) -> str:
    pages = doc.get("pages", [])
    first_page = pages[0] if pages else {}
    page_width = float(first_page.get("width") or 595.0)
    page_height = float(first_page.get("height") or 842.0)
    workers = max(1, int(cpu_workers or 1))

    def _reflow_page(page: dict[str, Any]) -> tuple[list[str], list[tuple[str, Path]], float, float]:
        w = round(float(page.get("width") or page_width), 2)
        h = round(float(page.get("height") or page_height), 2)
        local_font = font_for_measure()
        local_vectors: list[tuple[str, Path]] = []
        entries = _layout_reflow_entries(
            page, source_pdf, local_font, out_dir=out_dir,
            vector_asset_paths=local_vectors,
        )
        return entries, local_vectors, w, h

    rendered_pages = run_bounded(_reflow_page, list(pages), workers)
    body: list[str] = []
    prev_size = (round(page_width, 2), round(page_height, 2))
    for entries, local_vectors, w, h in rendered_pages:
        if vector_asset_paths is not None and local_vectors:
            vector_asset_paths.extend(local_vectors)
        if (w, h) != prev_size:
            entries = list(entries)
            entries.insert(1, f"\\pdfpagewidth={w:.2f}bp\\pdfpageheight={h:.2f}bp")
            prev_size = (w, h)
        body.append("\n\n".join(entries))
    return layout_preamble(page_width, page_height) + "\n\\clearpage\n".join(body) + LATEX_POSTAMBLE


