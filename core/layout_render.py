"""Absolute-position layout helpers shared by reconstruction and target builds."""
from __future__ import annotations
import re
import threading
from pathlib import Path
from typing import Any

from core.geometry import page_origin_offset
from core.schema import VISUAL_KINDS
from core.tex_utils import TEX_UNICODE_FALLBACK_PREAMBLE
_MATH_HINT_RE = re.compile(r"[∂ΔΣ∑∏∫√∞≈≠≤≥±∓×÷·½¼¾⅓⅔αβγδεζηθικλμνξπρστυφχψωΓΘΛΞΠΦΨΩ]")


def is_math_text(text: Any) -> bool:
    """Short formula-like objects need extra conservative width fitting."""
    plain = " ".join(str(text or "").split())
    return len(plain) <= 160 and bool(_MATH_HINT_RE.search(plain))


def layout_preamble(width: float, height: float) -> str:
    """LaTeX preamble for exact page size and bbox-placed overlay blocks."""
    return (
        "\\documentclass{article}\n"
        f"\\usepackage[paperwidth={width:.2f}bp,paperheight={height:.2f}bp,margin=0pt]{{geometry}}\n"
        "\\usepackage{fontspec}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{amsmath,amssymb}\n"
        + TEX_UNICODE_FALLBACK_PREAMBLE +
        "\\IfFontExistsTF{Liberation Serif}{\\setmainfont{Liberation Serif}}{"
        "\\IfFontExistsTF{DejaVu Serif}{\\setmainfont{DejaVu Serif}}{}}\n"
        "\\IfFontExistsTF{Liberation Sans}{\\newfontfamily\\sourcesans{Liberation Sans}}{}\n"
        "\\IfFontExistsTF{Liberation Sans Narrow}{\\newfontfamily\\sourcenarrow{Liberation Sans Narrow}}{}\n"
        "\\IfFontExistsTF{Liberation Mono}{\\newfontfamily\\sourcemono{Liberation Mono}}{}\n"
        "\\usepackage[absolute,overlay]{textpos}\n"
        "\\setlength{\\TPHorizModule}{1bp}\n"
        "\\setlength{\\TPVertModule}{1bp}\n"
        "\\setlength{\\parindent}{0pt}\n"
        "\\setlength{\\parskip}{0pt}\n"
        "\\pagestyle{empty}\n"
        "\\begin{document}\n"
    )


def source_font_family(font_name: Any) -> str:
    """Map a source font name to the closest LaTeX font family."""
    norm = str(font_name or "").casefold()
    if any(token in norm for token in ("courier", "mono", "consolas", "fixed")):
        return "mono"
    if "narrow" in norm or "condensed" in norm:
        return "narrow"
    if any(token in norm for token in ("arial", "helvetica", "calibri", "verdana", "sans", "tahoma", "segoe")):
        return "sans"
    return "serif"


def _font_candidates(family: str, bold: bool, italic: bool) -> list[str]:
    style = ("BoldItalic" if bold and italic else "Bold" if bold else "Italic" if italic else "Regular")
    regular = "Regular"
    mapping = {
        "serif": ("LiberationSerif", "DejaVuSerif"),
        "sans": ("LiberationSans", "DejaVuSans"),
        "narrow": ("LiberationSansNarrow", "DejaVuSansCondensed"),
        "mono": ("LiberationMono", "DejaVuSansMono"),
    }
    bases = mapping.get(family, mapping["serif"])
    paths: list[str] = []
    for base in bases:
        for folder in ("liberation", "liberation2"):
            paths.append(f"/usr/share/fonts/truetype/{folder}/{base}-{style}.ttf")
            if style != regular:
                paths.append(f"/usr/share/fonts/truetype/{folder}/{base}-{regular}.ttf")
        paths.append(f"/usr/share/fonts/truetype/dejavu/{base}.ttf")
        paths.append(f"/usr/share/fonts/dejavu/{base}.ttf")
    return paths


_FONT_LOCAL = threading.local()


def font_for_measure(family: str = "serif", *, bold: bool = False, italic: bool = False) -> Any:
    cache = getattr(_FONT_LOCAL, "fonts", None)
    if cache is None:
        cache = {}
        _FONT_LOCAL.fonts = cache
    key = (family, bool(bold), bool(italic))
    if key in cache:
        return cache[key]
    font: Any = None
    try:
        import pymupdf
        for candidate in _font_candidates(family, bold, italic):
            if Path(candidate).is_file():
                font = pymupdf.Font(fontfile=candidate)
                break
    except (ImportError, OSError, RuntimeError, ValueError, TypeError):
        font = None
    if font is None:
        try:
            import pymupdf
            font = pymupdf.Font("helv")
        except Exception:  # noqa: BLE001 - renderer unavailable
            font = None
    cache[key] = font
    return font


def _wrap_count(text: str, font: Any, size: float, width: float) -> int | None:
    lines = 0
    current = ""
    for word in text.split():
        if font is not None and font.text_length(word, fontsize=size) > width + 1e-6:
            return None
        candidate = f"{current} {word}".strip()
        if font is not None and current and font.text_length(candidate, fontsize=size) > width + 1e-6:
            lines += 1
            current = word
        else:
            current = candidate
    if current or not text.strip():
        lines += 1
    return max(1, lines)


def measure_text_height(text: str, width: float, font: Any, size: float,
                        line_factor: float = 1.30) -> float:
    """Estimated rendered height of wrapped text at a given font size."""
    plain = " ".join(str(text or "").split())
    if not plain:
        return 0.0
    effective_width = max(4.0, width * 0.92)
    if font is None:
        chars_per_line = max(1.0, effective_width / max(size * 0.55, 0.1))
        lines = max(1, int(len(plain) / chars_per_line) + 1)
    else:
        lines = _wrap_count(plain, font, size, effective_width)
        if lines is None:
            lines = max(1, int(len(plain) / max(1.0, effective_width / max(size * 0.55, 0.1))) + 1)
    return lines * size * line_factor


def text_fits_box(text: str, width: float, height: float, font: Any, size: float,
                  *, width_scale: float = 1.025, line_factor: float = 1.22) -> bool:
    """True when text at a fixed size stays inside the box (single lines ignore glyph-box height)."""
    plain = " ".join(str(text or "").split())
    if not plain:
        return True
    if font is None:
        return False
    lines = _wrap_count(plain, font, size, max(4.0, width * width_scale) + 0.5)
    if lines is None:
        return False
    if lines <= 1:
        return True
    return lines * size * line_factor <= height + 0.5


def fit_font_size(text: str, width: float, height: float, font: Any,
                  *, min_size: float = 1.0, max_size: float = 11.0,
                  width_scale: float = 1.0, line_factor: float = 1.30,
                  height_scale: float = 0.96) -> float:
    """Choose a conservative font size so LaTeX text stays inside the box."""
    plain = " ".join(str(text or "").split())
    if not plain:
        return 8.0
    effective_width = max(4.0, width * 0.92 * width_scale)
    effective_height = max(1.0, height * height_scale)
    if font is None:
        est = (effective_width * max(effective_height, 8.0) * 1.35 / max(len(plain), 1)) ** 0.5
        return round(max(min_size, min(max_size, est)), 2)
    size = max_size
    while size >= min_size - 1e-6:
        lines = _wrap_count(plain, font, size, effective_width)
        if lines is not None and lines * size * line_factor <= effective_height + 0.5:
            return round(size, 2)
        size -= 0.25
    return round(min_size, 2)


def expand_box(box: list[float], other_boxes: list[list[float]],
               page_width: float, page_height: float, margin: float = 12.0,
               gap: float = 20.0) -> list[float]:
    """Expand a box into the maximal free rectangle around it on the page."""
    x0, y0, x1, y1 = [float(v) for v in box]
    left, right = margin, max(margin + 1.0, page_width - margin)
    for bx0, by0, bx1, by1 in other_boxes:
        if by1 <= y0 + 0.5 or by0 >= y1 - 0.5:
            continue
        if bx1 <= x0 + 0.5:
            left = max(left, bx1 + gap)
        elif bx0 >= x1 - 0.5:
            right = min(right, bx0 - gap)
    nx0, nx1 = min(x0, left), max(x1, right)
    if nx1 - nx0 <= x1 - x0 + 1e-6:
        nx0, nx1 = x0, x1
    top, bottom = margin, max(margin + 1.0, page_height - margin)
    for bx0, by0, bx1, by1 in other_boxes:
        if bx1 <= nx0 + 0.5 or bx0 >= nx1 - 0.5:
            continue
        if by1 <= y0 + 0.5:
            top = max(top, by1 + gap)
        elif by0 >= y1 - 0.5:
            bottom = min(bottom, by0 - gap)
    ny0, ny1 = min(y0, top), max(y1, bottom)
    if ny1 - ny0 <= y1 - y0 + 1e-6:
        ny0, ny1 = y0, y1
    return [nx0, ny0, nx1, ny1]


def fit_box_for_text(box: list[float], text: str, other_boxes: list[list[float]],
                     page_width: float, page_height: float, font: Any,
                     *, min_readable: float = 4.0, expand: bool = True,
                     width_scale: float = 1.0, max_size: float = 11.0,
                     line_factor: float = 1.30, height_scale: float = 0.96) -> tuple[list[float], float]:
    """Fit text in a box; expand into free page space if the box is too small."""
    x0, y0, x1, y1 = box
    size = fit_font_size(
        text, max(1.0, x1 - x0), max(1.0, y1 - y0), font,
        max_size=max_size, width_scale=width_scale,
        line_factor=line_factor, height_scale=height_scale,
    )
    if expand and text.strip() and size < min_readable:
        candidate = expand_box(box, other_boxes, page_width, page_height)
        cand_w, cand_h = max(1.0, candidate[2] - candidate[0]), max(1.0, candidate[3] - candidate[1])
        cand_size = fit_font_size(
            text, cand_w, cand_h, font, max_size=max_size, width_scale=width_scale,
            line_factor=line_factor, height_scale=height_scale,
        )
        if cand_size > size:
            return candidate, cand_size
    return box, size


def resolve_overlaps(objects: list[dict[str, Any]], width: float, height: float) -> dict[str, list[float]]:
    """Clamp boxes to page bounds and split/trim overlapping boxes without moving text order."""
    boxes: dict[str, list[float]] = {}
    ordered: list[str] = []
    default = [36.0, 36.0, max(37.0, width - 36.0), min(height - 36.0, 750.0)]
    for index, obj in enumerate(objects):
        oid = str(obj.get("id") or f"obj_{index}")
        bbox = obj.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            try:
                raw = [float(v) for v in bbox]
            except (TypeError, ValueError):
                raw = list(default)
        else:
            raw = list(default)
        x0, x1 = sorted((max(0.0, min(width - 1.0, raw[0])), max(0.0, min(width, raw[2]))))
        y0, y1 = sorted((max(0.0, min(height - 1.0, raw[1])), max(0.0, min(height, raw[3]))))
        x0 = max(0.0, min(width - 1.0, x0))
        x1 = max(x0 + 1.0, min(width, max(x0 + 1.0, x1)))
        y0 = max(0.0, min(height - 1.0, y0))
        y1 = max(y0 + 1.0, min(height, max(y0 + 1.0, y1)))
        boxes[oid] = [x0, y0, x1, y1]
        ordered.append(oid)
    for i, early_id in enumerate(ordered):
        early = boxes[early_id]
        for late_id in ordered[i + 1:]:
            late = boxes[late_id]
            ix = min(early[2], late[2]) - max(early[0], late[0])
            iy = min(early[3], late[3]) - max(early[1], late[1])
            if ix <= max(0.5, min(early[2] - early[0], late[2] - late[0]) * 0.02) or iy <= 1.0:
                continue
            ew, eh = early[2] - early[0], early[3] - early[1]
            lw, lh = late[2] - late[0], late[3] - late[1]
            x_frac, y_frac = ix / max(min(ew, lw), 1.0), iy / max(min(eh, lh), 1.0)
            if x_frac < y_frac * 0.75 and not (late[0] <= early[0] and late[2] >= early[2]):
                # Small horizontal collision (e.g. footnote vs copyright): trim the side losing less width.
                if late[0] >= early[0]:
                    if ix / max(ew, 1.0) <= ix / max(lw, 1.0):
                        early[2] = max(early[0] + 1.0, late[0])
                    else:
                        late[0] = min(late[2] - 1.0, early[2])
                else:
                    if ix / max(ew, 1.0) <= ix / max(lw, 1.0):
                        early[0] = min(early[2] - 1.0, late[2])
                    else:
                        late[2] = max(late[0] + 1.0, early[0])
                continue
            # Vertical collision: earlier reading-order object keeps its top region.
            if late[1] > early[1] + 2.0 and late[1] < early[3]:
                early[3] = max(early[1] + 1.0, late[1])
            elif late[3] > early[3] + 2.0:
                late[1] = min(late[3] - 1.0, early[3])
            elif late[1] > early[1] + 2.0:
                early[3] = max(early[1] + 1.0, late[1])
            elif early[1] > late[1] + 2.0:
                early[1] = min(early[3] - 1.0, late[3])
    return boxes


def pdf_text_lines_with_text(source_pdf: Path | str, page_number: int) -> list[tuple[list[float], str]]:
    """Return native text line boxes and text on a source page."""
    try:
        import pymupdf
        with pymupdf.open(str(source_pdf)) as doc:
            index = int(page_number) - 1
            if index < 0 or index >= doc.page_count:
                return []
            page = doc[index]
            dx, dy = page_origin_offset(page)
            lines: list[tuple[list[float], str]] = []
            for block in page.get_text("dict").get("blocks", []):
                if int(block.get("type") or 0) == 1:
                    continue
                for line in block.get("lines", []) or []:
                    text = "".join(str(span.get("text") or "") for span in line.get("spans", []) or []).strip()
                    if not text:
                        continue
                    box = line.get("bbox")
                    if isinstance(box, (list, tuple)) and len(box) == 4:
                        lines.append((
                            [float(box[0]) - dx, float(box[1]) - dy,
                             float(box[2]) - dx, float(box[3]) - dy],
                            text,
                        ))
            return lines
    except Exception:  # noqa: BLE001 - renderer boundary
        return []


def pdf_text_lines(source_pdf: Path | str, page_number: int) -> list[list[float]]:
    """Return native text line boxes on a source page (for crop boundary detection)."""
    return [box for box, _text in pdf_text_lines_with_text(source_pdf, page_number)]


_COMPLEX_MATH_RE = re.compile(
    r"\\(?:begin\{[^}]*\}|int|oint|iint|iiint|frac|dfrac|tfrac|sqrt|overline|underline|binom|matrix|cases|aligned|array)",
    re.IGNORECASE,
)


def extract_drawing_rules(page: Any, *, dx: float = 0.0, dy: float = 0.0) -> list[list[float]]:
    """Return horizontal/vertical vector line boxes (fraction bars, table rules) from a PyMuPDF page."""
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


def pdf_vector_rules(source_pdf: Path | str, page_number: int) -> list[list[float]]:
    """Return horizontal/vertical vector line boxes (fraction bars, table rules)."""
    try:
        import pymupdf
        with pymupdf.open(str(source_pdf)) as doc:
            index = int(page_number) - 1
            if index < 0 or index >= doc.page_count:
                return []
            page = doc[index]
            dx, dy = page_origin_offset(page)
            return extract_drawing_rules(page, dx=dx, dy=dy)
    except Exception:  # noqa: BLE001 - renderer boundary
        return []


def rules_in_bbox(rules: list[list[float]], bbox: list[float], margin: float = 1.5) -> int:
    count = 0
    for rule in rules or []:
        if not (isinstance(rule, (list, tuple)) and len(rule) == 4):
            continue
        cx = (float(rule[0]) + float(rule[2])) / 2.0
        cy = (float(rule[1]) + float(rule[3])) / 2.0
        if (float(bbox[0]) - margin <= cx <= float(bbox[2]) + margin
                and float(bbox[1]) - margin <= cy <= float(bbox[3]) + margin):
            count += 1
    return count


def equation_needs_vector_fallback(text: str, *, vector_rules: int = 0,
                                   font_size: float | None = None,
                                   min_font: float = 4.5) -> bool:
    raw = str(text or "")
    if vector_rules > 0:
        return True
    if font_size is not None and font_size < min_font:
        return True
    return bool(_COMPLEX_MATH_RE.search(raw))


def crop_vector_pdf(source_pdf: Path | str, page_number: int, bbox: list[float],
                    out_path: Path) -> bool:
    """Create a vector PDF clip of a page region for equation fallback rendering."""
    try:
        import pymupdf
        with pymupdf.open(str(source_pdf)) as src:
            index = int(page_number) - 1
            if index < 0 or index >= src.page_count:
                return False
            src_page = src[index]
            dx, dy = page_origin_offset(src_page)
            bx0, by0, bx1, by1 = (float(v) for v in bbox[:4])
            clip = pymupdf.Rect(bx0 + dx, by0 + dy, bx1 + dx, by1 + dy) & src_page.rect
            if clip.is_empty or clip.width < 1 or clip.height < 1:
                return False
            out = pymupdf.open()
            try:
                page = out.new_page(width=clip.width, height=clip.height)
                page.show_pdf_page(pymupdf.Rect(0, 0, clip.width, clip.height), src, index, clip=clip)
                data = out.tobytes()
            finally:
                out.close()
        from core.io_utils import write_bytes_atomic
        write_bytes_atomic(out_path, data)
        return out_path.is_file()
    except Exception:  # noqa: BLE001 - renderer boundary
        return False


def _collect_figure_obstacles(
    objects: list[dict[str, Any]], own_id: Any,
) -> tuple[list[list[float]], list[list[float]]]:
    """Partition sibling page objects into visual obstacles and text obstacles."""
    visuals: list[list[float]] = []
    texts: list[list[float]] = []
    for item in objects:
        if not isinstance(item, dict) or item.get("id") == own_id:
            continue
        bbox = item.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            continue
        try:
            ox0, oy0, ox1, oy1 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        box = [min(ox0, ox1), min(oy0, oy1), max(ox0, ox1), max(oy0, oy1)]
        kind = str(item.get("kind") or "").strip().casefold()
        (visuals if kind in VISUAL_KINDS else texts).append(box)
    return visuals, texts


def _clip_box_at_native_lines(
    box: list[float], text_lines: list[Any] | None,
) -> tuple[list[float], list[list[float]]]:
    """Trim box against overlapping native lines and return exterior line obstacles."""
    x0, y0, x1, y1 = box
    exterior_lines: list[list[float]] = []
    for item in text_lines or []:
        if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], str):
            line, line_text = item[0], item[1]
        else:
            line, line_text = item, ""
        if not (isinstance(line, list) and len(line) == 4):
            continue
        try:
            lx0, ly0, lx1, ly1 = (float(v) for v in line)
        except (TypeError, ValueError):
            continue
        lbox = [min(lx0, lx1), min(ly0, ly1), max(lx0, lx1), max(ly0, ly1)]
        is_caption = bool(re.match(r"^\s*(?:fig(?:ure)?\.?|table)\s*\d+", line_text, re.IGNORECASE))
        ix = max(0.0, min(x1, lbox[2]) - max(x0, lbox[0]))
        iy = max(0.0, min(y1, lbox[3]) - max(y0, lbox[1]))
        if ix * iy > 0.0 and not is_caption:
            continue
        exterior_lines.append(lbox)
        if min(x1, lbox[2]) - max(x0, lbox[0]) > 1.0 and y0 < lbox[1] < y1:
            y1 = max(y0 + 1.0, min(y1, lbox[1] - 0.5))
        elif min(y1, lbox[3]) - max(y0, lbox[1]) > 1.0 and x0 < lbox[0] < x1:
            x1 = max(x0 + 1.0, min(x1, lbox[0] - 0.5))
    return [x0, y0, x1, y1], exterior_lines


def _expand_axis(
    low: float, high: float, ortho_low: float, ortho_high: float, *,
    visuals: list[list[float]], texts: list[list[float]],
    page_min: float, page_max: float, max_expand: float,
    axis: int, text_gap: float = 2.0,
) -> tuple[float, float]:
    """Expand [low, high] along axis (0=X, 1=Y) up to nearby visual/text boundaries."""
    ortho = 1 - axis

    def overlaps_ortho(box: list[float]) -> bool:
        return min(ortho_high, box[ortho + 2]) - max(ortho_low, box[ortho]) > 0.5

    min_limit = page_min
    for box in visuals:
        if overlaps_ortho(box) and box[axis + 2] <= low + 0.5:
            min_limit = max(min_limit, (low + box[axis + 2]) / 2.0)
    for box in texts:
        if overlaps_ortho(box) and box[axis + 2] <= low + 0.5:
            min_limit = max(min_limit, box[axis + 2] + text_gap)
    new_low = min(low, max(low - max_expand, min_limit))

    max_limit = page_max
    for box in visuals:
        if overlaps_ortho(box) and box[axis] >= high - 0.5:
            max_limit = min(max_limit, (high + box[axis]) / 2.0)
    for box in texts:
        if overlaps_ortho(box) and box[axis] >= high - 0.5:
            max_limit = min(max_limit, box[axis] - text_gap)
    new_high = max(high, min(high + max_expand, max_limit))
    return new_low, max(new_low + 1.0, new_high)


def expand_figure_bbox(obj: dict[str, Any], objects: list[dict[str, Any]],
                       page_width: float, page_height: float,
                       *, max_expand: float = 45.0, margin: float = 1.0,
                       page_margin: float = 12.0,
                       text_lines: list[Any] | None = None) -> list[float]:
    """Expand a vision figure bbox to capture surrounding figure content (labels, axes)."""
    own_bbox = obj.get("bbox")
    if not (isinstance(own_bbox, list) and len(own_bbox) == 4):
        return [36.0, 36.0, max(37.0, page_width - 36.0), max(37.0, page_height - 36.0)]
    raw_x0, raw_y0, raw_x1, raw_y1 = (float(v) for v in own_bbox)
    x0, x1 = sorted((max(0.0, raw_x0), min(page_width, raw_x1)))
    y0, y1 = sorted((max(0.0, raw_y0), min(page_height, raw_y1)))
    visuals, text_objects = _collect_figure_obstacles(objects, obj.get("id"))
    (x0, y0, x1, y1), line_boxes = _clip_box_at_native_lines([x0, y0, x1, y1], text_lines)
    text_obstacles = line_boxes + text_objects
    y0, y1 = _expand_axis(
        y0, y1, x0, x1, visuals=visuals, texts=text_obstacles,
        page_min=page_margin, page_max=page_height - page_margin,
        max_expand=max_expand, axis=1,
    )
    x0, x1 = _expand_axis(
        x0, x1, y0, y1, visuals=visuals, texts=text_obstacles,
        page_min=page_margin, page_max=page_width - page_margin,
        max_expand=max_expand, axis=0,
    )
    return [x0, y0, x1, y1]

def source_render_width(text: str, box_w: float, x0: float, page_width: float,
                        font: Any, font_size: float) -> float:
    """Slightly widen source text boxes so metric differences do not force wrapping."""
    page_limit = max(box_w, page_width - x0 - 2.0)
    plain = " ".join(str(text or "").split())
    if font is None or not plain:
        return min(page_limit, box_w * 1.04)
    lines = _wrap_count(plain, font, font_size, box_w * 1.025 + 0.5)
    if lines is not None and lines <= 1:
        needed = float(font.text_length(plain, fontsize=font_size))
        if needed <= box_w * 1.06:
            return min(page_limit, max(box_w, needed * 1.035 + 1.5))
    return min(page_limit, box_w * 1.04)


def textblock(x0: float, y0: float, width: float, height: float, body: str,
              *, font_size: float | None = None, line_height: float | None = None,
              align: str = "left", bold: bool = False, italic: bool = False,
              font_family: str = "") -> str:
    family = {
        "narrow": "\\ifdefined\\sourcenarrow\\sourcenarrow\\else\\sffamily\\fi ",
        "sans": "\\ifdefined\\sourcesans\\sourcesans\\else\\sffamily\\fi ",
        "mono": "\\ifdefined\\sourcemono\\sourcemono\\else\\ttfamily\\fi ",
    }.get(font_family, "")
    style = family + ("\\bfseries " if bold else "") + ("\\itshape " if italic else "")
    if font_size is not None:
        lh = line_height if line_height is not None else round(font_size * 1.22, 2)
        alignment = "\\centering" if align == "center" else "\\raggedright"
        body = (
            f"{alignment}\\fontsize{{{font_size:.2f}bp}}{{{lh:.2f}bp}}\\selectfont\n"
            f"{style}{body}"
        )
    elif style:
        body = f"{style}{body}"
    return (
        f"\\begin{{textblock*}}{{{width:.2f}bp}}({x0:.2f}bp,{y0:.2f}bp)\n"
        f"{body}\n"
        "\\end{textblock*}"
    )
