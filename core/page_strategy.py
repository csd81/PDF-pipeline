"""Deterministic per-page analysis: born-digital text layer vs scanned image page."""
from __future__ import annotations

import re
from typing import Any

_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž0-9]{2,}")
_MIN_NATIVE_ALNUM = 8
_MIN_NATIVE_WORDS = 2
_VISUAL_DRAWING_THRESHOLD = 20


def _clipped_area(
    box: Any,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> float:
    if not (isinstance(box, (list, tuple)) and len(box) == 4):
        return 0.0
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return 0.0
    x0, x1 = max(x_min, min(x0, x1)), max(x_min, min(x_max, max(x0, x1)))
    y0, y1 = max(y_min, min(y0, y1)), max(y_min, min(y_max, max(y0, y1)))
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def analyze_page(page: Any) -> dict[str, Any]:
    """Classify a PyMuPDF page without OCR or provider calls.

    A born-digital page has a real embedded text layer and is processed
    native-first. A scanned page has no meaningful text layer and is routed to
    vision/OCR. Pages with a native text layer plus visual content keep the
    native text strategy but allow a visual-only vision pass downstream.
    """
    x_min = y_min = x_max = y_max = 0.0
    width = height = 0.0
    try:
        rect = page.rect
        x_min, y_min = float(rect.x0), float(rect.y0)
        x_max, y_max = float(rect.x1), float(rect.y1)
        width, height = float(rect.width), float(rect.height)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        pass
    text = ""
    block_count = 0
    try:
        text = str(page.get_text("text") or "")
        for raw in page.get_text("blocks") or []:
            if len(raw) >= 7 and int(raw[6]) == 0 and str(raw[4] or "").strip():
                block_count += 1
    except Exception:  # noqa: BLE001 - extraction boundary
        text = ""
    stripped = " ".join(text.split())
    alnum = sum(1 for ch in stripped if ch.isalnum())
    words = len(_WORD_RE.findall(stripped))
    has_text_layer = bool(block_count and alnum >= _MIN_NATIVE_ALNUM and words >= _MIN_NATIVE_WORDS)

    image_count = 0
    image_area = 0.0
    try:
        image_count = len(page.get_images(full=True) or [])
        for info in page.get_image_info() or []:
            image_area += _clipped_area(info.get("bbox"), x_min, y_min, x_max, y_max)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        pass
    drawing_count = 0
    try:
        drawing_count = len(page.get_drawings() or [])
    except Exception:  # noqa: BLE001 - extraction boundary
        drawing_count = 0
    page_area = width * height if width > 0 and height > 0 else 0.0
    image_area_ratio = round(min(1.0, image_area / page_area), 4) if page_area else 0.0
    has_visuals = bool(image_count or drawing_count >= _VISUAL_DRAWING_THRESHOLD)

    is_blank = bool(
        not has_text_layer and image_count == 0 and drawing_count == 0 and alnum == 0
    )
    page_type = "born_digital" if has_text_layer else "scanned"
    strategy = "native_first" if has_text_layer else "vision_ocr"
    return {
        "page_type": page_type,
        "strategy": strategy,
        "is_blank": is_blank,
        "has_text_layer": has_text_layer,
        "native_text_chars": len(stripped),
        "native_alnum_chars": alnum,
        "native_word_count": words,
        "native_block_count": block_count,
        "image_count": image_count,
        "image_area_ratio": image_area_ratio,
        "drawing_count": drawing_count,
        "has_visuals": has_visuals,
        # Native pages without figures/drawings need no vision provider call.
        "needs_vision": bool(not has_text_layer or has_visuals),
    }


def normalize_strategy(page: dict[str, Any]) -> dict[str, Any]:
    """Best-effort defaults for legacy extracted pages lacking analysis fields."""
    if isinstance(page.get("strategy"), str) and page.get("page_type") in {"born_digital", "scanned"}:
        return page
    page_type = "born_digital" if page.get("has_text_layer") is True else "scanned"
    page.setdefault("page_type", page_type)
    page.setdefault("strategy", "native_first" if page_type == "born_digital" else "vision_ocr")
    page.setdefault("has_text_layer", page_type == "born_digital")
    page.setdefault("has_visuals", bool(page.get("images")))
    page.setdefault("is_blank", False)
    page.setdefault("needs_vision", bool(page["strategy"] == "vision_ocr" or page["has_visuals"]))
    return page
