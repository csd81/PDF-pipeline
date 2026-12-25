"""Shared 2D bounding-box geometry utilities (PDF point coordinates)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def is_number(value: Any) -> bool:
    """Return True when value is an int or float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_bbox(value: Any) -> list[float] | None:
    """Validate and normalize a 4-element numeric bounding box to [x0, y0, x1, y1]."""
    if (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(is_number(v) for v in value)
    ):
        x0, y0, x1, y1 = (float(v) for v in value)
        return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return None


def bbox_area(box: Sequence[float] | None) -> float:
    """Return the non-negative area of a bounding box."""
    if not box or len(box) != 4:
        return 0.0
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def bbox_intersection(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    """Return the intersection area of two bounding boxes."""
    if not a or not b or len(a) != 4 or len(b) != 4:
        return 0.0
    ix = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    iy = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    return ix * iy


def bbox_iou(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    """Return the Intersection-over-Union (IoU) of two bounding boxes."""
    if not a or not b or len(a) != 4 or len(b) != 4:
        return 0.0
    try:
        inter = bbox_intersection(a, b)
        union = bbox_area(a) + bbox_area(b) - inter
    except (TypeError, ValueError):
        return 0.0
    return inter / union if union > 0 else 0.0


def bbox_overlap_ratio(
    a: Sequence[float] | None,
    b: Sequence[float] | None,
    *,
    margin: float = 0.0,
) -> float:
    """Return intersection area divided by the smaller box area (optional margin on b)."""
    if not a or not b or len(a) != 4 or len(b) != 4:
        return 0.0
    expanded = [
        float(b[0]) - margin,
        float(b[1]) - margin,
        float(b[2]) + margin,
        float(b[3]) + margin,
    ]
    denom = min(bbox_area(a), bbox_area(expanded))
    return bbox_intersection(a, expanded) / denom if denom > 0 else 0.0


def x_overlap_ratio(a: Sequence[float], b: Sequence[float]) -> float:
    """Return horizontal overlap divided by the narrower box width."""
    inter = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    denom = min(max(0.0, float(a[2]) - float(a[0])), max(0.0, float(b[2]) - float(b[0])))
    return inter / denom if denom > 0 else 0.0


def boxes_overlap(a: Sequence[float], b: Sequence[float], *, margin: float = 0.0) -> bool:
    """Return True if boxes overlap when expanded by margin."""
    return not (
        float(a[2]) < float(b[0]) - margin
        or float(a[0]) > float(b[2]) + margin
        or float(a[3]) < float(b[1]) - margin
        or float(a[1]) > float(b[3]) + margin
    )



def page_origin_offset(page: Any) -> tuple[float, float]:
    """Return the (x0, y0) origin offset of a page rect, defaulting to (0.0, 0.0)."""
    try:
        rect = page.rect
        return float(rect.x0), float(rect.y0)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return 0.0, 0.0


def normalize_page_origin(page: dict[str, Any]) -> dict[str, Any]:
    """Shift page block and image bboxes into (0, 0)-based coordinates once."""
    if page.get("origin_normalized"):
        return page
    origin = page.get("origin")
    if not (isinstance(origin, (list, tuple)) and len(origin) == 2):
        return page
    try:
        dx, dy = float(origin[0]), float(origin[1])
    except (TypeError, ValueError):
        return page
    if dx == 0.0 and dy == 0.0:
        return page

    def _shift_items(items: Any) -> list[Any]:
        if not isinstance(items, list):
            return []
        shifted: list[Any] = []
        for item in items:
            if not isinstance(item, dict):
                shifted.append(item)
                continue
            box = parse_bbox(item.get("bbox"))
            if box is not None:
                item = {
                    **item,
                    "bbox": [
                        round(box[0] - dx, 3),
                        round(box[1] - dy, 3),
                        round(box[2] - dx, 3),
                        round(box[3] - dy, 3),
                    ],
                }
            shifted.append(item)
        return shifted

    return {
        **page,
        "origin_normalized": True,
        "blocks": _shift_items(page.get("blocks")),
        "images": _shift_items(page.get("images")),
    }


def validate_bbox_on_page(
    bbox: Any, width: float, height: float, *, strict_positive_area: bool = False,
) -> str | None:
    """Return 'invalid', 'inverted', 'out_of_bounds', or None when bbox fits on page."""
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(is_number(v) for v in bbox):
        return "invalid"
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if (x1 <= x0 or y1 <= y0) if strict_positive_area else (x1 < x0 or y1 < y0):
        return "inverted"
    if width and height and (x0 < -1 or y0 < -1 or x1 > width + 1 or y1 > height + 1):
        return "out_of_bounds"
    return None


__all__ = [
    "bbox_area", "bbox_intersection", "bbox_iou", "bbox_overlap_ratio",
    "boxes_overlap", "is_number", "normalize_page_origin",
    "page_origin_offset", "parse_bbox", "validate_bbox_on_page", "x_overlap_ratio",
]
