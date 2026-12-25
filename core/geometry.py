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


__all__ = [
    "bbox_area", "bbox_intersection", "bbox_overlap_ratio", "boxes_overlap",
    "is_number", "parse_bbox", "x_overlap_ratio",
]
