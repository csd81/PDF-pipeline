"""Shared document object-kind taxonomy and table row normalization."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

VISUAL_KINDS = frozenset({
    "figure", "image", "diagram", "chart", "visual", "photo", "photograph",
    "drawing", "graphic", "panel", "illustration", "logo",
})
HEADING_KINDS = frozenset({
    "title", "subtitle", "heading", "section", "chapter",
    "heading1", "heading2", "heading3", "heading4", "heading5", "heading6",
})
EQUATION_KINDS = frozenset({
    "equation", "math", "formula", "inline_math", "display_math", "math_block", "equation_block",
})
TABLE_KINDS = frozenset({"table"})
NOTE_KINDS = frozenset({"note", "footnote", "endnote", "sidenote", "margin_note"})
CAPTION_KINDS = frozenset({"caption", "figure_caption", "table_caption", "image_caption"})

TABLE_METADATA_KEYS: tuple[str, ...] = (
    "table", "rows", "cells", "row_count", "col_count", "header_rows",
    "table_id", "table_structure", "structure", "cell_ids",
)
NOTE_METADATA_KEYS: tuple[str, ...] = (
    "note_type", "note_id", "anchor", "anchor_id", "anchor_target",
    "anchor_marker", "marker", "reference_target", "note_number",
    "number", "continuation_of", "continued_by", "continuation_group",
)


def is_visual_kind(kind: Any) -> bool:
    return str(kind or "").strip().casefold() in VISUAL_KINDS


def is_visual_object(obj: Mapping[str, Any]) -> bool:
    """True for visual objects, excluding unlabelled/undescribed raw 'visual' hints."""
    kind = str(obj.get("kind") or "").strip().casefold()
    if kind not in VISUAL_KINDS:
        return False
    if kind == "visual":
        return bool(str(obj.get("text") or "").strip() or obj.get("labels"))
    return True


def kind_group(kind: Any) -> str:
    """Map a raw object kind or role to a coarse layout/rendering group."""
    value = str(kind or "").strip().casefold()
    if value in HEADING_KINDS:
        return "heading"
    if value in EQUATION_KINDS:
        return "equation"
    if value in TABLE_KINDS:
        return "table"
    if value in VISUAL_KINDS:
        return "figure"
    if value in CAPTION_KINDS:
        return "caption"
    if value in NOTE_KINDS:
        return "note"
    return "paragraph"


def copy_object_metadata(source: Mapping[str, Any], target: dict[str, Any]) -> None:
    """Copy preserved table and note metadata fields from source to target."""
    for key in TABLE_METADATA_KEYS:
        if key in source:
            target[key] = source[key]
    if kind_group(source.get("kind")) == "note":
        for key in NOTE_METADATA_KEYS:
            if key in source:
                target[key] = source[key]


def _table_cell_text(cell: Any) -> str:
    if isinstance(cell, Mapping):
        for key in ("source_text", "target_text", "text", "content", "value"):
            if isinstance(cell.get(key), str):
                return cell[key]
        return ""
    return str(cell)


def table_rows(obj: Mapping[str, Any], table_key: str = "table") -> list[list[str]]:
    """Extract normalized table rows from source or target table metadata."""
    table = obj.get(table_key) if isinstance(obj.get(table_key), Mapping) else {}
    raw_rows = table.get("rows") or obj.get("rows")
    rows: list[list[str]] = []
    if isinstance(raw_rows, list):
        for row in raw_rows:
            if isinstance(row, Mapping) and isinstance(row.get("cells"), list):
                rows.append([_table_cell_text(cell) for cell in row["cells"]])
            elif isinstance(row, (list, tuple)):
                rows.append([_table_cell_text(cell) for cell in row])
    return rows


def has_table_cells(rows: list[list[Any]] | None) -> bool:
    """True when any cell in a table row grid contains non-whitespace text."""
    return any(str(cell).strip() for row in (rows or ()) for cell in (row or ()))


def flatten_table_rows(rows: list[list[str]]) -> str:
    """Join non-empty table cells into a single whitespace-normalized string."""
    return " ".join(str(cell).strip() for row in rows for cell in row if str(cell).strip())


def ordered_page_objects(page: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return page objects in deterministic reading order (column-aware fallback)."""
    raw_objects = [o for o in (page.get("objects") or ()) if isinstance(o, Mapping)]
    if not raw_objects:
        return []
    if all(
        isinstance(o.get("reading_order"), int)
        and not isinstance(o.get("reading_order"), bool)
        for o in raw_objects
    ):
        indexed = sorted(
            enumerate(raw_objects),
            key=lambda pair: (int(pair[1]["reading_order"]), pair[0]),
        )
        return [dict(o) for _, o in indexed]

    width = float(page.get("width") or 0.0)
    boxes: list[tuple[int, dict[str, Any], list[float] | None]] = []
    for idx, obj in enumerate(raw_objects):
        raw_box = obj.get("bbox")
        box: list[float] | None = None
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            try:
                x0, y0, x1, y1 = (float(v) for v in raw_box)
                box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
            except (TypeError, ValueError):
                box = None
        boxes.append((idx, dict(obj), box))

    narrow = [
        b for _, _, b in boxes
        if b is not None and (width <= 0 or (b[2] - b[0]) < width * 0.62)
    ]
    has_two_cols = (
        width > 0
        and any((b[0] + b[2]) / 2.0 < width * 0.5 for b in narrow)
        and any((b[0] + b[2]) / 2.0 >= width * 0.5 for b in narrow)
    )
    if not has_two_cols:
        boxes.sort(
            key=lambda item: (
                (item[2][1], item[2][0], item[0]) if item[2] else (1e9, 1e9, item[0])
            )
        )
        return [obj for _, obj, _ in boxes]

    narrow_top = min((b[1] for b in narrow), default=0.0)
    narrow_bottom = max((b[3] for b in narrow), default=1e9)

    def _col_sort_key(
        item: tuple[int, dict[str, Any], list[float] | None],
    ) -> tuple[int, float, float, int]:
        idx, _obj, b = item
        if b is None:
            return (3, 1e9, 1e9, idx)
        is_full = (b[2] - b[0]) >= width * 0.62
        if is_full:
            if b[3] <= narrow_top + 2.0:
                return (0, b[1], b[0], idx)
            if b[1] >= narrow_bottom - 2.0:
                return (3, b[1], b[0], idx)
            return (1, b[1], b[0], idx)
        col = 1 if (b[0] + b[2]) / 2.0 < width * 0.5 else 2
        return (col, b[1], b[0], idx)

    boxes.sort(key=_col_sort_key)
    return [obj for _, obj, _ in boxes]


__all__ = [
    "CAPTION_KINDS", "EQUATION_KINDS", "HEADING_KINDS", "NOTE_KINDS",
    "NOTE_METADATA_KEYS", "TABLE_KINDS", "TABLE_METADATA_KEYS", "VISUAL_KINDS",
    "copy_object_metadata", "flatten_table_rows", "has_table_cells",
    "is_visual_kind", "is_visual_object", "kind_group",
    "ordered_page_objects", "table_rows",
]
