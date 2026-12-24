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


__all__ = [
    "CAPTION_KINDS", "EQUATION_KINDS", "HEADING_KINDS", "NOTE_KINDS",
    "NOTE_METADATA_KEYS", "TABLE_KINDS", "TABLE_METADATA_KEYS", "VISUAL_KINDS",
    "copy_object_metadata", "is_visual_kind", "kind_group", "table_rows",
]
