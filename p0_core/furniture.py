"""Detect repeated page headers, footers, folios and copyright lines."""
from __future__ import annotations
import re
from typing import Any, Mapping

_FURNITURE_KINDS = frozenset({
    "header", "running_header", "running_head", "page_header",
    "footer", "running_footer", "page_footer", "page_number", "folio", "copyright",
})
_HEADER_RES = (
    re.compile(r"\bNATURE\s+VOL\b", re.IGNORECASE),
    re.compile(r"\bLETTERS\s+TO\s+NATURE\b", re.IGNORECASE),
)
_COPYRIGHT_RE = re.compile(r"©\s*(?:19|20)\d{2}\s+.*(?:Nature\s+Publishing\s+Group|Copyright)", re.IGNORECASE)


def is_page_furniture(obj: Mapping[str, Any], page: Mapping[str, Any] | None = None) -> bool:
    """Return True for running headers/footers, page numbers and copyright lines."""
    if obj.get("furniture") is True:
        return True
    kind = str(obj.get("kind") or "").strip().casefold()
    if kind in _FURNITURE_KINDS:
        return True
    texts = [
        str(obj.get(key) or "").strip()
        for key in ("text", "target_text")
        if str(obj.get(key) or "").strip()
    ]
    for text in texts:
        flat = " ".join(text.split())
        if any(pattern.search(flat) for pattern in _HEADER_RES):
            return True
        if _COPYRIGHT_RE.search(flat) or (flat.startswith("©") and "publishing group" in flat.casefold()):
            return True
        if re.fullmatch(r"\d{1,4}", flat):
            if kind in {"page_number", "folio"}:
                return True
            bbox = obj.get("bbox")
            height = float(page.get("height") or 0) if isinstance(page, Mapping) else 0.0
            if isinstance(bbox, list) and len(bbox) == 4 and height > 0:
                try:
                    y0, y1 = sorted((float(bbox[1]), float(bbox[3])))
                except (TypeError, ValueError):
                    y0 = y1 = 0.0
                if y1 <= height * 0.12 or y0 >= height * 0.88:
                    return True
    return False


__all__ = ["is_page_furniture"]
