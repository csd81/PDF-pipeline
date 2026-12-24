"""Parse 1-based page selection expressions such as ``1`` or ``1,3-5``."""
from __future__ import annotations

from typing import Any


def parse_page_selection(raw: Any) -> list[int] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (list, tuple)):
        values: list[int] = []
        for item in raw:
            try:
                page = int(item)
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid_page_selection") from exc
            if page < 1:
                raise ValueError("invalid_page_selection")
            values.append(page)
        return sorted(set(values))
    if isinstance(raw, bool):
        raise ValueError("invalid_page_selection")
    text = str(raw).strip()
    if not text:
        return None
    pages: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            raise ValueError("invalid_page_selection")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError("invalid_page_selection")
            start, end = int(bounds[0]), int(bounds[1])
            if start < 1 or end < start:
                raise ValueError("invalid_page_selection")
            pages.update(range(start, end + 1))
        elif token.isdigit():
            page = int(token)
            if page < 1:
                raise ValueError("invalid_page_selection")
            pages.add(page)
        else:
            raise ValueError("invalid_page_selection")
    return sorted(pages)


__all__ = ["parse_page_selection"]
