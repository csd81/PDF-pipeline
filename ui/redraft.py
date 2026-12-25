"""Backward-compatible re-export; redraft logic lives in ``pipeline.redraft``."""
from __future__ import annotations

from pipeline.redraft import propagate_fixes, redraft_item

__all__ = ["propagate_fixes", "redraft_item"]
