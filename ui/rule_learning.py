"""Backward-compatible re-export; rule learning logic lives in ``pipeline.rule_learning``."""
from __future__ import annotations

from pipeline.rule_learning import distill_edit_to_candidates, distill_review_rows

__all__ = ["distill_edit_to_candidates", "distill_review_rows"]
