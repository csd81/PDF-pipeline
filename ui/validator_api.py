"""Backward-compatible re-export; candidate validation lives in ``pipeline.validator_api``."""
from __future__ import annotations

from pipeline.validator_api import validate_candidate_text

__all__ = ["validate_candidate_text"]
