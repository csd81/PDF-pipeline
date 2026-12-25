"""Zero-dependency local web workbench for human-in-the-loop translation review."""
from __future__ import annotations

from ui.knowledge_db import KnowledgeDB
from ui.store import ReviewStore
from ui.validator_api import validate_candidate_text

__all__ = ["KnowledgeDB", "ReviewStore", "validate_candidate_text"]
