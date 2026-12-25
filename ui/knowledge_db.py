"""Backward-compatible re-export; rule and TSV logic lives in ``pipeline.rule_distiller``."""
from __future__ import annotations

from pipeline.rule_distiller import KnowledgeDB

__all__ = ["KnowledgeDB"]
