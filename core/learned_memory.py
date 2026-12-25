"""Few-shot translation memory resolution backed by KnowledgeStore."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.knowledge_home import KnowledgeStore, resolve_knowledge_db_path

DEFAULT_LEARNED_JSONL = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "dataset"
    / "learned_v1.jsonl"
)


def resolve_learned_jsonl(config: Mapping[str, Any] | None = None) -> Path:
    raw = (config or {}).get("learned_jsonl")
    return Path(str(raw)) if raw else DEFAULT_LEARNED_JSONL


def retrieve_central_few_shot(
    source_text: str,
    config: Mapping[str, Any] | None = None,
    *,
    domain: str = "",
    max_examples: int = 3,
    store: KnowledgeStore | None = None,
    fallback_store: KnowledgeStore | None = None,
) -> list[dict[str, str]]:
    """Query centralized JSONL KnowledgeStore first, falling back to configured learned_jsonl."""
    limit = max(0, int(max_examples or 0))
    if limit == 0:
        return []
    cfg = config or {}
    active_store = store
    if active_store is None:
        db_path = resolve_knowledge_db_path(cfg)
        if db_path.is_file():
            active_store = KnowledgeStore(db_path)
    if active_store is not None:
        hits = active_store.retrieve_few_shot(
            source_text,
            domain=domain,
            max_examples=limit,
            include_rejected=True,
        )
        if hits:
            return hits
    fb = fallback_store
    if fb is None:
        learned_path = resolve_learned_jsonl(cfg)
        if learned_path.is_file() and (active_store is None or learned_path.resolve() != active_store.db_path):
            fb = KnowledgeStore(learned_path)
    if fb is not None:
        return fb.retrieve_few_shot(
            source_text,
            domain=domain,
            max_examples=limit,
            include_rejected=True,
        )
    return []


__all__ = [
    "DEFAULT_LEARNED_JSONL",
    "resolve_learned_jsonl",
    "retrieve_central_few_shot",
]
