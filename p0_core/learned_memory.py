"""Lightweight token-overlap few-shot memory backed by learned_v1.jsonl (zero deps)."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from p0_core.text_utils import alnum_tokens

DEFAULT_LEARNED_JSONL = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "dataset"
    / "learned_v1.jsonl"
)


@dataclass(frozen=True, slots=True)
class LearnedExample:
    source_en: str
    approved_hu: str
    draft_hu: str = ""
    was_edited: bool = False
    domain: str = "ml"
    tokens: frozenset[str] = frozenset()


def resolve_learned_jsonl(config: Mapping[str, Any] | None = None) -> Path:
    raw = (config or {}).get("learned_jsonl")
    return Path(str(raw)) if raw else DEFAULT_LEARNED_JSONL


def load_learned_examples(
    path: Path | str | None = None,
    *,
    domain: str | None = None,
) -> tuple[LearnedExample, ...]:
    """Load human-approved examples from a JSONL file; missing files return ()."""
    target = Path(path) if path is not None else DEFAULT_LEARNED_JSONL
    if not target.is_file():
        return ()
    domain_norm = str(domain or "").strip().casefold()
    examples: list[LearnedExample] = []
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return ()
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, Mapping):
            continue
        src = str(row.get("source_en") or "").strip()
        approved = str(row.get("approved_hu") or "").strip()
        if not src or not approved:
            continue
        row_domain = str(row.get("domain") or "ml").strip().casefold()
        if domain_norm and row_domain not in {domain_norm, "general"}:
            continue
        tokens = frozenset(alnum_tokens(src, min_length=3))
        if not tokens:
            continue
        examples.append(
            LearnedExample(
                source_en=src,
                approved_hu=approved,
                draft_hu=str(row.get("draft_hu") or "").strip(),
                was_edited=bool(row.get("was_edited", False)),
                domain=row_domain,
                tokens=tokens,
            )
        )
    return tuple(examples)


def retrieve_few_shot_examples(
    source_text: str,
    examples: Sequence[LearnedExample],
    *,
    max_examples: int = 3,
    min_score: float = 0.12,
) -> list[dict[str, str]]:
    """Return top-k most similar past (source_en -> approved_hu) pairs via Jaccard overlap."""
    limit = max(0, int(max_examples or 0))
    if limit == 0 or not examples:
        return []
    query_tokens = frozenset(alnum_tokens(source_text, min_length=3))
    if not query_tokens:
        return []
    src_norm = " ".join(str(source_text or "").split()).casefold()

    scored: list[tuple[float, int, LearnedExample]] = []
    for ex in examples:
        if " ".join(ex.source_en.split()).casefold() == src_norm:
            # Exact match gets highest score so identical sentences stay consistent.
            scored.append((1.0, 1 if ex.was_edited else 0, ex))
            continue
        inter = len(query_tokens & ex.tokens)
        if inter == 0:
            continue
        union = len(query_tokens | ex.tokens)
        score = inter / union if union > 0 else 0.0
        if score >= min_score:
            scored.append((score, 1 if ex.was_edited else 0, ex))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2].source_en))
    return [
        {"source_text": ex.source_en, "approved_target": ex.approved_hu}
        for _score, _edited, ex in scored[:limit]
    ]


def retrieve_central_few_shot(
    source_text: str,
    config: Mapping[str, Any] | None = None,
    *,
    domain: str = "",
    max_examples: int = 3,
    fallback_examples: Sequence[LearnedExample] = (),
    store: Any = None,
) -> list[dict[str, str]]:
    """Query centralized SQLite FTS5 KnowledgeStore first, falling back to JSONL examples."""
    limit = max(0, int(max_examples or 0))
    if limit == 0:
        return []
    cfg = config or {}
    active_store = store
    if active_store is None:
        from p0_core.knowledge_home import KnowledgeStore, resolve_knowledge_db_path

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
    if fallback_examples:
        return retrieve_few_shot_examples(
            source_text, fallback_examples, max_examples=limit
        )
    return []


__all__ = [
    "DEFAULT_LEARNED_JSONL",
    "LearnedExample",
    "load_learned_examples",
    "resolve_learned_jsonl",
    "retrieve_central_few_shot",
    "retrieve_few_shot_examples",
]
