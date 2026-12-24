"""Terminology knowledge-base resolution and config-glossary merging."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from p0_core.quality import (
    AcceptedVariantEntry,
    GlossaryEntry,
    TerminologyKnowledgeBase,
)

DEFAULT_KB_DIR = Path(__file__).resolve().parent / "terminology"


def kb_dir(config: Mapping[str, Any]) -> Path:
    raw_dir = config.get("terminology_dir")
    if raw_dir:
        return Path(str(raw_dir))
    import os

    from p0_core.knowledge_home import DEFAULT_KB_HOME, resolve_central_terminology_dir
    if config.get("kb_dir") or os.environ.get("PIPELINE_KB_DIR", "").strip():
        return resolve_central_terminology_dir(config)
    central_term = DEFAULT_KB_HOME / "terminology"
    if central_term.is_dir():
        return central_term
    return DEFAULT_KB_DIR


def terminology_input_files(config: Mapping[str, Any]) -> list[Path]:
    """Existing terminology TSV tables consumed by the quality adapter."""
    directory = kb_dir(config)
    return sorted(directory.glob("*.tsv")) if directory.is_dir() else []


def load_knowledge_base(config: Mapping[str, Any]) -> TerminologyKnowledgeBase:
    """Load TSV terminology tables and apply config-level glossary overrides."""
    directory = kb_dir(config)
    base = (
        TerminologyKnowledgeBase.from_directory(directory)
        if directory.is_dir()
        else TerminologyKnowledgeBase()
    )
    glossary = config.get("glossary") or {}
    if not isinstance(glossary, dict) or not glossary:
        return base

    overridden = {str(k).strip().casefold() for k in glossary if str(k).strip()}
    entries: list[GlossaryEntry] = []
    variants: list[AcceptedVariantEntry] = []
    for source, value in sorted(glossary.items(), key=lambda kv: str(kv[0])):
        source_term = str(source).strip()
        if not source_term:
            continue
        options = (
            [str(v).strip() for v in value]
            if isinstance(value, (list, tuple))
            else [str(value).strip()]
        )
        options = [o for o in options if o]
        if not options:
            continue
        entries.append(
            GlossaryEntry(source_term=source_term, canonical_hu=options[0], domain="general")
        )
        for variant in options[1:]:
            variants.append(
                AcceptedVariantEntry(source_term=source_term, variant_hu=variant, domain="general")
            )

    return TerminologyKnowledgeBase(
        glossary=tuple(e for e in base.glossary if e.source_term.casefold() not in overridden)
        + tuple(entries),
        keep_english=tuple(e for e in base.keep_english if e.term.casefold() not in overridden),
        false_friends=tuple(
            e for e in base.false_friends if e.source_term.casefold() not in overridden
        ),
        accepted_variants=tuple(
            v for v in base.accepted_variants if v.source_term.casefold() not in overridden
        )
        + tuple(variants),
        domain_rules=tuple(
            r for r in base.domain_rules if r.source_term.casefold() not in overridden
        ),
    )


def terminology_hints(config: Mapping[str, Any]) -> dict[str, str]:
    """Canonical target terms from the active terminology knowledge base."""
    kb = load_knowledge_base(config)
    style = config.get("style") if isinstance(config.get("style"), Mapping) else {}
    domain = str(config.get("terminology_domain") or style.get("domain") or "ml")
    return {
        entry.source_term: entry.canonical_hu
        for entry in kb.glossary
        if entry.domain in {"general", domain}
    }


# Compatibility aliases for callers that used the older private names.
_DEFAULT_KB_DIR = DEFAULT_KB_DIR
_kb_dir = kb_dir
_knowledge_base = load_knowledge_base


__all__ = [
    "DEFAULT_KB_DIR",
    "kb_dir",
    "load_knowledge_base",
    "terminology_hints",
    "terminology_input_files",
]
