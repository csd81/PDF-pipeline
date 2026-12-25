"""Terminology knowledge-base resolution and config-glossary merging."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from quality import (
    AcceptedVariantEntry,
    GlossaryEntry,
    TerminologyKnowledgeBase,
)

DEFAULT_KB_DIR = Path(__file__).resolve().parent.parent / "kb" / "terminology"


def kb_dir(config: Mapping[str, Any]) -> Path:
    raw_dir = config.get("terminology_dir")
    if raw_dir:
        return Path(str(raw_dir))
    import os

    from pipeline.knowledge_home import DEFAULT_KB_HOME, resolve_central_terminology_dir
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
        dnt_rules=base.dnt_rules,
        style_rules=base.style_rules,
    )


def _resolve_domain(config: Mapping[str, Any]) -> str:
    style = config.get("style") if isinstance(config.get("style"), Mapping) else {}
    return str(
        config.get("terminology_domain")
        or config.get("domain")
        or style.get("domain")
        or "ml"
    )


def terminology_hints(config: Mapping[str, Any]) -> dict[str, str]:
    """Canonical target terms from the active terminology knowledge base."""
    kb = load_knowledge_base(config)
    domain = _resolve_domain(config)
    return {
        entry.source_term: entry.canonical_hu
        for entry in kb.glossary
        if entry.domain in {"general", domain}
    }


def segment_rule_hints(
    source_text: str,
    config: Mapping[str, Any],
    *,
    kb: TerminologyKnowledgeBase | None = None,
) -> dict[str, Any]:
    """Return only KB rules triggered by source_text for compact worker prompt injection."""
    from quality.terminology import (
        _context_matches,
        _find_english_term_span,
        _find_exact_phrase_span,
    )

    knowledge_base = kb if kb is not None else load_knowledge_base(config)
    domain = _resolve_domain(config)
    domains = {"general", domain}
    src_text = str(source_text or "")
    src_lower = src_text.casefold()

    dnt: list[dict[str, Any]] = []
    for entry in knowledge_base.dnt_rules:
        if entry.domain not in domains:
            continue
        if _find_english_term_span(src_text, entry.src_pattern) is None:
            continue
        hint: dict[str, Any] = {
            "term": entry.src_pattern,
            "hyphenate_suffix": bool(entry.hyphenate_suffix),
        }
        if entry.article:
            hint["article"] = entry.article
        dnt.append(hint)

    false_friends: list[dict[str, Any]] = []
    for entry in knowledge_base.false_friends:
        if entry.domain not in domains:
            continue
        span = _find_english_term_span(src_text, entry.source_term)
        if span is None or not _context_matches(src_lower, entry.context_keywords, term_span=span):
            continue
        false_friends.append(
            {"term": entry.source_term, "avoid": entry.forbidden_hu, "use": entry.preferred_hu}
        )

    domain_rules: list[dict[str, Any]] = []
    for entry in knowledge_base.domain_rules:
        if entry.domain not in domains:
            continue
        span = _find_english_term_span(src_text, entry.source_term)
        if span is None or not _context_matches(src_lower, entry.context_keywords, term_span=span):
            continue
        domain_rules.append({
            "term": entry.source_term,
            "use": entry.preferred_hu,
            **({"context_keywords": list(entry.context_keywords)} if entry.context_keywords else {}),
        })

    variant_map: dict[str, tuple[str, list[str]]] = {}
    for entry in knowledge_base.accepted_variants:
        if entry.domain not in domains:
            continue
        if _find_english_term_span(src_text, entry.source_term) is None:
            continue
        key = entry.source_term.casefold()
        term_label, allowed = variant_map.setdefault(key, (entry.source_term, []))
        if entry.variant_hu not in allowed:
            allowed.append(entry.variant_hu)
    accepted_variants = [
        {"term": term_label, "allow": allowed}
        for term_label, allowed in variant_map.values()
    ]

    triggered_style: list[dict[str, Any]] = []
    global_style: list[dict[str, Any]] = []
    for entry in knowledge_base.style_rules:
        if entry.domain not in domains:
            continue
        item: dict[str, Any] = {
            "trigger": entry.trigger_pattern,
            "avoid": entry.bad_pattern,
            "prefer": entry.preferred_pattern,
            **({"is_regex": True} if entry.is_regex else {}),
        }
        if entry.trigger_pattern:
            if _find_exact_phrase_span(src_text, entry.trigger_pattern) is not None:
                triggered_style.append(item)
        else:
            global_style.append(item)
    return {
        "dnt": dnt,
        "false_friends": false_friends,
        "domain_rules": domain_rules,
        "accepted_variants": accepted_variants,
        "style_rules": (triggered_style + global_style)[:5],
    }


__all__ = [
    "DEFAULT_KB_DIR",
    "kb_dir",
    "load_knowledge_base",
    "segment_rule_hints",
    "terminology_hints",
    "terminology_input_files",
]
