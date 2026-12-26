"""Unified Knowledge Base: terminology loading, prompt hints, and edit-to-candidate gate."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pipeline.knowledge_home import (
    BUILTIN_TERMINOLOGY_DIR,
    DEFAULT_KB_HOME,
    resolve_central_terminology_dir,
    resolve_kb_home,
)
from pipeline.rule_candidates import (
    _RULE_TSV_SCHEMAS,
    _clean_cell,
    _read_tsv_rows,
    list_rule_candidates,
    promote_rule_record,
    record_candidate_rules,
)
from pipeline.rule_distiller import SOURCE_HITL, _coerce_bool, distill_rules
from quality.terminology_kb import AcceptedVariantEntry, GlossaryEntry, TerminologyKnowledgeBase

@dataclass(frozen=True)
class KBPaths:
    kb_dir: Path
    terminology_dir: Path

    @classmethod
    def resolve(
        cls,
        kb_dir: Path | str | None = None,
        terminology_dir: Path | str | None = None,
    ) -> KBPaths:
        cfg: dict[str, Any] = {}
        if kb_dir is not None:
            cfg["kb_dir"] = str(kb_dir)
        if terminology_dir is not None:
            cfg["terminology_dir"] = str(terminology_dir)
        term = resolve_central_terminology_dir(cfg)
        home = (
            Path(kb_dir).expanduser().resolve()
            if kb_dir is not None
            else (term.parent if terminology_dir is not None else resolve_kb_home(cfg))
        )
        return cls(kb_dir=home, terminology_dir=term)


def promote_from_mapping(
    payload: Mapping[str, Any],
    *,
    kb_dir: Path | str | None = None,
    terminology_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Normalize CLI/UI promotion payloads and write directly to terminology TSVs."""
    kind = str(payload.get("kind") or payload.get("promote_kind") or "glossary").strip().casefold()
    domain = _clean_cell(payload.get("domain")) or "ml"
    src = _clean_cell(
        payload.get("source_term") or payload.get("trigger_pattern") or payload.get("src_pattern")
    )
    preferred = _clean_cell(
        payload.get("preferred_hu")
        or payload.get("canonical_hu")
        or payload.get("variant_hu")
        or payload.get("preferred_pattern")
        or payload.get("target_term")
    )
    forbidden = _clean_cell(
        payload.get("forbidden_hu")
        or payload.get("bad_pattern")
        or payload.get("forbidden_term")
    )
    if kind in {"glossary", "variant"} and not (src and preferred):
        raise ValueError(f"{kind} requires source_term and target_term.")
    if kind == "false_friend" and not (src and forbidden and preferred):
        raise ValueError("false_friend requires source_term, forbidden_hu, and preferred_hu.")
    if kind == "dnt":
        if not src:
            raise ValueError("source_term is required.")
        article = str(payload.get("article") or "").strip().lower()
        if article not in {"", "a", "az"}:
            raise ValueError("article must be 'a', 'az', or empty.")
    return promote_rule_record(
        {
            "rule_type": kind,
            "src_term": src,
            "preferred_hu": preferred,
            "forbidden_hu": forbidden,
            "context_keywords": payload.get("context_keywords", ""),
            "hyphenate_suffix": _coerce_bool(payload.get("hyphenate_suffix", False)),
            "article": payload.get("article", ""),
            "is_regex": _coerce_bool(payload.get("is_regex", False)),
            "domain": domain,
        },
        kb_dir=kb_dir,
        terminology_dir=terminology_dir,
        allow_update=True,
        source=SOURCE_HITL,
    )


def kb_stats(
    kb_dir: Path | str | None = None,
    terminology_dir: Path | str | None = None,
) -> dict[str, Any]:
    paths = KBPaths.resolve(kb_dir, terminology_dir)
    counts = {
        kind: len(_read_tsv_rows(paths.terminology_dir / filename, cols))
        for kind, (filename, cols) in _RULE_TSV_SCHEMAS.items()
    }
    return {
        "terminology_dir": str(paths.terminology_dir),
        "counts": counts,
        "rule_candidates": len(list_rule_candidates(paths.kb_dir)),
    }


def kb_dir(config: Mapping[str, Any]) -> Path:
    raw_dir = config.get("terminology_dir")
    if raw_dir:
        return Path(str(raw_dir))
    if config.get("kb_dir") or os.environ.get("PIPELINE_KB_DIR", "").strip():
        return resolve_central_terminology_dir(config)
    central_term = DEFAULT_KB_HOME / "terminology"
    return central_term if central_term.is_dir() else BUILTIN_TERMINOLOGY_DIR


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


def distill_edit_to_candidates(
    kb: KBPaths,
    *,
    source_en: str,
    draft_hu: str,
    approved_hu: str,
    segment_id: str,
    project: Path | None = None,
    config: Mapping[str, Any] | None = None,
    project_id: str = "",
    domain: str = "ml",
) -> dict[str, Any]:
    """Distill an edit triplet into rule candidates and discard the sentence texts."""
    cfg = dict(config or {})
    distiller_fn = cfg.get("rule_distiller")
    empty: dict[str, Any] = {"promoted": [], "staged": [], "proposals": []}
    if not cfg.get("auto_distill_rules", True):
        return empty
    if not callable(distiller_fn):
        return empty
    src = str(source_en or "").strip()
    draft = str(draft_hu or "").strip()
    approved = str(approved_hu or "").strip()
    if not (src and draft and approved) or approved == draft:
        return empty
    proposals = distill_rules(
        source_en,
        draft_hu,
        approved_hu,
        distiller_fn=distiller_fn,
        project=project if project is not None and config is not None else None,
        config=cfg if project is not None and config is not None else None,
        domain=domain,
    )
    if not proposals:
        return empty
    raw_threshold = cfg.get("rule_promotion_threshold")
    threshold = max(1, int(raw_threshold)) if raw_threshold is not None else 2
    gate = record_candidate_rules(
        kb.kb_dir,
        proposals,
        segment_id=segment_id,
        project_id=project_id,
        auto_promote_threshold=threshold,
        terminology_dir=kb.terminology_dir,
        source="hitl",
    )
    return {
        **gate,
        "proposals": [proposal.to_dict() for proposal in proposals],
    }


__all__ = [
    "KBPaths",
    "distill_edit_to_candidates",
    "kb_dir",
    "kb_stats",
    "load_knowledge_base",
    "promote_from_mapping",
    "segment_rule_hints",
    "terminology_hints",
    "terminology_input_files",
]
