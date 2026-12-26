"""Stateless rule distillation: masking, diff spans, proposal parsing, and LLM extraction."""
from __future__ import annotations

import difflib
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.execution import invoke_tracked_mapping
from core.io_utils import canonical_json_hash
from pipeline.pre_translation import extract_protected_tokens

VALID_RULE_TYPES = frozenset(
    {"glossary", "domain_rule", "false_friend", "variant", "dnt", "style"}
)

HITL_ONLY_RULE_TYPES = frozenset({"variant"})

_VALID_ARTICLES = frozenset({"a", "az"})

SOURCE_HUMAN_EDIT = "human_edit"

SOURCE_HITL = "hitl"

SOURCE_AUTO_ESCALATION = "auto_escalation"

_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ÿĀ-ſ\-]+")

_DIFF_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ÿĀ-ſ\-]+|[^\w\s]")

_IGNORED_PUNCTUATION = frozenset(".,;:!?\"'()[]{}")

_MAX_TERM_LEN = 80

_MAX_PATTERN_LEN = 120

DISTILLER_SYSTEM_PROMPT = (
    "You are an en-hu Machine Learning terminology and style rule extractor. "
    "Given source_en, draft_hu, approved_hu, and diff_spans, extract ONLY atomic, "
    "generalizable rules of type glossary, domain_rule, false_friend, variant, dnt, or style. "
    "NEVER output full sentences or clause-level translations. "
    "Each rule uses short terms/patterns only (<=80 chars for terms, <=120 for style patterns). "
    "Use type=glossary with src_term and preferred_hu; domain_rule with src_term, preferred_hu, "
    "and context_keywords (for polysemous terms); false_friend with src_term, forbidden_hu, "
    "preferred_hu, and optional context_keywords; variant with src_term and preferred_hu "
    "(accepted synonym, HITL-only); dnt with src_term, optional hyphenate_suffix (bool), and "
    "optional article ('a' or 'az'); style with optional src_term (trigger; empty for target-only "
    "calques), forbidden_hu (bad pattern or regex), preferred_hu, and optional is_regex (bool). "
    "If the edit is a one-off contextual rephrasing rather than a reusable rule, return "
    "{\"rules\": []}. Respond with strict JSON only."
)

@dataclass(frozen=True)
class RuleProposal:
    rule_type: str
    src_term: str
    preferred_hu: str = ""
    forbidden_hu: str = ""
    context_keywords: tuple[str, ...] = ()
    hyphenate_suffix: bool = False
    article: str = ""
    is_regex: bool = False
    rationale: str = ""
    domain: str = "ml"
    confidence: float = 0.0

    def rule_key(self) -> str:
        """Deterministic identity hash for deduplication (contains zero sentence text)."""
        payload: dict[str, Any] = {
            "rule_type": self.rule_type,
            "src_term": self.src_term.casefold().strip(),
            "preferred_hu": self.preferred_hu.casefold().strip(),
            "forbidden_hu": self.forbidden_hu.casefold().strip(),
            "domain": self.domain.casefold().strip(),
        }
        if self.rule_type == "domain_rule":
            payload["context_keywords"] = sorted(
                {keyword.casefold().strip() for keyword in self.context_keywords if keyword.strip()}
            )
        elif self.rule_type == "dnt":
            payload["article"] = self.article.casefold().strip()
            payload["hyphenate_suffix"] = bool(self.hyphenate_suffix)
        elif self.rule_type == "style":
            payload["is_regex"] = bool(self.is_regex)
        return canonical_json_hash(payload)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_key": self.rule_key(),
            "rule_type": self.rule_type,
            "src_term": self.src_term,
            "preferred_hu": self.preferred_hu,
            "forbidden_hu": self.forbidden_hu,
            "context_keywords": list(self.context_keywords),
            "hyphenate_suffix": self.hyphenate_suffix,
            "article": self.article,
            "is_regex": self.is_regex,
            "rationale": self.rationale,
            "domain": self.domain,
            "confidence": round(self.confidence, 4),
        }

def mask_protected_tokens(text: str) -> str:
    """Replace LaTeX, code, URLs, and citations with opaque placeholders."""
    masked = str(text or "")
    tokens = sorted(
        extract_protected_tokens(masked),
        key=lambda token: len(str(token.get("token") or "")),
        reverse=True,
    )
    for idx, item in enumerate(tokens):
        tok = str(item.get("token") or "")
        if tok and tok in masked:
            masked = masked.replace(tok, f"⟪TOK_{idx}⟫")
    return masked

def _hungarian_stems(text: str) -> list[str]:
    from quality.morphology import strip_hungarian_suffixes

    words = _WORD_RE.findall(str(text or "").casefold())
    return [strip_hungarian_suffixes(word) for word in words if not word.startswith("tok_")]

def compute_diff_spans(draft_hu: str, approved_hu: str) -> list[dict[str, str]]:
    """Return minimal changed word/operator spans between masked draft and approved Hungarian."""
    draft_words = _DIFF_TOKEN_RE.findall(str(draft_hu or ""))
    approved_words = _DIFF_TOKEN_RE.findall(str(approved_hu or ""))
    matcher = difflib.SequenceMatcher(None, draft_words, approved_words, autojunk=False)
    spans: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        spans.append({
            "op": tag,
            "draft": " ".join(draft_words[i1:i2]),
            "approved": " ".join(approved_words[j1:j2]),
        })
    return spans

def _substantive_symbols(text: str) -> list[str]:
    return [
        token
        for token in _DIFF_TOKEN_RE.findall(str(text or ""))
        if not _WORD_RE.fullmatch(token) and token not in _IGNORED_PUNCTUATION
    ]

def has_lexical_change(draft_hu: str, approved_hu: str) -> bool:
    """Short-circuit punctuation-only or pure-inflection edits while keeping operator changes."""
    if _hungarian_stems(draft_hu) != _hungarian_stems(approved_hu):
        return True
    return _substantive_symbols(draft_hu) != _substantive_symbols(approved_hu)

def _clean_short(value: Any, max_len: int) -> str:
    text = " ".join(str(value or "").split()).strip()
    return text if 0 < len(text) <= max_len else ""

def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    return str(value or "").strip().casefold() in {"1", "true", "yes", "on"}

def _coerce_keywords(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        parts: Iterable[Any] = raw.split(",")
    elif isinstance(raw, (list, tuple)):
        parts = raw
    else:
        parts = ()
    keywords = tuple(
        keyword for keyword in (_clean_short(item, 32).casefold() for item in parts) if keyword
    )
    return keywords[:6]

def _clean_article(value: Any) -> str:
    norm = str(value or "").strip().casefold()
    return norm if norm in _VALID_ARTICLES else ""

def _is_valid_style_regex(pattern: str) -> bool:
    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error:
        return False
    return compiled.search("") is None

def _coerce_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(confidence):
        return 0.0
    return max(0.0, min(1.0, confidence))

def parse_rule_proposals(raw: Any, *, domain: str = "ml") -> tuple[RuleProposal, ...]:
    """Fail-closed parser: rejects malformed JSON or sentence-length payloads."""
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return ()
    elif isinstance(raw, Mapping):
        data = dict(raw)
        if "rules" not in data and isinstance(data.get("text"), str):
            return parse_rule_proposals(data["text"], domain=domain)
    else:
        return ()
    if not isinstance(data, Mapping):
        return ()

    items = data.get("rules")
    if not isinstance(items, list):
        return ()

    proposals: list[RuleProposal] = []
    seen_keys: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            continue
        rtype = str(item.get("type") or item.get("rule_type") or "").strip().casefold()
        if rtype not in VALID_RULE_TYPES:
            continue
        limit = _MAX_PATTERN_LEN if rtype == "style" else _MAX_TERM_LEN
        src_term = _clean_short(item.get("src_term"), limit)
        if rtype != "style" and not src_term:
            continue
        preferred_hu = _clean_short(item.get("preferred_hu"), limit)
        forbidden_hu = _clean_short(item.get("forbidden_hu"), limit)
        context_keywords = _coerce_keywords(item.get("context_keywords"))
        article = _clean_article(item.get("article")) if rtype == "dnt" else ""
        is_regex = _coerce_bool(item.get("is_regex", False)) if rtype == "style" else False

        if rtype in {"glossary", "variant"} and not preferred_hu:
            continue
        if rtype == "domain_rule" and not (preferred_hu and context_keywords):
            continue
        if rtype == "false_friend" and not (preferred_hu and forbidden_hu):
            continue
        if rtype == "style":
            if not (preferred_hu and forbidden_hu):
                continue
            if is_regex and not _is_valid_style_regex(forbidden_hu):
                continue

        prop = RuleProposal(
            rule_type=rtype,
            src_term=src_term,
            preferred_hu=preferred_hu,
            forbidden_hu=forbidden_hu,
            context_keywords=context_keywords,
            hyphenate_suffix=_coerce_bool(item.get("hyphenate_suffix", False)),
            article=article,
            is_regex=is_regex,
            rationale=_clean_short(item.get("rationale"), 160),
            domain=str(item.get("domain") or domain).strip() or domain,
            confidence=_coerce_confidence(item.get("confidence", 0.8)),
        )
        key = prop.rule_key()
        if key not in seen_keys:
            seen_keys.add(key)
            proposals.append(prop)
    return tuple(proposals)

def distill_rules(
    source_en: str,
    draft_hu: str,
    approved_hu: str,
    *,
    distiller_fn: Callable[[dict[str, Any]], Any] | None,
    project: Path | None = None,
    config: Mapping[str, Any] | None = None,
    domain: str = "ml",
) -> tuple[RuleProposal, ...]:
    """Distill atomic rules from a transient edit triplet and discard the texts."""
    if not callable(distiller_fn):
        return ()
    masked_src = mask_protected_tokens(source_en)
    masked_draft = mask_protected_tokens(draft_hu)
    masked_approved = mask_protected_tokens(approved_hu)
    if masked_draft.strip() == masked_approved.strip():
        return ()
    if not has_lexical_change(masked_draft, masked_approved):
        return ()

    payload = {
        "system": DISTILLER_SYSTEM_PROMPT,
        "domain": domain,
        "source_en": masked_src,
        "draft_hu": masked_draft,
        "approved_hu": masked_approved,
        "diff_spans": compute_diff_spans(masked_draft, masked_approved),
    }
    if project is not None and config is not None:
        def _call_distiller(request_payload: Mapping[str, Any]) -> Mapping[str, Any]:
            result = distiller_fn(dict(request_payload))
            if isinstance(result, Mapping):
                return result
            if isinstance(result, str):
                return {"text": result, "usage": {}}
            raise TypeError("rule_distiller_invalid_result")

        raw: Any = invoke_tracked_mapping(
            _call_distiller,
            payload,
            project=project,
            phase="translate",
            config=config,
            default_provider="rule_distiller",
            default_model=str(config.get("llm_model") or "worker"),
        )
    else:
        raw = distiller_fn(payload)
    return parse_rule_proposals(raw, domain=domain)

__all__ = [
    "DISTILLER_SYSTEM_PROMPT",
    "HITL_ONLY_RULE_TYPES",
    "RuleProposal",
    "SOURCE_AUTO_ESCALATION",
    "SOURCE_HITL",
    "SOURCE_HUMAN_EDIT",
    "VALID_RULE_TYPES",
    "compute_diff_spans",
    "distill_rules",
    "has_lexical_change",
    "mask_protected_tokens",
    "parse_rule_proposals",
]
