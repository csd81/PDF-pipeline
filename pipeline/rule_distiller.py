"""Stateless diff-to-rule distiller for HITL MTQA (zero bitext persistence in the central KB)."""
from __future__ import annotations

import csv
import difflib
import io
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.concurrency import locked_path
from core.execution import invoke_tracked_mapping
from core.io_utils import canonical_json_hash, read_json, write_json, write_text_atomic
from pipeline.knowledge_home import (
    ensure_kb_home,
    resolve_central_terminology_dir,
    resolve_kb_home,
)
from pipeline.pre_translation import extract_protected_tokens

VALID_RULE_TYPES = frozenset(
    {"glossary", "domain_rule", "false_friend", "variant", "dnt", "style"}
)
HITL_ONLY_RULE_TYPES = frozenset({"variant"})
_VALID_ARTICLES = frozenset({"a", "az"})
SOURCE_HUMAN_EDIT = "human_edit"
SOURCE_HITL = "hitl"
SOURCE_AUTO_ESCALATION = "auto_escalation"
_HITL_SOURCES = frozenset({SOURCE_HUMAN_EDIT, SOURCE_HITL})
_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ÿĀ-ſ\-]+")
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
    """Return minimal changed word spans between masked draft and approved Hungarian."""
    draft_words = _WORD_RE.findall(str(draft_hu or ""))
    approved_words = _WORD_RE.findall(str(approved_hu or ""))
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


def has_lexical_change(draft_hu: str, approved_hu: str) -> bool:
    """Short-circuit punctuation-only or pure-inflection edits without an LLM call."""
    return _hungarian_stems(draft_hu) != _hungarian_stems(approved_hu)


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


_RULE_TSV_SCHEMAS: dict[str, tuple[str, tuple[str, ...]]] = {
    "glossary": ("glossary.tsv", ("source_term", "canonical_hu", "domain")),
    "domain_rule": (
        "domain_rules.tsv",
        ("domain", "source_term", "preferred_hu", "context_keywords"),
    ),
    "variant": ("accepted_variants.tsv", ("source_term", "variant_hu", "domain")),
    "false_friend": (
        "false_friends.tsv",
        ("source_term", "forbidden_hu", "preferred_hu", "context_keywords", "domain"),
    ),
    "dnt": ("dnt.tsv", ("src_pattern", "hyphenate_suffix", "article", "domain")),
    "style": (
        "style_rules.tsv",
        ("trigger_pattern", "bad_pattern", "preferred_pattern", "is_regex", "domain"),
    ),
}


def _clean_cell(value: Any) -> str:
    return " ".join(str(value or "").replace("\t", " ").replace("\r", " ").replace("\n", " ").split())


def _normalize_rule_source(value: Any) -> str:
    source = str(value or "").strip().casefold()
    return source or SOURCE_HITL


def _is_hitl_source(value: Any) -> bool:
    return _normalize_rule_source(value) in _HITL_SOURCES


def _merge_rule_source(existing: Any, incoming: Any) -> str:
    left = _normalize_rule_source(existing)
    right = _normalize_rule_source(incoming)
    if _is_hitl_source(left) or _is_hitl_source(right):
        return SOURCE_HITL
    return right


def _kb_paths(
    kb_dir: Path | str | None = None,
    terminology_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    if terminology_dir is not None:
        term_dir = Path(terminology_dir).expanduser().resolve()
        home = Path(kb_dir).expanduser().resolve() if kb_dir is not None else term_dir.parent
    else:
        home = ensure_kb_home(kb_dir) if kb_dir is not None else ensure_kb_home(resolve_kb_home())
        term_dir = home / "terminology"
    home.mkdir(parents=True, exist_ok=True)
    term_dir.mkdir(parents=True, exist_ok=True)
    return home, term_dir


def _read_tsv_rows(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows: list[dict[str, str]] = []
        for raw in reader:
            row = {col: _clean_cell(raw.get(col)) for col in columns}
            if any(row.values()):
                rows.append(row)
        return rows


def _write_tsv_rows(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_clean_cell(row.get(col)) for col in columns])
    write_text_atomic(path, buf.getvalue())


def _promote_tsv_entry(
    term_dir: Path,
    kind: str,
    key_cols: tuple[str, ...],
    entry: dict[str, str],
    *,
    update_fields: tuple[str, ...] = (),
    optional_update_fields: tuple[str, ...] = (),
    allow_update: bool = True,
) -> dict[str, Any]:
    filename, cols = _RULE_TSV_SCHEMAS[kind]
    path = term_dir / filename
    target_key = tuple(entry[col].casefold() for col in key_cols)
    action = "added"
    with locked_path(path):
        rows = _read_tsv_rows(path, cols)
        for row in rows:
            if tuple(row[col].casefold() for col in key_cols) == target_key:
                if allow_update and (update_fields or optional_update_fields):
                    for col in update_fields:
                        row[col] = entry[col]
                    for col in optional_update_fields:
                        if entry[col]:
                            row[col] = entry[col]
                    action = "updated"
                else:
                    action = "exists"
                break
        if action == "added":
            rows.append({col: _clean_cell(entry.get(col)) for col in cols})
        if action != "exists":
            _write_tsv_rows(path, cols, rows)
    return {"kind": kind, "action": action, "path": str(path), "entry": dict(entry)}


def _domain_overlaps(existing_dom: str, incoming_dom: str) -> bool:
    ed = existing_dom.casefold() or "general"
    id_ = incoming_dom.casefold() or "general"
    return ed == id_ or ed == "general" or id_ == "general"


def _auto_promotion_conflict(
    term_dir: Path,
    rtype: str,
    domain: str,
    src_term: str,
    preferred: str,
    forbidden: str,
) -> str | None:
    """Detect cross-table contradictions before auto-promoting an escalated rule."""
    src_low = src_term.casefold()
    pref_low = preferred.casefold()
    forb_low = forbidden.casefold()
    if rtype in {"glossary", "domain_rule"}:
        for row in _read_tsv_rows(term_dir / "dnt.tsv", _RULE_TSV_SCHEMAS["dnt"][1]):
            if row["src_pattern"].casefold() == src_low and _domain_overlaps(row["domain"], domain):
                return "conflicts_with_dnt"
        for row in _read_tsv_rows(
            term_dir / "keep_english.tsv",
            ("term", "allow_hungarian_inflection", "domain"),
        ):
            if row["term"].casefold() == src_low and _domain_overlaps(row["domain"], domain):
                return "conflicts_with_keep_english"
        for row in _read_tsv_rows(term_dir / "false_friends.tsv", _RULE_TSV_SCHEMAS["false_friend"][1]):
            if (
                row["source_term"].casefold() == src_low
                and row["forbidden_hu"].casefold() == pref_low
                and _domain_overlaps(row["domain"], domain)
            ):
                return "conflicts_with_false_friend"
    elif rtype == "dnt":
        for row in _read_tsv_rows(term_dir / "glossary.tsv", _RULE_TSV_SCHEMAS["glossary"][1]):
            if row["source_term"].casefold() == src_low and _domain_overlaps(row["domain"], domain):
                return "conflicts_with_glossary"
        for row in _read_tsv_rows(term_dir / "domain_rules.tsv", _RULE_TSV_SCHEMAS["domain_rule"][1]):
            if row["source_term"].casefold() == src_low and _domain_overlaps(row["domain"], domain):
                return "conflicts_with_domain_rule"
    elif rtype == "false_friend":
        for row in _read_tsv_rows(term_dir / "glossary.tsv", _RULE_TSV_SCHEMAS["glossary"][1]):
            if (
                row["source_term"].casefold() == src_low
                and row["canonical_hu"].casefold() == forb_low
                and _domain_overlaps(row["domain"], domain)
            ):
                return "conflicts_with_glossary"
        for row in _read_tsv_rows(term_dir / "accepted_variants.tsv", _RULE_TSV_SCHEMAS["variant"][1]):
            if (
                row["source_term"].casefold() == src_low
                and row["variant_hu"].casefold() == forb_low
                and _domain_overlaps(row["domain"], domain)
            ):
                return "conflicts_with_variant"
    return None


def promote_rule_record(
    rec: Mapping[str, Any],
    *,
    kb_dir: Path | str | None = None,
    terminology_dir: Path | str | None = None,
    allow_update: bool | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Promote one normalized rule record into the active terminology TSV tables.

    Auto-escalation rules are strictly add-only so machine-learned rules can never
    overwrite an existing human/curated entry with the same key.
    """
    _, term_dir = _kb_paths(kb_dir, terminology_dir)
    effective_source = _normalize_rule_source(
        source if source is not None else rec.get("source")
    )
    if allow_update is None:
        allow_update = effective_source != SOURCE_AUTO_ESCALATION
    rtype = str(rec.get("rule_type") or "").strip().casefold()
    domain = _clean_cell(rec.get("domain")) or "ml"
    src_term = _clean_cell(rec.get("src_term"))
    preferred = _clean_cell(rec.get("preferred_hu"))
    forbidden = _clean_cell(rec.get("forbidden_hu"))
    if rtype != "style" and not src_term:
        raise ValueError("Candidate rule is missing src_term.")
    if not allow_update:
        conflict = _auto_promotion_conflict(term_dir, rtype, domain, src_term, preferred, forbidden)
        if conflict is not None:
            return {
                "kind": rtype,
                "action": "conflict",
                "conflict": conflict,
                "path": (
                    str(term_dir / _RULE_TSV_SCHEMAS[rtype][0])
                    if rtype in _RULE_TSV_SCHEMAS else ""
                ),
                "entry": dict(rec),
            }
    if rtype == "glossary":
        return _promote_tsv_entry(
            term_dir, "glossary", ("source_term", "domain"),
            {"source_term": src_term, "canonical_hu": preferred, "domain": domain},
            update_fields=("canonical_hu",),
            allow_update=allow_update,
        )
    if rtype == "domain_rule":
        keywords = sorted(dict.fromkeys(_coerce_keywords(rec.get("context_keywords"))))
        context = ",".join(keywords)
        if not (preferred and context):
            raise ValueError("domain_rule requires preferred_hu and context_keywords.")
        return _promote_tsv_entry(
            term_dir, "domain_rule", ("domain", "source_term", "context_keywords"),
            {
                "domain": domain, "source_term": src_term,
                "preferred_hu": preferred, "context_keywords": context,
            },
            update_fields=("preferred_hu",),
            allow_update=allow_update,
        )
    if rtype == "variant":
        if not preferred:
            raise ValueError("variant requires preferred_hu.")
        return _promote_tsv_entry(
            term_dir, "variant", ("source_term", "variant_hu", "domain"),
            {"source_term": src_term, "variant_hu": preferred, "domain": domain},
            allow_update=allow_update,
        )
    if rtype == "false_friend":
        context = ",".join(_coerce_keywords(rec.get("context_keywords")))
        return _promote_tsv_entry(
            term_dir, "false_friend", ("source_term", "forbidden_hu", "domain"),
            {
                "source_term": src_term, "forbidden_hu": forbidden,
                "preferred_hu": preferred, "context_keywords": context, "domain": domain,
            },
            update_fields=("preferred_hu",), optional_update_fields=("context_keywords",),
            allow_update=allow_update,
        )
    if rtype == "dnt":
        return _promote_tsv_entry(
            term_dir, "dnt", ("src_pattern", "domain"),
            {
                "src_pattern": src_term,
                "hyphenate_suffix": "1" if rec.get("hyphenate_suffix") else "0",
                "article": _clean_article(rec.get("article")),
                "domain": domain,
            },
            update_fields=("hyphenate_suffix",),
            optional_update_fields=("article",),
            allow_update=allow_update,
        )
    if rtype == "style":
        if not (forbidden and preferred):
            raise ValueError("style rule requires forbidden_hu and preferred_hu.")
        is_regex = _coerce_bool(rec.get("is_regex", False))
        if is_regex and not _is_valid_style_regex(forbidden):
            raise ValueError(f"Invalid style regex pattern: {forbidden!r}")
        return _promote_tsv_entry(
            term_dir, "style", ("trigger_pattern", "bad_pattern", "domain"),
            {
                "trigger_pattern": src_term, "bad_pattern": forbidden,
                "preferred_pattern": preferred,
                "is_regex": "1" if is_regex else "0",
                "domain": domain,
            },
            update_fields=("preferred_pattern", "is_regex"),
            allow_update=allow_update,
        )
    raise ValueError(f"Unsupported candidate rule type: {rtype!r}")


def _load_rule_candidates(home: Path) -> dict[str, dict[str, Any]]:
    path = home / "rule_candidates.json"
    if not path.is_file():
        return {}
    try:
        data = read_json(path)
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key): dict(value)
        for key, value in data.items()
        if isinstance(key, str) and isinstance(value, dict)
    }


def _save_rule_candidates(home: Path, candidates: dict[str, dict[str, Any]]) -> None:
    home.mkdir(parents=True, exist_ok=True)
    write_json(home / "rule_candidates.json", candidates, compact=False)


def _load_rule_overrides(home: Path) -> dict[str, dict[str, Any]]:
    path = home / "rule_overrides.json"
    if not path.is_file():
        return {}
    try:
        data = read_json(path)
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key): dict(value)
        for key, value in data.items()
        if isinstance(key, str) and isinstance(value, dict)
    }


def _save_rule_overrides(home: Path, overrides: dict[str, dict[str, Any]]) -> None:
    home.mkdir(parents=True, exist_ok=True)
    write_json(home / "rule_overrides.json", overrides, compact=False)


def list_rule_candidates(kb_dir: Path | str | None = None) -> list[dict[str, Any]]:
    home, _ = _kb_paths(kb_dir)
    with locked_path(home / "rule_candidates.json"):
        candidates = _load_rule_candidates(home)
    return [
        candidates[key]
        for key in sorted(candidates)
        if str(candidates[key].get("status") or "candidate") not in {"active", "needs_demotion"}
        and bool(candidates[key].get("rule_type"))
    ]


def list_rule_overrides(kb_dir: Path | str | None = None) -> list[dict[str, Any]]:
    home, _ = _kb_paths(kb_dir)
    with locked_path(home / "rule_overrides.json"):
        overrides = _load_rule_overrides(home)
    return [overrides[key] for key in sorted(overrides)]


def record_candidate_rules(
    kb_dir: Path | str | None,
    proposals: tuple[RuleProposal, ...] | list[RuleProposal],
    *,
    segment_id: str,
    project_id: str = "",
    auto_promote_threshold: int | None = None,
    terminology_dir: Path | str | None = None,
    source: str = SOURCE_HITL,
) -> dict[str, list[dict[str, Any]]]:
    """Stage distilled rules and auto-promote once seen across distinct segments."""
    home, term_dir = _kb_paths(kb_dir, terminology_dir)
    incoming_source = _normalize_rule_source(source)
    threshold = (
        max(1, int(auto_promote_threshold))
        if auto_promote_threshold is not None
        else (3 if incoming_source == SOURCE_AUTO_ESCALATION else 2)
    )
    seg_hash = canonical_json_hash({"project_id": str(project_id), "segment_id": str(segment_id)})
    promoted: list[dict[str, Any]] = []
    staged: list[dict[str, Any]] = []
    candidates_path = home / "rule_candidates.json"
    with locked_path(candidates_path):
        candidates = _load_rule_candidates(home)
        for prop in proposals:
            key = prop.rule_key()
            fields = prop.to_dict()
            entry = candidates.get(key)
            if entry is None:
                entry = {
                    **fields,
                    "source": incoming_source,
                    "status": "candidate",
                    "seen_segment_hashes": [seg_hash],
                    "confirm_count": 1,
                    "override_count": 0,
                }
            else:
                merged_source = _merge_rule_source(entry.get("source"), incoming_source)
                seen = list(entry.get("seen_segment_hashes") or [])
                if seg_hash not in seen:
                    seen.append(seg_hash)
                entry = {
                    **entry,
                    **fields,
                    "source": merged_source,
                    "seen_segment_hashes": seen,
                    "confirm_count": len(seen),
                }
            hitl_only = entry.get("rule_type") in HITL_ONLY_RULE_TYPES
            incoming_hitl = _is_hitl_source(incoming_source)
            can_auto_promote = not hitl_only or incoming_hitl
            if int(entry.get("confirm_count") or 0) >= threshold and can_auto_promote:
                promotion = promote_rule_record(entry, kb_dir=home, terminology_dir=term_dir)
                action = promotion.get("action")
                if action == "conflict":
                    entry["status"] = "conflict"
                    entry["conflict"] = str(promotion.get("conflict") or "cross_table_conflict")
                    entry["hitl_required"] = True
                    candidates[key] = entry
                    staged.append(entry)
                else:
                    if action != "exists":
                        entry["status"] = "active"
                        entry.pop("conflict", None)
                        promoted.append(entry)
                    candidates.pop(key, None)
            else:
                if hitl_only and not incoming_hitl:
                    entry["hitl_required"] = True
                candidates[key] = entry
                staged.append(entry)
        _save_rule_candidates(home, candidates)
    return {"promoted": promoted, "staged": staged}


def approve_rule_candidate(
    kb_dir: Path | str | None,
    rule_key: str,
    *,
    terminology_dir: Path | str | None = None,
) -> bool:
    home, term_dir = _kb_paths(kb_dir, terminology_dir)
    with locked_path(home / "rule_candidates.json"):
        candidates = _load_rule_candidates(home)
        entry = candidates.pop(str(rule_key), None)
        if entry is None:
            return False
        promote_rule_record(
            entry,
            kb_dir=home,
            terminology_dir=term_dir,
            allow_update=True,
            source=SOURCE_HITL,
        )
        _save_rule_candidates(home, candidates)
    return True


def reject_rule_candidate(kb_dir: Path | str | None, rule_key: str) -> bool:
    home, _ = _kb_paths(kb_dir)
    with locked_path(home / "rule_candidates.json"):
        candidates = _load_rule_candidates(home)
        if str(rule_key) not in candidates:
            return False
        candidates.pop(str(rule_key), None)
        _save_rule_candidates(home, candidates)
    return True


def record_rule_override(
    kb_dir: Path | str | None,
    rule_key: str,
    *,
    demote_threshold: int = 2,
) -> dict[str, Any]:
    home, _ = _kb_paths(kb_dir)
    key = str(rule_key)
    with locked_path(home / "rule_overrides.json"):
        overrides = _load_rule_overrides(home)
        entry = overrides.get(key) or {
            "rule_key": key,
            "status": "active",
            "override_count": 0,
        }
        entry["override_count"] = int(entry.get("override_count") or 0) + 1
        if entry["override_count"] >= max(1, int(demote_threshold)):
            entry["status"] = "needs_demotion"
        overrides[key] = entry
        _save_rule_overrides(home, overrides)
    return entry


class KnowledgeDB:
    """Thread- and process-safe TSV rule store and candidate-rule gate."""

    def __init__(
        self,
        *,
        kb_dir: Path | str | None = None,
        terminology_dir: Path | str | None = None,
        learned_jsonl: Path | str | None = None,
        knowledge_db_path: Path | str | None = None,
    ) -> None:
        cfg: dict[str, Any] = {}
        if kb_dir is not None:
            cfg["kb_dir"] = str(kb_dir)
        if terminology_dir is not None:
            cfg["terminology_dir"] = str(terminology_dir)
        if knowledge_db_path is not None:
            cfg["knowledge_db_path"] = str(knowledge_db_path)

        self.terminology_dir = resolve_central_terminology_dir(cfg)
        if kb_dir is not None:
            self.kb_dir = Path(kb_dir).expanduser().resolve()
        elif terminology_dir is not None:
            self.kb_dir = self.terminology_dir.parent
        else:
            self.kb_dir = resolve_kb_home(cfg)

    def promote_glossary(
        self, source_term: str, canonical_hu: str, *, domain: str = "ml"
    ) -> dict[str, Any]:
        src, tgt, dom = _clean_cell(source_term), _clean_cell(canonical_hu), _clean_cell(domain) or "ml"
        if not src or not tgt:
            raise ValueError("source_term and canonical_hu are required.")
        return _promote_tsv_entry(
            self.terminology_dir,
            "glossary",
            ("source_term", "domain"),
            {"source_term": src, "canonical_hu": tgt, "domain": dom},
            update_fields=("canonical_hu",),
        )

    def promote_variant(
        self, source_term: str, variant_hu: str, *, domain: str = "ml"
    ) -> dict[str, Any]:
        src, var, dom = _clean_cell(source_term), _clean_cell(variant_hu), _clean_cell(domain) or "ml"
        if not src or not var:
            raise ValueError("source_term and variant_hu are required.")
        return _promote_tsv_entry(
            self.terminology_dir,
            "variant",
            ("source_term", "variant_hu", "domain"),
            {"source_term": src, "variant_hu": var, "domain": dom},
        )

    def promote_false_friend(
        self,
        source_term: str,
        forbidden_hu: str,
        preferred_hu: str,
        *,
        context_keywords: str = "",
        domain: str = "ml",
    ) -> dict[str, Any]:
        src, forb, pref = _clean_cell(source_term), _clean_cell(forbidden_hu), _clean_cell(preferred_hu)
        ctx = ",".join(
            part
            for part in (_clean_cell(item).lower() for item in str(context_keywords or "").split(","))
            if part
        )
        dom = _clean_cell(domain) or "ml"
        if not src or not forb or not pref:
            raise ValueError("source_term, forbidden_hu, and preferred_hu are required.")
        return _promote_tsv_entry(
            self.terminology_dir,
            "false_friend",
            ("source_term", "forbidden_hu", "domain"),
            {
                "source_term": src,
                "forbidden_hu": forb,
                "preferred_hu": pref,
                "context_keywords": ctx,
                "domain": dom,
            },
            update_fields=("preferred_hu",),
            optional_update_fields=("context_keywords",),
        )

    def promote_domain_rule(
        self,
        source_term: str,
        preferred_hu: str,
        *,
        context_keywords: str = "",
        domain: str = "ml",
    ) -> dict[str, Any]:
        src, pref = _clean_cell(source_term), _clean_cell(preferred_hu)
        keywords = sorted(dict.fromkeys(_coerce_keywords(context_keywords)))
        if not (src and pref and keywords):
            raise ValueError("source_term, preferred_hu, and context_keywords are required.")
        return promote_rule_record(
            {
                "rule_type": "domain_rule",
                "src_term": src,
                "preferred_hu": pref,
                "context_keywords": keywords,
                "domain": _clean_cell(domain) or "ml",
            },
            kb_dir=self.kb_dir,
            terminology_dir=self.terminology_dir,
        )

    def promote_dnt(
        self,
        source_term: str,
        *,
        hyphenate_suffix: bool = False,
        article: str = "",
        domain: str = "ml",
    ) -> dict[str, Any]:
        src = _clean_cell(source_term)
        art = str(article or "").strip().lower()
        if not src:
            raise ValueError("source_term is required.")
        if art not in {"", "a", "az"}:
            raise ValueError("article must be 'a', 'az', or empty.")
        return promote_rule_record(
            {
                "rule_type": "dnt",
                "src_term": src,
                "hyphenate_suffix": bool(hyphenate_suffix),
                "article": art,
                "domain": _clean_cell(domain) or "ml",
            },
            kb_dir=self.kb_dir,
            terminology_dir=self.terminology_dir,
        )

    def promote_style(
        self,
        trigger_pattern: str,
        bad_pattern: str,
        preferred_pattern: str,
        *,
        is_regex: bool = False,
        domain: str = "ml",
    ) -> dict[str, Any]:
        trigger = _clean_cell(trigger_pattern)
        bad = _clean_cell(bad_pattern)
        pref = _clean_cell(preferred_pattern)
        if not (bad and pref):
            raise ValueError("bad_pattern and preferred_pattern are required.")
        return promote_rule_record(
            {
                "rule_type": "style",
                "src_term": trigger,
                "forbidden_hu": bad,
                "preferred_hu": pref,
                "is_regex": bool(is_regex),
                "domain": _clean_cell(domain) or "ml",
            },
            kb_dir=self.kb_dir,
            terminology_dir=self.terminology_dir,
        )

    def record_candidate_rules(
        self,
        proposals: tuple[RuleProposal, ...] | list[RuleProposal],
        *,
        segment_id: str,
        project_id: str = "",
        auto_promote_threshold: int | None = None,
        source: str = SOURCE_HITL,
    ) -> dict[str, list[dict[str, Any]]]:
        return record_candidate_rules(
            self.kb_dir,
            proposals,
            segment_id=segment_id,
            project_id=project_id,
            auto_promote_threshold=auto_promote_threshold,
            terminology_dir=self.terminology_dir,
            source=source,
        )

    def list_candidates(self) -> list[dict[str, Any]]:
        return list_rule_candidates(self.kb_dir)

    def list_overrides(self) -> list[dict[str, Any]]:
        return list_rule_overrides(self.kb_dir)

    def approve_candidate(self, rule_key: str) -> bool:
        return approve_rule_candidate(
            self.kb_dir, rule_key, terminology_dir=self.terminology_dir,
        )

    def reject_candidate(self, rule_key: str) -> bool:
        return reject_rule_candidate(self.kb_dir, rule_key)

    def record_rule_override(self, rule_key: str, *, demote_threshold: int = 2) -> dict[str, Any]:
        return record_rule_override(
            self.kb_dir, rule_key, demote_threshold=demote_threshold,
        )

    def stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for kind, (filename, cols) in _RULE_TSV_SCHEMAS.items():
            counts[kind] = len(_read_tsv_rows(self.terminology_dir / filename, cols))
        return {
            "terminology_dir": str(self.terminology_dir),
            "counts": counts,
            "rule_candidates": len(self.list_candidates()),
            "rule_overrides": len(self.list_overrides()),
        }


__all__ = [
    "DISTILLER_SYSTEM_PROMPT",
    "HITL_ONLY_RULE_TYPES",
    "KnowledgeDB",
    "RuleProposal",
    "SOURCE_AUTO_ESCALATION",
    "SOURCE_HITL",
    "SOURCE_HUMAN_EDIT",
    "VALID_RULE_TYPES",
    "approve_rule_candidate",
    "compute_diff_spans",
    "distill_rules",
    "has_lexical_change",
    "list_rule_candidates",
    "list_rule_overrides",
    "mask_protected_tokens",
    "parse_rule_proposals",
    "promote_rule_record",
    "record_candidate_rules",
    "record_rule_override",
    "reject_rule_candidate",
]
