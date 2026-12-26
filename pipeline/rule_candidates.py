"""Rule candidate lifecycle: staging, auto-promotion, and TSV promotion."""
# ruff: noqa: E501, E701, E702
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.concurrency import locked_path
from core.io_utils import (
    canonical_json_hash,
    read_json,
    read_tsv_rows,
    write_json,
    write_tsv_rows,
)
from pipeline.knowledge_home import ensure_kb_home, resolve_kb_home
from pipeline.rule_distiller import (
    HITL_ONLY_RULE_TYPES,
    SOURCE_AUTO_ESCALATION,
    SOURCE_HITL,
    SOURCE_HUMAN_EDIT,
    RuleProposal,
    _clean_article,
    _coerce_bool,
    _coerce_keywords,
    _is_valid_style_regex,
)

_HITL_SOURCES = frozenset({SOURCE_HUMAN_EDIT, SOURCE_HITL})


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
    return [
        {col: _clean_cell(row.get(col)) for col in columns}
        for row in read_tsv_rows(path, columns)
    ]


def _write_tsv_rows(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    write_tsv_rows(
        path,
        columns,
        [[_clean_cell(row.get(col)) for col in columns] for row in rows],
    )


def _row_key(row: Mapping[str, str], key_cols: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(row[col].casefold() for col in key_cols)

def _apply_row_updates(row: dict[str, str], entry: dict[str, str],
                       update_fields: tuple[str, ...], optional_update_fields: tuple[str, ...]) -> None:
    for col in update_fields:
        row[col] = entry[col]
    for col in optional_update_fields:
        if entry[col]:
            row[col] = entry[col]

def _promote_tsv_entry(  # noqa: PLR0913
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
    target_key = _row_key(entry, key_cols)
    with locked_path(path):
        rows = _read_tsv_rows(path, cols)
        existing = next((row for row in rows if _row_key(row, key_cols) == target_key), None)
        can_update = allow_update and bool(update_fields or optional_update_fields)
        if existing is None:
            rows.append({col: _clean_cell(entry.get(col)) for col in cols})
            action = "added"
        elif can_update:
            _apply_row_updates(existing, entry, update_fields, optional_update_fields)
            action = "updated"
        else:
            action = "exists"
        if action != "exists":
            _write_tsv_rows(path, cols, rows)
    return {"kind": kind, "action": action, "path": str(path), "entry": dict(entry)}


def _domain_overlaps(existing_dom: str, incoming_dom: str) -> bool:
    ed = existing_dom.casefold() or "general"
    id_ = incoming_dom.casefold() or "general"
    return ed in (id_, "general") or id_ == "general"

def _tsv_conflicts(term_dir: Path, filename: str, cols: tuple[str, ...],
                   checks: tuple[tuple[str, str], ...], domain: str) -> bool:
    for row in _read_tsv_rows(term_dir / filename, cols):
        matches = all(row[col].casefold() == value for col, value in checks)
        if matches and _domain_overlaps(row["domain"], domain):
            return True
    return False

def _auto_promotion_conflict(  # noqa: PLR0913, PLR0917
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
    term_checks = (
        ("dnt.tsv", _RULE_TSV_SCHEMAS["dnt"][1], (("src_pattern", src_low),), "conflicts_with_dnt"),
        ("keep_english.tsv", ("term", "allow_hungarian_inflection", "domain"), (("term", src_low),), "conflicts_with_keep_english"),
        ("false_friends.tsv", _RULE_TSV_SCHEMAS["false_friend"][1], (("source_term", src_low), ("forbidden_hu", pref_low)), "conflicts_with_false_friend"),
    )
    if rtype in {"glossary", "domain_rule"}:
        checks = term_checks
    elif rtype == "dnt":
        checks = (
            ("glossary.tsv", _RULE_TSV_SCHEMAS["glossary"][1], (("source_term", src_low),), "conflicts_with_glossary"),
            ("domain_rules.tsv", _RULE_TSV_SCHEMAS["domain_rule"][1], (("source_term", src_low),), "conflicts_with_domain_rule"),
        )
    elif rtype == "false_friend":
        checks = (
            ("glossary.tsv", _RULE_TSV_SCHEMAS["glossary"][1], (("source_term", src_low), ("canonical_hu", forb_low)), "conflicts_with_glossary"),
            ("accepted_variants.tsv", _RULE_TSV_SCHEMAS["variant"][1], (("source_term", src_low), ("variant_hu", forb_low)), "conflicts_with_variant"),
        )
    else:
        checks = ()
    for filename, cols, column_checks, code in checks:
        if _tsv_conflicts(term_dir, filename, cols, column_checks, domain):
            return code
    return None


def _glossary_spec(src_term: str, preferred: str, forbidden: str, domain: str, rec: Mapping[str, Any]) -> tuple:  # noqa: ARG001
    if not preferred:
        raise ValueError("source_term and canonical_hu are required.")
    return ("source_term", "domain"), {"source_term": src_term, "canonical_hu": preferred, "domain": domain}, ("canonical_hu",), ()


def _domain_rule_spec(src_term: str, preferred: str, forbidden: str, domain: str, rec: Mapping[str, Any]) -> tuple:  # noqa: ARG001
    context = ",".join(sorted(dict.fromkeys(_coerce_keywords(rec.get("context_keywords")))))
    if not (preferred and context):
        raise ValueError("domain_rule requires preferred_hu and context_keywords.")
    entry = {"domain": domain, "source_term": src_term, "preferred_hu": preferred, "context_keywords": context}
    return ("domain", "source_term", "context_keywords"), entry, ("preferred_hu",), ()


def _variant_spec(src_term: str, preferred: str, forbidden: str, domain: str, rec: Mapping[str, Any]) -> tuple:  # noqa: ARG001
    if not preferred:
        raise ValueError("variant requires preferred_hu.")
    return ("source_term", "variant_hu", "domain"), {"source_term": src_term, "variant_hu": preferred, "domain": domain}, (), ()


def _false_friend_spec(src_term: str, preferred: str, forbidden: str, domain: str, rec: Mapping[str, Any]) -> tuple:
    context = ",".join(_coerce_keywords(rec.get("context_keywords")))
    entry = {"source_term": src_term, "forbidden_hu": forbidden, "preferred_hu": preferred, "context_keywords": context, "domain": domain}
    return ("source_term", "forbidden_hu", "domain"), entry, ("preferred_hu",), ("context_keywords",)


def _dnt_spec(src_term: str, preferred: str, forbidden: str, domain: str, rec: Mapping[str, Any]) -> tuple:  # noqa: ARG001
    entry = {"src_pattern": src_term, "hyphenate_suffix": "1" if rec.get("hyphenate_suffix") else "0",
             "article": _clean_article(rec.get("article")), "domain": domain}
    return ("src_pattern", "domain"), entry, ("hyphenate_suffix",), ("article",)


def _style_spec(src_term: str, preferred: str, forbidden: str, domain: str, rec: Mapping[str, Any]) -> tuple:
    if not (forbidden and preferred):
        raise ValueError("style rule requires forbidden_hu and preferred_hu.")
    is_regex = _coerce_bool(rec.get("is_regex", False))
    if is_regex and not _is_valid_style_regex(forbidden):
        raise ValueError(f"Invalid style regex pattern: {forbidden!r}")
    entry = {"trigger_pattern": src_term, "bad_pattern": forbidden, "preferred_pattern": preferred, "is_regex": "1" if is_regex else "0", "domain": domain}
    return ("trigger_pattern", "bad_pattern", "domain"), entry, ("preferred_pattern", "is_regex"), ()


_RULE_SPEC_BUILDERS = {
    "glossary": _glossary_spec,
    "domain_rule": _domain_rule_spec,
    "variant": _variant_spec,
    "false_friend": _false_friend_spec,
    "dnt": _dnt_spec,
    "style": _style_spec,
}


def _rule_tsv_spec(rtype: str, src_term: str, preferred: str, forbidden: str, domain: str,  # noqa: PLR0913, PLR0917
                   rec: Mapping[str, Any]) -> tuple[tuple[str, ...], dict[str, str], tuple[str, ...], tuple[str, ...]]:
    builder = _RULE_SPEC_BUILDERS.get(rtype)
    if builder is None:
        raise ValueError(f"Unsupported candidate rule type: {rtype!r}")
    return builder(src_term, preferred, forbidden, domain, rec)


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
    effective_source = _normalize_rule_source(source if source is not None else rec.get("source"))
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
                "kind": rtype, "action": "conflict", "conflict": conflict,
                "path": str(term_dir / _RULE_TSV_SCHEMAS[rtype][0]) if rtype in _RULE_TSV_SCHEMAS else "",
                "entry": dict(rec),
            }
    key_cols, entry, update_fields, optional_fields = _rule_tsv_spec(
        rtype, src_term, preferred, forbidden, domain, rec,
    )
    return _promote_tsv_entry(
        term_dir, rtype, key_cols, entry,
        update_fields=update_fields,
        optional_update_fields=optional_fields,
        allow_update=allow_update,
    )


def _load_json_map(path: Path) -> dict[str, dict[str, Any]]:  # noqa: PLR0911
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


def _save_json_map(path: Path, data: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, data, compact=False)


def list_rule_candidates(kb_dir: Path | str | None = None) -> list[dict[str, Any]]:
    home, _ = _kb_paths(kb_dir)
    path = home / "rule_candidates.json"
    with locked_path(path):
        candidates = _load_json_map(path)
    return [
        candidates[key]
        for key in sorted(candidates)
        if str(candidates[key].get("status") or "candidate") not in {"active", "needs_demotion"}
        and bool(candidates[key].get("rule_type"))
    ]


def _merged_candidate(  # noqa: PLR0913, PLR0917
    entry: dict[str, Any] | None,
    fields: dict[str, Any],
    incoming_source: str,
    seg_hash: str,
) -> dict[str, Any]:
    if entry is None:
        return {
            **fields,
            "source": incoming_source,
            "status": "candidate",
            "seen_segment_hashes": [seg_hash],
            "confirm_count": 1,
            "override_count": 0,
        }
    seen = list(entry.get("seen_segment_hashes") or [])
    if seg_hash not in seen:
        seen.append(seg_hash)
    return {
        **entry,
        **fields,
        "source": _merge_rule_source(entry.get("source"), incoming_source),
        "seen_segment_hashes": seen,
        "confirm_count": len(seen),
    }


def _apply_promotion(  # noqa: PLR0911, PLR0913, PLR0917
    entry: dict[str, Any],
    key: str,
    home: Path,
    term_dir: Path,
    candidates: dict[str, dict[str, Any]],
    promoted: list[dict[str, Any]],
    staged: list[dict[str, Any]],
) -> None:
    promotion = promote_rule_record(entry, kb_dir=home, terminology_dir=term_dir)
    action = promotion.get("action")
    if action == "conflict":
        entry["status"] = "conflict"
        entry["conflict"] = str(promotion.get("conflict") or "cross_table_conflict")
        entry["hitl_required"] = True
        candidates[key] = entry
        staged.append(entry)
        return
    if action != "exists":
        entry["status"] = "active"
        entry.pop("conflict", None)
        promoted.append(entry)
    candidates.pop(key, None)


def record_candidate_rules(  # noqa: PLR0913, PLR0917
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
    incoming_hitl = _is_hitl_source(incoming_source)
    promoted: list[dict[str, Any]] = []
    staged: list[dict[str, Any]] = []
    candidates_path = home / "rule_candidates.json"
    with locked_path(candidates_path):
        candidates = _load_json_map(candidates_path)
        for prop in proposals:
            key = prop.rule_key()
            entry = _merged_candidate(candidates.get(key), prop.to_dict(), incoming_source, seg_hash)
            hitl_only = entry.get("rule_type") in HITL_ONLY_RULE_TYPES
            can_auto_promote = not hitl_only or incoming_hitl
            if int(entry.get("confirm_count") or 0) >= threshold and can_auto_promote:
                _apply_promotion(entry, key, home, term_dir, candidates, promoted, staged)
                continue
            if hitl_only and not incoming_hitl:
                entry["hitl_required"] = True
            candidates[key] = entry
            staged.append(entry)
        _save_json_map(candidates_path, candidates)
    return {"promoted": promoted, "staged": staged}


def approve_rule_candidate(
    kb_dir: Path | str | None,
    rule_key: str,
    *,
    terminology_dir: Path | str | None = None,
) -> bool:
    home, term_dir = _kb_paths(kb_dir, terminology_dir)
    path = home / "rule_candidates.json"
    with locked_path(path):
        candidates = _load_json_map(path)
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
        _save_json_map(path, candidates)
    return True


def reject_rule_candidate(kb_dir: Path | str | None, rule_key: str) -> bool:
    home, _ = _kb_paths(kb_dir)
    path = home / "rule_candidates.json"
    with locked_path(path):
        candidates = _load_json_map(path)
        if str(rule_key) not in candidates:
            return False
        candidates.pop(str(rule_key), None)
        _save_json_map(path, candidates)
    return True


__all__ = [
    "approve_rule_candidate",
    "list_rule_candidates",
    "promote_rule_record",
    "record_candidate_rules",
    "reject_rule_candidate",
]
