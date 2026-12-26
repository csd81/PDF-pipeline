from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from core.config import RuntimeConfig
from core.errors import BudgetExceededError
from core.execution import invoke_tracked_mapping
from core.io_utils import read_json, write_json
from core.progress import ProgressCallback, notify_progress
from core.protocols import TranslationProvider
from core.schema import flatten_table_rows, table_rows
from pipeline.decisions import decisions_file, load_decisions, review_tsv_file
from pipeline.kb import load_knowledge_base, segment_rule_hints, terminology_hints
from pipeline.pre_translation import analyze_segments
from pipeline.state import resolve_translation_path
from translate.artifacts import (
    _load_prior_target_tables,
    _load_project_bitext,
    _load_source_segments,
    _normalize_bitext_source,
)
from translate.escalation import (
    _distill_escalation_wins,
    _run_escalation_rounds,
    _write_human_review,
    _write_human_review_candidates,
)
from translate.prose_groups import translate_prose_groups as _translate_prose_groups
from translate.repair import _translate_unified_and_repair


def _mine_glossary(project: Path, config: dict[str, Any], segments: list[dict[str, Any]],
                   source_lang: str, target_lang: str, existing: dict[str, str]) -> tuple[dict[str, str], dict[str, Any]]:
    """Optionally ask the configured provider for document-specific terminology."""
    miner = config.get("glossary_miner")
    if not callable(miner):
        return {}, {"status": "not_configured", "entries": 0}
    rt = RuntimeConfig.from_mapping(config)
    max_chars = rt.glossary_mining_max_chars
    max_terms = rt.glossary_mining_max_terms
    chunks: list[str] = []
    used = 0
    for seg in segments:
        if seg.get("furniture"):
            continue
        text = str(seg.get("source_text") or "").strip()
        if not text:
            continue
        remaining = max_chars - used
        if remaining <= 0:
            break
        piece = text[:remaining]
        chunks.append(piece)
        used += len(piece) + 1
    if not chunks:
        return {}, {"status": "empty_document", "entries": 0}
    try:
        result = invoke_tracked_mapping(
            miner,
            {"source_language": source_lang, "target_language": target_lang,
             "text": "\n".join(chunks), "existing_glossary": existing,
             "max_terms": max_terms},
            project=project, phase="translate", config=config,
            default_provider="glossary_miner", default_model="glossary_miner",
        )
    except BudgetExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - optional analysis failure must not block translation
        return {}, {"status": "failed", "error": type(exc).__name__, "entries": 0}
    raw = result.get("glossary") if isinstance(result, dict) and "glossary" in result else result
    if not isinstance(raw, dict):
        return {}, {"status": "invalid_response", "entries": 0}
    document_key = "\n".join(chunks).casefold()
    mined: dict[str, str] = {}
    existing_keys = {str(key).strip().casefold() for key in existing}
    for term, translation in raw.items():
        if len(mined) >= max_terms:
            break
        if not isinstance(term, str) or not isinstance(translation, str):
            continue
        source_term = " ".join(term.split())
        target_term = " ".join(translation.split())
        if not source_term or not target_term or len(source_term) > 120 or len(target_term) > 200:
            continue
        if source_term.casefold() in existing_keys or source_term.casefold() not in document_key:
            continue
        mined[source_term] = target_term
        existing_keys.add(source_term.casefold())
    return mined, {"status": "completed", "entries": len(mined)}


def _distill_reviewed_tsv_rules(project: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Distill generalized rules from human-edited rows in review_tsv_path (zero bitext stored)."""
    if not config.get("auto_distill_rules", True):
        return {"status": "disabled", "promoted": 0, "staged": 0}
    distiller_fn = config.get("rule_distiller")
    if not callable(distiller_fn):
        return {"status": "not_configured", "promoted": 0, "staged": 0}

    from pipeline.kb import KBPaths, distill_edit_to_candidates

    tsv_path = review_tsv_file(project, config)
    if tsv_path is None or not tsv_path.is_file():
        return {"status": "no_review_tsv", "promoted": 0, "staged": 0}

    kb = KBPaths.resolve(
        kb_dir=config.get("kb_dir"),
        terminology_dir=config.get("terminology_dir"),
    )
    domain = str(config.get("terminology_domain") or config.get("domain") or "ml")
    promoted = 0
    staged = 0
    with tsv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            source = str(row.get("source_text") or "")
            draft = str(row.get("target_text") or "")
            approved = str(row.get("proposed_target_text") or "")
            if (
                not (source.strip() and draft.strip() and approved.strip())
                or approved.strip() == draft.strip()
            ):
                continue
            alignment_id = str(row.get("alignment_id") or row.get("source_object_ids") or "")
            gate = distill_edit_to_candidates(
                kb,
                source_en=source,
                draft_hu=draft,
                approved_hu=approved,
                segment_id=alignment_id,
                project=project,
                config=config,
                project_id=project.name,
                domain=domain,
            )
            promoted += len(gate.get("promoted") or [])
            staged += len(gate.get("staged") or [])
    return {"status": "completed", "promoted": promoted, "staged": staged}


def _prepare_context(project: Path, config: dict[str, Any], rich: dict[str, Any]) -> dict[str, Any]:
    decisions = load_decisions(project, config)
    rt = RuntimeConfig.from_mapping(config)
    source_lang = rt.source_language
    target_lang = rt.target_language
    kb_hints = terminology_hints(config)
    config_glossary = dict(config.get("glossary") or {})
    mined_glossary, mining_info = _mine_glossary(
        project, config, rich["segments"], source_lang, target_lang,
        {**kb_hints, **config_glossary},
    )
    glossary = {**mined_glossary, **kb_hints, **config_glossary}
    style_cfg = dict(config.get("style") or {}) if isinstance(config.get("style"), dict) else {}
    for key in ("register", "domain", "audience", "subject", "genre", "tone"):
        if config.get(key) is not None:
            style_cfg[key] = config[key]
    pre_analysis = analyze_segments(
        rich["segments"], glossary=glossary, source_language=source_lang,
        target_language=target_lang, style=style_cfg,
    )
    pre_analysis["mined_glossary"] = mined_glossary
    pre_analysis["glossary_mining"] = mining_info
    return {
        "decisions": decisions, "source_lang": source_lang, "target_lang": target_lang,
        "config_glossary": config_glossary, "mined_glossary": mined_glossary,
        "mining_info": mining_info, "glossary": glossary, "pre_analysis": pre_analysis,
    }


_HU_STOPWORDS = frozenset({
    "az", "és", "hogy", "nem", "egy", "van", "vannak", "ez", "ezen", "által",
    "szerint", "mint", "még", "csak", "lehet", "kell", "tartalmaz", "különböző",
    "gyógyszerészeti", "adatbázis", "képi", "vizsgálom", "során", "dolgozat",
})


def _looks_like_target_language(text: str, target_lang: str) -> bool:
    if target_lang != "hu":
        return False
    raw = str(text or "")
    words = re.findall(r"[^\W\d_]+", raw.casefold())
    if len(words) < 3:
        return False
    hits = sum(1 for word in words if word in _HU_STOPWORDS)
    if hits >= 2 and hits / len(words) >= 0.06:
        return True
    return ("ő" in raw.casefold() or "ű" in raw.casefold()) and hits >= 1


def _build_segments(
    rich: dict[str, Any], pre_analysis: dict[str, Any], decisions: dict[str, str],
    translator: TranslationProvider | None, config: dict[str, Any], target_lang: str,
    *, project_bitext: dict[str, str] | None = None,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
           list[str | None], list[tuple[int, dict[str, Any]]],
           list[tuple[int, dict[str, Any], list[list[str]]]], bool]:
    pre_by_id = {item["segment_id"]: item for item in pre_analysis["segments"]}
    mock_mode = bool(config.get("mock_mode"))
    provider_missing = False
    rule_kb = load_knowledge_base(config)
    items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    targets: list[str | None] = []
    pending: list[tuple[int, dict[str, Any]]] = []
    table_pending: list[tuple[int, dict[str, Any], list[list[str]]]] = []
    for seg in rich["segments"]:
        sid = seg["segment_id"]
        src = seg["source_text"]
        seg_meta = pre_by_id.get(sid, {})
        enriched_seg = {
            **seg,
            "classification": seg_meta.get("classification", "translatable"),
            "protected_tokens": seg_meta.get("protected_tokens", []),
            "named_entities": seg_meta.get("named_entities", []),
            "glossary_hits": seg_meta.get("glossary_hits", {}),
            "adjacent_context": seg_meta.get("adjacent_context", {}),
            "kb_rules": segment_rule_hints(src, config, kb=rule_kb),
        }
        items.append((seg, seg_meta, enriched_seg))
        rows = table_rows(seg) if (seg.get("table") or seg.get("rows")) else []
        if sid in decisions:
            targets.append(decisions[sid])
        elif seg.get("furniture"):
            targets.append(src)
        elif not str(src or "").strip():
            targets.append("")
        elif _looks_like_target_language(src, target_lang) and seg_meta.get("classification") == "translatable":
            targets.append(src)
            enriched_seg["classification"] = "protected"
        elif seg_meta.get("classification") == "protected":
            targets.append(src)
        elif (
            project_bitext
            and not rows
            and _normalize_bitext_source(src) in project_bitext
        ):
            targets.append(project_bitext[_normalize_bitext_source(src)])
            enriched_seg["bitext_reused"] = True
        elif rows and (callable(translator) or mock_mode):
            targets.append(None)
            table_pending.append((len(items) - 1, enriched_seg, rows))
        elif callable(translator):
            targets.append(None)
            pending.append((len(items) - 1, enriched_seg))
        elif mock_mode:
            targets.append(f"[{target_lang.upper()}] {src}")
        else:
            provider_missing = True
            targets.append("")
    return items, targets, pending, table_pending, provider_missing


def _assemble_translated(
    items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
    targets: list[str | None], table_targets: dict[int, dict[str, Any]],
    decisions: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    translated: list[dict[str, Any]] = []
    decision_map = decisions or {}
    for index, ((seg, seg_meta, enriched), tgt) in enumerate(zip(items, targets)):
        entry = {
            **seg,
            "target_text": str(tgt or ""),
            "classification": seg_meta.get("classification", "translatable"),
            "protected_tokens": seg_meta.get("protected_tokens", []),
            "named_entities": seg_meta.get("named_entities", []),
            "glossary_hits": seg_meta.get("glossary_hits", {}),
            **({"bitext_reused": True} if enriched.get("bitext_reused") else {}),
        }
        sid = str(seg.get("segment_id") or "")
        if sid in decision_map and isinstance(entry.get("target_table"), dict):
            if flatten_table_rows(table_rows(entry, "target_table")).strip() != str(
                decision_map[sid]
            ).strip():
                entry.pop("target_table", None)
        if index in table_targets:
            if sid not in decision_map or (
                flatten_table_rows(table_targets[index].get("rows") or []).strip()
                == str(decision_map[sid]).strip()
            ):
                entry["target_table"] = table_targets[index]
            else:
                entry.pop("target_table", None)
        translated.append(entry)
    return translated


def translate(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, model_path: Path | None = None, progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    notify_progress(progress, "Loading source segments...")
    rich = _load_source_segments(project, model_path=model_path)
    translator: TranslationProvider | None = config.get("translator")
    rule_distillation = _distill_reviewed_tsv_rules(project, config)
    notify_progress(progress, "Preparing glossary and pre-translation analysis...")
    ctx = _prepare_context(project, config, rich)
    decisions, glossary = ctx["decisions"], ctx["glossary"]
    source_lang, target_lang = ctx["source_lang"], ctx["target_lang"]
    project_bitext = _load_project_bitext(project, config)
    # Reuse exact project bitext when the source model changed (e.g. new files
    # were added). A same-model rerun still retranslates so translator/config
    # changes invalidate the stage normally.
    if project_bitext:
        prior_translation = resolve_translation_path(project)
        prior_lock_id = ""
        if prior_translation.is_file():
            try:
                prior_doc = read_json(prior_translation)
                if isinstance(prior_doc, dict):
                    prior_lock_id = str(prior_doc.get("lock_id") or "")
            except (OSError, ValueError):
                prior_lock_id = ""
        if prior_lock_id == str(rich.get("lock_id") or ""):
            project_bitext = {}
    prior_tables = _load_prior_target_tables(project)
    if prior_tables:
        for seg in rich["segments"]:
            table = prior_tables.get(str(seg.get("segment_id") or ""))
            if isinstance(table, dict):
                seg["target_table"] = table
    pre_analysis, pre_path = ctx["pre_analysis"], out_dir / "pre_translation.json"
    write_json(pre_path, pre_analysis)

    items, targets, pending, table_pending, provider_missing = _build_segments(
        rich, pre_analysis, decisions, translator, config, target_lang,
        project_bitext=project_bitext,
    )
    notify_progress(
        progress,
        f"Prepared {len(items)} segment(s): {len(pending)} prose segment(s) and "
        f"{len(table_pending)} table block(s) pending translation",
    )
    if provider_missing:
        return {
            "passed": False, "error": "translation_provider_missing",
            "decisions_path": decisions_file(project, config),
            "doc": {"schema_version": 1, "lock_id": rich["lock_id"],
                    "page_count": rich.get("page_count") or 1,
                    "source_language": source_lang, "target_language": target_lang,
                    "segments": []},
        }
    candidates_by_id: dict[str, list[dict[str, str]]] = {}
    notify_progress(progress, f"Translating {len(pending)} pending prose segment(s)...")
    _translate_prose_groups(
        pending, targets, translator, glossary, project, config, progress=progress,
    )
    notify_progress(
        progress,
        f"Prose translation complete; translating {len(table_pending)} table block(s) and repairing flags...",
    )
    table_targets = _translate_unified_and_repair(
        pending, table_pending, targets, translator, glossary, project, config,
        source_lang, target_lang, decisions, candidates_by_id=candidates_by_id,
    )
    translated = _assemble_translated(items, targets, table_targets, decisions=decisions)
    all_translatable_pending = [
        *pending,
        *((index, enriched) for index, enriched, _rows in table_pending),
    ]
    notify_progress(progress, "Running semantic QA and strong-model escalation for flagged segments...")
    escalation_stats: dict[str, Any] = {"escalated_ids": set()}
    translated, semantic_qa, flags, all_fallback_decisions, escalation_wins = _run_escalation_rounds(
        translated, all_translatable_pending, glossary, decisions, project, config,
        source_lang, target_lang, candidates_by_id, stats=escalation_stats,
    )
    auto_learn_res = _distill_escalation_wins(project, config, escalation_wins)
    escalation_rate = len(escalation_stats.get("escalated_ids") or ()) / max(
        1, len(all_translatable_pending)
    )
    if all_fallback_decisions and not flags:
        decisions = {**decisions, **all_fallback_decisions}
    staged_decisions_path: Path | None = None
    if all_fallback_decisions and not flags:
        staged_decisions_path = out_dir / "decisions_fallback.json"
        write_json(staged_decisions_path, decisions)
    notify_progress(progress, "Translation QA complete; writing translation artifacts...")
    human_review_path = _write_human_review(project, translated, flags, config=config)
    _write_human_review_candidates(project, flags, candidates_by_id)

    ctx_path = out_dir / "context.json"
    write_json(ctx_path, {
        "schema_version": 1, "glossary": glossary,
        "config_glossary": ctx["config_glossary"],
        "mined_glossary": ctx["mined_glossary"], "glossary_mining": ctx["mining_info"],
        "glossary_entries": pre_analysis["glossary_entries"], "style": pre_analysis["style"],
        "named_entities": pre_analysis["named_entities"],
        "source_lang": source_lang, "target_lang": target_lang,
        "escalation_rate": escalation_rate,
        "rule_distillation": rule_distillation,
        "auto_learn": auto_learn_res,
    })
    trans_path = out_dir / "translation.json"
    doc = {
        "schema_version": 1, "lock_id": rich["lock_id"],
        "page_count": rich.get("page_count") or len({s.get("page") for s in rich["segments"]}) or 1,
        "source_language": source_lang, "target_language": target_lang,
        "glossary": glossary, "mined_glossary": ctx["mined_glossary"],
        "segments": translated,
    }
    write_json(trans_path, doc)
    return {
        "passed": True, "doc": doc, "rich": rich, "decisions": decisions,
        "decisions_path": decisions_file(project, config),
        "trans_path": trans_path, "ctx_path": ctx_path, "pre_path": pre_path,
        "pre_analysis": pre_analysis, "glossary": glossary,
        "mined_glossary": ctx["mined_glossary"], "glossary_mining": ctx["mining_info"],
        "project": project, "semantic_qa": semantic_qa,
        "rule_distillation": rule_distillation,
        "auto_learn": auto_learn_res,
        "escalation_rate": escalation_rate,
        "human_review_path": str(human_review_path) if human_review_path is not None else "",
        "fallback_decisions": all_fallback_decisions,
        "staged_decisions_path": staged_decisions_path,
    }


__all__ = ["translate"]
