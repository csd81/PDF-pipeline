from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from core.config import RuntimeConfig
from pipeline.decisions import decisions_file, load_decisions
from core.errors import BudgetExceededError
from core.io_utils import read_json, write_json
from core.numeric_validation import numeric__equal
from pipeline.phase_helpers import committed_artifact_path, resolve_translation_path
from core.progress import ProgressCallback, notify_progress
from pipeline.pre_translation import (
    analyze_segments,
    check_protected_and_glossary,
    extract_protected_tokens,
)
from core.protocols import TranslationProvider
from pipeline.quality_adapter import quality_hard_issues, terminology_hints
from core.schema import copy_object_metadata, flatten_table_rows, table_rows
from pipeline.semantic_qa import evaluate_semantic_qa
from pipeline.terminology_loader import load_knowledge_base, segment_rule_hints
from core.execution import (
    invoke_tracked_callable,
    invoke_tracked_mapping,
    run_bounded,
)
from translate.prose_groups import translate_prose_groups as _translate_prose_groups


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

    import csv
    from pipeline.decisions import review_tsv_file
    from pipeline.rule_distiller import KnowledgeDB
    from pipeline.rule_learning import distill_review_rows

    tsv_path = review_tsv_file(project, config)
    if tsv_path is None or not tsv_path.is_file():
        return {"status": "no_review_tsv", "promoted": 0, "staged": 0}

    kb = KnowledgeDB(
        kb_dir=config.get("kb_dir"),
        terminology_dir=config.get("terminology_dir"),
    )
    domain = str(config.get("terminology_domain") or config.get("domain") or "ml")
    with tsv_path.open(encoding="utf-8", newline="") as handle:
        res = distill_review_rows(
            kb,
            csv.DictReader(handle, delimiter="\t"),
            project=project,
            config=config,
            project_id=project.name,
            domain=domain,
        )
    return {
        "status": "completed",
        "promoted": len(res["promoted"]),
        "staged": len(res["staged"]),
    }


def _distill_escalation_wins(
    project: Path,
    config: dict[str, Any],
    wins: list[tuple[str, str, str, str]],
) -> dict[str, Any]:
    """Distill generalized rules from verified worker->strong escalation improvements."""
    mode = str(config.get("auto_learn_mode") or "off").strip().lower()
    if mode not in {"stage_only", "auto_promote"} or not wins:
        return {"status": "disabled", "promoted": 0, "staged": 0, "wins_seen": len(wins)}
    distiller_fn = config.get("rule_distiller")
    if not callable(distiller_fn):
        return {"status": "not_configured", "promoted": 0, "staged": 0, "wins_seen": len(wins)}

    from pipeline.rule_distiller import distill_rules, record_candidate_rules

    kb_dir = config.get("kb_dir")
    terminology_dir = config.get("terminology_dir")
    domain = str(config.get("terminology_domain") or config.get("domain") or "ml")
    threshold = (
        10**9 if mode == "stage_only"
        else max(2, int(config.get("auto_learn_promotion_threshold") or 3))
    )

    promoted_count = 0
    staged_count = 0
    for seg_id, src, worker_draft, strong_fix in wins:
        proposals = distill_rules(
            src,
            worker_draft,
            strong_fix,
            distiller_fn=distiller_fn,
            project=project,
            config=config,
            domain=domain,
        )
        if not proposals:
            continue
        res = record_candidate_rules(
            kb_dir,
            proposals,
            segment_id=f"esc:{seg_id}",
            project_id=project.name,
            auto_promote_threshold=threshold,
            terminology_dir=terminology_dir,
            source="auto_escalation",
        )
        promoted_count += len(res["promoted"])
        staged_count += len(res["staged"])
    return {"status": mode, "promoted": promoted_count, "staged": staged_count, "wins_seen": len(wins)}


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


def _segment_issues(
    enriched: dict[str, Any], target: str, *, glossary: dict[str, str],
    decisions: dict[str, str], config: dict[str, Any],
    source_lang: str, target_lang: str,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    source_text = str(enriched.get("source_text") or "")
    if not numeric__equal(source_text, target, source_lang=source_lang, target_lang=target_lang):
        issues.append({"code": "numeric_mismatch"})
    single = [{"segment_id": enriched.get("segment_id"), "source_text": source_text, "target_text": target}]
    if target.strip() or source_text.strip():
        issues.extend(check_protected_and_glossary(single, glossary=glossary, decisions=decisions))
        issues.extend(quality_hard_issues(
            single, config, source_language=source_lang, target_language=target_lang,
            decisions=decisions,
        ))
    return issues


def _repair_rank(issue_list: list[dict[str, Any]]) -> tuple[int, int]:
    critical_markers = ("numeric", "protected", "glossary", "math", "term", "leak", "instruction")
    critical = sum(
        1 for issue in issue_list
        if any(marker in str(issue.get("code") or "").lower() for marker in critical_markers)
    )
    return (critical, len(issue_list))


def _prepare_table_jobs(
    table_pending: list[tuple[int, dict[str, Any], list[list[str]]]],
    translator: TranslationProvider | None,
    target_lang: str,
) -> tuple[dict[int, dict[str, Any]], list[tuple[int, int, int, dict[str, Any]]]]:
    """Build initial target table shells and collect all translatable cell payloads."""
    table_targets: dict[int, dict[str, Any]] = {}
    cell_jobs: list[tuple[int, int, int, dict[str, Any]]] = []
    for index, enriched, rows in table_pending:
        target_rows: list[list[str]] = []
        for row_index, row in enumerate(rows):
            out_row: list[str] = []
            for col_index, cell in enumerate(row):
                cell_text = str(cell or "")
                if not cell_text.strip() or not any(ch.isalpha() for ch in cell_text):
                    out_row.append(cell_text)
                    continue
                if callable(translator):
                    payload = {
                        **enriched, "source_text": cell_text, "text": cell_text,
                        "protected_tokens": extract_protected_tokens(cell_text),
                    }
                    cell_jobs.append((index, row_index, col_index, payload))
                    out_row.append("")
                else:
                    out_row.append(f"[{target_lang.upper()}] {cell_text}")
            target_rows.append(out_row)
        table_targets[index] = {"rows": target_rows}
    return table_targets, cell_jobs


def _record_candidate(
    candidates_by_id: dict[str, list[dict[str, str]]] | None,
    segment_id: str,
    label: str,
    text: str,
) -> None:
    if candidates_by_id is None or not segment_id:
        return
    cleaned = str(text or "").strip()
    if not cleaned:
        return
    entries = candidates_by_id.setdefault(segment_id, [])
    if any(entry["text"].strip() == cleaned for entry in entries):
        return
    entries.append({"label": label, "text": cleaned})


def _dispatch_unified_queue(
    pending: list[tuple[int, dict[str, Any]]],
    table_pending: list[tuple[int, dict[str, Any], list[list[str]]]],
    targets: list[str | None],
    translator: TranslationProvider | None,
    glossary: dict[str, str],
    project: Path,
    config: dict[str, Any],
    target_lang: str,
) -> tuple[dict[int, dict[str, Any]], list[tuple[int, int, int, dict[str, Any]]]]:
    """Dispatch un-translated prose segments and table cells in one bounded worker queue."""
    table_targets, cell_jobs = _prepare_table_jobs(table_pending, translator, target_lang)
    unified_jobs: list[tuple[Any, ...]] = [
        ("prose", index, enriched) for index, enriched in pending if targets[index] is None
    ] + [
        ("cell", index, row_idx, col_idx, payload)
        for index, row_idx, col_idx, payload in cell_jobs
    ]
    if unified_jobs:
        assert callable(translator)
        active_translator: TranslationProvider = translator

        def _call_unified(job: tuple[Any, ...]) -> str:
            return str(invoke_tracked_callable(
                active_translator, job[-1], glossary, project=project, phase="translate",
                config=config, default_provider="translator", default_model="translator",
            ))

        results = run_bounded(_call_unified, unified_jobs, config.get("provider_max_workers"))
        for job, result in zip(unified_jobs, results):
            if job[0] == "prose":
                targets[job[1]] = result
            else:
                _, index, row_idx, col_idx, _ = job
                table_targets[index]["rows"][row_idx][col_idx] = result

    for index, _enriched, _rows in table_pending:
        targets[index] = flatten_table_rows(table_targets[index]["rows"])
    return table_targets, cell_jobs


def _run_bounded_repair(
    work_items: list[tuple[Any, dict[str, Any], str]],
    *,
    repair_fn: TranslationProvider | None,
    max_repair_attempts: int,
    glossary: dict[str, str],
    project: Path,
    config: dict[str, Any],
    source_lang: str,
    target_lang: str,
    decisions: dict[str, str],
    candidates_by_id: dict[str, list[dict[str, str]]] | None = None,
    record_candidates: bool = True,
) -> dict[Any, str]:
    """Run bounded, monotonic deterministic repair attempts across prose or table-cell items."""
    def _issues(enriched: dict[str, Any], target: str) -> list[dict[str, Any]]:
        return _segment_issues(
            enriched, target, glossary=glossary, decisions=decisions, config=config,
            source_lang=source_lang, target_lang=target_lang,
        )

    best_targets: dict[Any, str] = {}
    best_issues: dict[Any, list[dict[str, Any]]] = {}
    best_ranks: dict[Any, tuple[int, int]] = {}
    seen_candidates: dict[Any, set[str]] = {}
    for key, enriched, initial in work_items:
        current = str(initial or "")
        if record_candidates:
            _record_candidate(candidates_by_id, str(enriched.get("segment_id") or ""), "Worker Draft", current)
        issues = _issues(enriched, current)
        best_targets[key] = current
        best_issues[key] = issues
        best_ranks[key] = _repair_rank(issues)
        seen_candidates[key] = {current}

    if not callable(repair_fn) or max_repair_attempts <= 0:
        return best_targets
    active_repair_fn: TranslationProvider = repair_fn

    for attempt in range(1, max_repair_attempts + 1):
        repair_pending = [
            (key, enriched, best_issues.get(key, []))
            for key, enriched, _initial in work_items
            if best_issues.get(key, [])
        ]
        if not repair_pending:
            break

        def _repair(
            item: tuple[Any, dict[str, Any], list[dict[str, Any]]],
            attempt: int = attempt,
        ) -> str:
            key, enriched, issues = item
            payload = {
                **enriched, "target_text": best_targets.get(key, ""),
                "current_target": best_targets.get(key, ""),
                "validation_issues": issues, "repair_attempt": attempt,
            }
            return invoke_tracked_callable(
                active_repair_fn, payload, glossary, project=project, phase="translate",
                config=config, default_provider="repair_translator", default_model="translator",
            )

        repaired = run_bounded(_repair, repair_pending, config.get("provider_max_workers"))
        improved = False
        for (key, enriched, _previous_issues), tgt in zip(repair_pending, repaired):
            candidate = str(tgt or "")
            if record_candidates:
                _record_candidate(candidates_by_id, str(enriched.get("segment_id") or ""), f"Repair #{attempt}", candidate)
            if candidate in seen_candidates.setdefault(key, set()):
                continue
            seen_candidates[key].add(candidate)
            candidate_issues = _issues(enriched, candidate)
            candidate_rank = _repair_rank(candidate_issues)
            if not best_issues.get(key) or candidate_rank < best_ranks.get(key, (10**9, 10**9)):
                best_targets[key] = candidate
                best_issues[key] = candidate_issues
                best_ranks[key] = candidate_rank
                improved = True
        if not improved:
            break

    return best_targets


def _repair_flagged_segments(
    pending: list[tuple[int, dict[str, Any]]],
    targets: list[str | None],
    translator: TranslationProvider | None,
    glossary: dict[str, str],
    project: Path,
    config: dict[str, Any],
    source_lang: str,
    target_lang: str,
    decisions: dict[str, str],
    candidates_by_id: dict[str, list[dict[str, str]]] | None = None,
    *,
    table_targets: dict[int, dict[str, Any]] | None = None,
    cell_jobs: list[tuple[int, int, int, dict[str, Any]]] | None = None,
) -> None:
    """Run bounded, monotonic deterministic repair attempts on flagged segments and table cells."""
    configured_repairs = config.get("max_repair_attempts")
    if configured_repairs is None:
        configured_repairs = 0 if bool(config.get("mock_mode")) else 2
    max_repair_attempts = max(0, int(configured_repairs))
    repair_fn = config.get("repair_translator") or config.get("translation_repair_caller") or translator

    if pending:
        prose_items = [(index, enriched, str(targets[index] or "")) for index, enriched in pending]
        repaired_prose = _run_bounded_repair(
            prose_items,
            repair_fn=repair_fn,
            max_repair_attempts=max_repair_attempts,
            glossary=glossary,
            project=project,
            config=config,
            source_lang=source_lang,
            target_lang=target_lang,
            decisions=decisions,
            candidates_by_id=candidates_by_id,
            record_candidates=True,
        )
        for index, best in repaired_prose.items():
            targets[index] = best

    if table_targets and cell_jobs:
        cell_items = [
            ((index, row_idx, col_idx), payload, table_targets[index]["rows"][row_idx][col_idx])
            for index, row_idx, col_idx, payload in cell_jobs
        ]
        repaired_cells = _run_bounded_repair(
            cell_items,
            repair_fn=repair_fn,
            max_repair_attempts=max_repair_attempts,
            glossary=glossary,
            project=project,
            config=config,
            source_lang=source_lang,
            target_lang=target_lang,
            decisions=decisions,
            candidates_by_id=None,
            record_candidates=False,
        )
        touched_tables: set[int] = set()
        for (index, row_idx, col_idx), best in repaired_cells.items():
            if table_targets[index]["rows"][row_idx][col_idx] != best:
                table_targets[index]["rows"][row_idx][col_idx] = best
                touched_tables.add(index)
        for index in touched_tables:
            targets[index] = flatten_table_rows(table_targets[index]["rows"])


def _translate_unified_and_repair(
    pending: list[tuple[int, dict[str, Any]]],
    table_pending: list[tuple[int, dict[str, Any], list[list[str]]]],
    targets: list[str | None],
    translator: TranslationProvider | None,
    glossary: dict[str, str],
    project: Path,
    config: dict[str, Any],
    source_lang: str,
    target_lang: str,
    decisions: dict[str, str],
    candidates_by_id: dict[str, list[dict[str, str]]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Translate prose segments and table cells in one unified queue, then repair flagged items."""
    table_targets, cell_jobs = _dispatch_unified_queue(
        pending, table_pending, targets, translator, glossary, project, config, target_lang,
    )
    for index, enriched, _rows in table_pending:
        _record_candidate(
            candidates_by_id,
            str(enriched.get("segment_id") or ""),
            "Table Draft",
            str(targets[index] or ""),
        )
    _repair_flagged_segments(
        pending, targets, translator, glossary, project, config,
        source_lang, target_lang, decisions, candidates_by_id=candidates_by_id,
        table_targets=table_targets, cell_jobs=cell_jobs,
    )
    for index, enriched, _rows in table_pending:
        _record_candidate(
            candidates_by_id,
            str(enriched.get("segment_id") or ""),
            "Table Repair",
            str(targets[index] or ""),
        )
    return table_targets


def _failed_ids(report: dict[str, Any] | None) -> set[str]:
    failed: set[str] = set()
    if not isinstance(report, dict):
        return failed
    for issue in report.get("issues", []) or []:
        if not isinstance(issue, dict):
            continue
        if issue.get("id"):
            failed.add(str(issue["id"]))
        raw_ids = issue.get("ids")
        if isinstance(raw_ids, list):
            failed.update(str(item) for item in raw_ids if item)
    return failed


def _escalate_ambiguous(
    translated: list[dict[str, Any]],
    pending_ids: set[str],
    enriched_by_id: dict[str, dict[str, Any]],
    glossary: dict[str, str],
    decisions: dict[str, str],
    project: Path,
    config: dict[str, Any],
    source_lang: str,
    target_lang: str,
    escalation_fn: TranslationProvider | None,
    *,
    fallback_mode: bool = False,
    extra_flag_ids: set[str] | None = None,
    heuristic_decisions: dict[str, str] | None = None,
    candidates_by_id: dict[str, list[dict[str, str]]] | None = None,
    stats: dict[str, Any] | None = None,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any] | None,
    dict[str, str],
    list[tuple[str, str, str, str]],
]:
    """Send only QA-flagged/ambiguous blocks to an optional stronger translator."""
    if not pending_ids:
        return translated, None, {}, []

    def _semantic(segments: list[dict[str, Any]], decision_map: dict[str, str] | None = None) -> dict[str, Any]:
        return evaluate_semantic_qa(
            segments, source_language=source_lang, target_language=target_lang,
            config=config, project=project, phase="translate",
            decisions=decisions if decision_map is None else decision_map,
        )

    initial = _semantic(translated)
    semantic_by_id: dict[str, list[dict[str, Any]]] = {}
    for issue in initial.get("issues", []):
        sid = str(issue.get("id") or "")
        if sid:
            semantic_by_id.setdefault(sid, []).append(issue)

    jobs: list[tuple[int, dict[str, Any], str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    if callable(escalation_fn):
        for index, entry in enumerate(translated):
            sid = str(entry.get("segment_id") or "")
            if sid not in pending_ids or sid in decisions:
                continue
            enriched = enriched_by_id.get(sid)
            if enriched is None:
                continue
            current = str(entry.get("target_text") or "")
            det_issues = _segment_issues(
                enriched, current, glossary=glossary, decisions=decisions, config=config,
                source_lang=source_lang, target_lang=target_lang,
            )
            sem_issues = semantic_by_id.get(sid, [])
            if extra_flag_ids and sid in extra_flag_ids and not sem_issues:
                sem_issues = [{"code": "escalation_flagged", "id": sid}]
            if det_issues or sem_issues:
                jobs.append((index, enriched, current, det_issues, sem_issues))
    if not jobs:
        return translated, initial, {}, []
    if stats is not None:
        escalated_ids = stats.setdefault("escalated_ids", set())
        if isinstance(escalated_ids, set):
            for _index, enriched, _current, _det, _sem in jobs:
                sid = str(enriched.get("segment_id") or "")
                if sid:
                    escalated_ids.add(sid)

    def _ask(job: tuple[int, dict[str, Any], str, list[dict[str, Any]], list[dict[str, Any]]]) -> str:
        _index, enriched, current, det_issues, sem_issues = job
        payload = {
            **enriched, "target_text": current, "current_target": current,
            "validation_issues": det_issues + sem_issues, "repair_attempt": 1, "escalation": True,
        }
        try:
            return str(invoke_tracked_callable(
                escalation_fn, payload, glossary, project=project, phase="translate",
                config=config, default_provider="escalation_translator",
                default_model=str(config.get("llm_strong_model") or "escalation_translator"),
            ))
        except BudgetExceededError:
            raise
        except Exception:  # noqa: BLE001 - escalation boundary fails closed to current candidate
            return ""

    results = run_bounded(_ask, jobs, config.get("provider_max_workers"))
    for (index, _enriched, _current, _det, _sem), raw_candidate in zip(jobs, results):
        _record_candidate(
            candidates_by_id,
            str(translated[index].get("segment_id") or ""),
            "Strong Model",
            str(raw_candidate or ""),
        )
    changed = False
    fallback_decisions: dict[str, str] = {}
    verified_wins: list[tuple[str, str, str, str]] = []
    if fallback_mode:
        previous_texts: dict[int, str] = {}
        for (index, enriched, current, det_issues, _sem), raw_candidate in zip(jobs, results):
            candidate = str(raw_candidate or "").strip()
            if not candidate:
                continue
            candidate_det = _segment_issues(
                enriched, candidate, glossary=glossary, decisions=decisions, config=config,
                source_lang=source_lang, target_lang=target_lang,
            )
            if _repair_rank(candidate_det) > _repair_rank(det_issues):
                continue
            sid = str(translated[index].get("segment_id") or "")
            if candidate != current:
                previous_texts[index] = current
                translated[index]["target_text"] = candidate
                changed = True
            fallback_decisions[sid] = candidate
            if not candidate_det and candidate != current:
                verified_wins.append((
                    sid, str(enriched.get("source_text") or ""), current, candidate,
                ))
        final = _semantic(translated, decisions) if (changed or fallback_decisions) else initial
        final_failed_ids = _failed_ids(final)
        for index, old_text in previous_texts.items():
            sid = str(translated[index].get("segment_id") or "")
            if sid in final_failed_ids:
                translated[index]["target_text"] = old_text
        verified_fallback = {
            sid: text for sid, text in fallback_decisions.items()
            if sid not in final_failed_ids
        }
        clean_wins = [w for w in verified_wins if w[0] not in final_failed_ids]
        return translated, final, verified_fallback, clean_wins

    candidate_rows: list[tuple[int, dict[str, Any], str, list[dict[str, Any]], list[dict[str, Any]], str, list[dict[str, Any]]]] = []
    for (index, enriched, current, det_issues, sem_issues), raw_candidate in zip(jobs, results):
        candidate = str(raw_candidate or "").strip()
        if not candidate or candidate == current:
            continue
        candidate_det = _segment_issues(
            enriched, candidate, glossary=glossary, decisions=decisions, config=config,
            source_lang=source_lang, target_lang=target_lang,
        )
        candidate_rows.append((index, enriched, current, det_issues, sem_issues, candidate, candidate_det))
    if candidate_rows:
        candidate_segments = [
            {**translated[index], "target_text": candidate}
            for index, _enriched, _current, _det, _sem, candidate, _cand_det in candidate_rows
        ]
        candidate_sem_qa = _semantic(candidate_segments, decisions)
        sem_by_id: dict[str, list[dict[str, Any]]] = {}
        global_sem: list[dict[str, Any]] = []
        for issue in candidate_sem_qa.get("issues", []):
            sid_issue = str(issue.get("id") or "")
            if sid_issue:
                sem_by_id.setdefault(sid_issue, []).append(issue)
            else:
                global_sem.append(issue)
        for index, enriched, current, det_issues, sem_issues, candidate, candidate_det in candidate_rows:
            sid = str(translated[index].get("segment_id") or "")
            candidate_sem = sem_by_id.get(sid, []) + global_sem
            current_rank = (*_repair_rank(det_issues), len(sem_issues))
            candidate_rank = (*_repair_rank(candidate_det), len(candidate_sem))
            if candidate_rank < current_rank:
                translated[index]["target_text"] = candidate
                changed = True
                if not candidate_det and not candidate_sem:
                    verified_wins.append((
                        sid, str(enriched.get("source_text") or ""), current, candidate,
                    ))
    final = _semantic(translated, decisions) if changed else initial
    final_failed_ids = _failed_ids(final)
    clean_wins = [w for w in verified_wins if w[0] not in final_failed_ids]
    return translated, final, {}, clean_wins

def _unresolved_flags(
    translated: list[dict[str, Any]],
    pending_ids: set[str],
    enriched_by_id: dict[str, dict[str, Any]],
    semantic_qa: dict[str, Any] | None,
    glossary: dict[str, str],
    decisions: dict[str, str],
    config: dict[str, Any],
    source_lang: str,
    target_lang: str,
) -> dict[str, list[str]]:
    if not isinstance(semantic_qa, dict):
        return {}
    semantic_by_id: dict[str, list[str]] = {}
    for issue in semantic_qa.get("issues", []):
        sid = str(issue.get("id") or "")
        if sid:
            semantic_by_id.setdefault(sid, []).append(str(issue.get("code") or "semantic_issue"))
    flags: dict[str, list[str]] = {}
    for entry in translated:
        sid = str(entry.get("segment_id") or "")
        if sid not in pending_ids or sid in decisions:
            continue
        enriched = enriched_by_id.get(sid)
        if enriched is None:
            continue
        det_issues = _segment_issues(
            enriched, str(entry.get("target_text") or ""), glossary=glossary,
            decisions=decisions, config=config,
            source_lang=source_lang, target_lang=target_lang,
        )
        codes = [str(issue.get("code") or "translation_issue") for issue in det_issues]
        codes.extend(semantic_by_id.get(sid, []))
        if codes:
            flags[sid] = sorted(dict.fromkeys(codes))
    return flags


def _run_escalation_rounds(
    translated: list[dict[str, Any]],
    pending: list[tuple[int, dict[str, Any]]],
    glossary: dict[str, str],
    base_decisions: dict[str, str],
    project: Path,
    config: dict[str, Any],
    source_lang: str,
    target_lang: str,
    candidates_by_id: dict[str, list[dict[str, str]]],
    *,
    stats: dict[str, Any] | None = None,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any] | None,
    dict[str, list[str]],
    dict[str, str],
    list[tuple[str, str, str, str]],
]:
    """Run semantic QA + one optional strong-model escalation pass."""
    pending_ids = {str(enriched.get("segment_id") or "") for _index, enriched in pending}
    enriched_by_id = {str(enriched.get("segment_id") or ""): enriched for _index, enriched in pending}
    escalation_fn = config.get("escalation_translator") or config.get("strong_translator")
    fallback_mode = str(config.get("human_review_fallback") or "human").strip().lower() == "strong"

    # Each flagged segment is sent to the strong model at most once per run;
    # never loop retries through the expensive strong escalation path.
    translated, semantic_qa, fallback_round, round_wins = _escalate_ambiguous(
        translated, pending_ids, enriched_by_id, glossary, base_decisions, project, config,
        source_lang, target_lang, escalation_fn, fallback_mode=fallback_mode,
        candidates_by_id=candidates_by_id, stats=stats,
    )
    flags = _unresolved_flags(
        translated, pending_ids, enriched_by_id, semantic_qa, glossary, base_decisions,
        config, source_lang, target_lang,
    )
    return translated, semantic_qa, flags, dict(fallback_round), list(round_wins)


def _write_human_review(
    project: Path, translated: list[dict[str, Any]], flags: dict[str, list[str]],
    *, config: dict[str, Any] | None = None,
) -> Path | None:
    import csv
    from pipeline.decisions import review_tsv_file
    from pipeline.review_tsv import (
        align_sentences, build_review_rows, review_tsv_path, write_review_tsv,
    )

    path = review_tsv_path(project)
    configured = review_tsv_file(project, config or {})
    preserve = configured is not None and configured.resolve() == path.resolve()
    if not flags:
        if not preserve:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        return path if preserve and path.is_file() else None
    segments = [seg for seg in translated if str(seg.get("segment_id") or "") in flags]
    if not segments:
        return None
    statuses = {
        sid: ("needs_review", "; ".join(codes))
        for sid, codes in flags.items()
    }
    if preserve and path.is_file():
        # Preserve user-edited rows/proposals; append rows for any newly flagged segments.
        existing_ids: set[str] = set()
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                existing_ids.add(str(row.get("alignment_id") or ""))
        missing = [
            seg for seg in segments
            if all(row["alignment_id"] not in existing_ids for row in align_sentences(seg))
        ]
        if not missing:
            return path
        cfg = config or {}
        rt = RuntimeConfig.from_mapping(cfg)
        missing_rows = build_review_rows(
            missing, "translate", statuses,
            source_language=rt.source_language,
            target_language=rt.target_language,
            terminology_dir=cfg.get("terminology_dir"),
        )
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerows(missing_rows)
        return path
    cfg = config or {}
    rt = RuntimeConfig.from_mapping(cfg)
    return write_review_tsv(
        path, segments, "translate", statuses,
        source_language=rt.source_language,
        target_language=rt.target_language,
        terminology_dir=cfg.get("terminology_dir"),
    )


def _write_human_review_candidates(
    project: Path,
    flags: dict[str, list[str]],
    candidates_by_id: dict[str, list[dict[str, str]]],
) -> Path | None:
    from pipeline.review_tsv import review_candidates_path

    path = review_candidates_path(project)
    if not flags:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    filtered = {
        sid: candidates_by_id[sid]
        for sid in sorted(flags)
        if candidates_by_id.get(sid)
    }
    if not filtered:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    write_json(path, filtered, compact=False)
    return path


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


def _normalize_bitext_source(text: Any) -> str:
    return " ".join(str(text or "").split())


def _load_project_bitext(project: Path, config: dict[str, Any] | None = None) -> dict[str, str]:
    """Load exact source->target pairs already stored in this project workspace.

    Precedence: explicit human proposals in review/final TSVs override committed
    translation targets; the project's own translation artifacts remain the
    source of reuse so pages/files in the same project are never re-translated
    identically. Nothing is read from or written to the central KB here.
    """
    import csv

    root = Path(project)
    pairs: dict[str, str] = {}

    def _remember(source: Any, target: Any, *, override: bool = False) -> None:
        src = _normalize_bitext_source(source)
        tgt = str(target or "").strip()
        if not src or not tgt:
            return
        if override or src not in pairs:
            pairs[src] = tgt

    # Committed translation document (proofread_final.json or translation.json).
    trans_path = resolve_translation_path(root)
    decisions = load_decisions(root, config or {})
    if trans_path.is_file():
        try:
            doc = read_json(trans_path)
        except (OSError, ValueError):
            doc = {}
        segments = doc.get("segments") if isinstance(doc, dict) else None
        for seg in segments or ():
            if not isinstance(seg, dict):
                continue
            sid = str(seg.get("segment_id") or "")
            target = decisions.get(sid) if sid in decisions else seg.get("target_text")
            _remember(seg.get("source_text"), target)

    # Segment-level and sentence-level project TSVs (latest human proposals win).
    tsv_candidates: list[tuple[Path, bool]] = []
    if config and config.get("review_tsv_path"):
        raw = str(config["review_tsv_path"])
        tsv_candidates.append((Path(raw) if Path(raw).is_absolute() else root / raw, True))
    tsv_candidates.extend([
        (root / "project" / "review" / "translate_human_review.tsv", True),
        (root / "project" / "artifacts" / "translate" / "final_approved.tsv", False),
        (root / "project" / "artifacts" / "translate" / "review.tsv", False),
        (root / "project" / "artifacts" / "translate" / "bitext.tsv", False),
    ])
    for path, prefer_proposal in tsv_candidates:
        if not path.is_file():
            continue
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    if not isinstance(row, dict):
                        continue
                    proposed = str(row.get("proposed_target_text") or "").strip()
                    target = str(row.get("target_text") or "").strip()
                    if prefer_proposal and proposed:
                        _remember(row.get("source_text"), proposed, override=True)
                    elif target:
                        _remember(row.get("source_text"), target, override=False)
                    elif proposed:
                        _remember(row.get("source_text"), proposed, override=True)
        except OSError:
            continue
    return pairs


def _load_prior_target_tables(project: Path) -> dict[str, dict[str, Any]]:
    """Recover structured target tables from the previously committed translation."""
    path = resolve_translation_path(project)
    if not path.is_file():
        return {}
    try:
        doc = read_json(path)
    except (OSError, ValueError):
        return {}
    tables: dict[str, dict[str, Any]] = {}
    for seg in (doc.get("segments") or ()) if isinstance(doc, dict) else ():
        if not isinstance(seg, dict):
            continue
        sid = str(seg.get("segment_id") or "")
        table = seg.get("target_table")
        if sid and isinstance(table, dict):
            tables[sid] = table
    return tables


def _load_source_segments(project: Path, *, model_path: Path | None = None) -> dict[str, Any]:
    target_model = (
        Path(model_path)
        if model_path is not None
        else committed_artifact_path(project, "ingest", "document_model.json")
    )
    model = read_json(target_model)
    segments: list[dict[str, Any]] = []
    for page in model.get("pages", []):
        for obj in page.get("objects", []):
            seg: dict[str, Any] = {
                "segment_id": obj["id"],
                "page": page["page"],
                "kind": obj["kind"],
                "section": str(obj.get("section") or ""),
                "source_text": obj["text"],
                "protected_tokens": extract_protected_tokens(obj["text"]),
                "bbox": obj.get("bbox"),
                "reading_order": obj.get("reading_order"),
                **({"furniture": True} if obj.get("furniture") else {}),
            }
            copy_object_metadata(obj, seg)
            segments.append(seg)
    return {
        "schema_version": 1,
        "lock_id": str(model.get("source_sha256") or ""),
        "page_count": int(model.get("page_count") or len(model.get("pages", [])) or 1),
        "segments": segments,
    }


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
