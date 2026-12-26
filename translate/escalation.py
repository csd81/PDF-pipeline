"""Semantic QA escalation, repair scoring helpers, and human-review persistence."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.errors import BudgetExceededError
from core.execution import invoke_tracked_callable, run_bounded
from core.io_utils import write_json
from core.protocols import TranslationProvider
from pipeline.decisions import review_tsv_file
from quality.checks import quality_hard_issues
from pipeline.review_tsv import failed_segment_ids, review_tsv_path, write_human_review
from pipeline.rule_candidates import record_candidate_rules
from pipeline.rule_distiller import distill_rules
from pipeline.semantic_qa import evaluate_semantic_qa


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


def _segment_issues(
    enriched: dict[str, Any], target: str, *, glossary: dict[str, str],
    decisions: dict[str, str], config: dict[str, Any],
    source_lang: str, target_lang: str,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    source_text = str(enriched.get("source_text") or "")
    single = [{"segment_id": enriched.get("segment_id"), "source_text": source_text, "target_text": target}]
    if target.strip() or source_text.strip():
        hard_cfg = {**dict(config), "glossary": glossary}
        issues.extend(quality_hard_issues(
            single, hard_cfg, source_language=source_lang, target_language=target_lang,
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


def _collect_escalation_jobs(
    translated: list[dict[str, Any]],
    pending_ids: set[str],
    enriched_by_id: dict[str, dict[str, Any]],
    semantic_by_id: dict[str, list[dict[str, Any]]],
    glossary: dict[str, str],
    decisions: dict[str, str],
    config: dict[str, Any],
    source_lang: str,
    target_lang: str,
    escalation_fn: TranslationProvider | None,
    *,
    extra_flag_ids: set[str] | None = None,
) -> list[tuple[int, dict[str, Any], str, list[dict[str, Any]], list[dict[str, Any]]]]:
    jobs: list[tuple[int, dict[str, Any], str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    if not callable(escalation_fn):
        return jobs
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
    return jobs


def _score_and_select_escalation(
    translated: list[dict[str, Any]],
    candidate_rows: list[tuple[int, dict[str, Any], str, list[dict[str, Any]], list[dict[str, Any]], str, list[dict[str, Any]]]],
    semantic_fn: Any,
    decisions: dict[str, str],
) -> tuple[bool, list[tuple[str, str, str, str]]]:
    if not candidate_rows:
        return False, []
    candidate_segments = [
        {**translated[index], "target_text": candidate}
        for index, _enriched, _current, _det, _sem, candidate, _cand_det in candidate_rows
    ]
    candidate_sem_qa = semantic_fn(candidate_segments, decisions)
    sem_by_id: dict[str, list[dict[str, Any]]] = {}
    global_sem: list[dict[str, Any]] = []
    for issue in candidate_sem_qa.get("issues", []):
        sid_issue = str(issue.get("id") or "")
        (sem_by_id.setdefault(sid_issue, []) if sid_issue else global_sem).append(issue)
    changed = False
    verified_wins: list[tuple[str, str, str, str]] = []
    for index, enriched, current, det_issues, sem_issues, candidate, candidate_det in candidate_rows:
        sid = str(translated[index].get("segment_id") or "")
        candidate_sem = sem_by_id.get(sid, []) + global_sem
        if (*_repair_rank(candidate_det), len(candidate_sem)) < (*_repair_rank(det_issues), len(sem_issues)):
            translated[index]["target_text"] = candidate
            changed = True
            if not candidate_det and not candidate_sem:
                verified_wins.append((sid, str(enriched.get("source_text") or ""), current, candidate))
    return changed, verified_wins


def _apply_escalation_candidates(
    translated: list[dict[str, Any]],
    jobs: list[tuple[int, dict[str, Any], str, list[dict[str, Any]], list[dict[str, Any]]]],
    results: list[str],
    initial: dict[str, Any],
    semantic_fn: Any,
    *,
    glossary: dict[str, str],
    decisions: dict[str, str],
    config: dict[str, Any],
    source_lang: str,
    target_lang: str,
    fallback_mode: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str], list[tuple[str, str, str, str]]]:
    changed = False
    fallback_decisions: dict[str, str] = {}
    verified_wins: list[tuple[str, str, str, str]] = []
    previous_texts: dict[int, str] = {}
    candidate_rows: list[tuple[int, dict[str, Any], str, list[dict[str, Any]], list[dict[str, Any]], str, list[dict[str, Any]]]] = []
    for (index, enriched, current, det_issues, sem_issues), raw_candidate in zip(jobs, results):
        candidate = str(raw_candidate or "").strip()
        if not candidate or (not fallback_mode and candidate == current):
            continue
        candidate_det = _segment_issues(
            enriched, candidate, glossary=glossary, decisions=decisions, config=config,
            source_lang=source_lang, target_lang=target_lang,
        )
        if fallback_mode:
            if _repair_rank(candidate_det) > _repair_rank(det_issues):
                continue
            sid = str(translated[index].get("segment_id") or "")
            if candidate != current:
                previous_texts[index] = current
                translated[index]["target_text"] = candidate
                changed = True
            fallback_decisions[sid] = candidate
            if not candidate_det and candidate != current:
                verified_wins.append((sid, str(enriched.get("source_text") or ""), current, candidate))
            continue
        candidate_rows.append((index, enriched, current, det_issues, sem_issues, candidate, candidate_det))

    scored_changed, scored_wins = _score_and_select_escalation(
        translated, candidate_rows, semantic_fn, decisions,
    )
    changed = changed or scored_changed
    verified_wins.extend(scored_wins)

    final = semantic_fn(translated, decisions) if (changed or fallback_decisions) else initial
    final_failed_ids = failed_segment_ids(final)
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

    jobs = _collect_escalation_jobs(
        translated, pending_ids, enriched_by_id, semantic_by_id,
        glossary, decisions, config, source_lang, target_lang, escalation_fn,
        extra_flag_ids=extra_flag_ids,
    )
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
    return _apply_escalation_candidates(
        translated, jobs, results, initial, _semantic,
        glossary=glossary, decisions=decisions, config=config,
        source_lang=source_lang, target_lang=target_lang,
        fallback_mode=fallback_mode,
    )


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
    path = review_tsv_path(project)
    configured = review_tsv_file(project, config or {})
    preserve = configured is not None and configured.resolve() == path.resolve()
    return write_human_review(
        project, translated, flags, stage="translate", config=config, preserve=preserve,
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
