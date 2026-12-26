"""Bounded translation dispatch and deterministic repair for prose and table cells."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.execution import invoke_tracked_callable, run_bounded
from core.protocols import TranslationProvider
from core.schema import flatten_table_rows
from pipeline.pre_translation import extract_protected_tokens
from translate.escalation import _record_candidate, _repair_rank, _segment_issues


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
