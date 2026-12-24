from __future__ import annotations
import re
from pathlib import Path
from typing import Any
from p0_core.decisions import decisions_file, load_decisions
from p0_core.errors import BudgetExceededError
from p0_core.io_utils import read_json, write_json
from p0_core.numeric_validation import numeric__equal
from p0_core.phase_helpers import committed_artifact_path
from p0_core.protocols import TranslationProvider
from p0_core.pre_translation import extract_protected_tokens, analyze_segments, check_protected_and_glossary
from p0_core.quality_adapter import quality_hard_issues, terminology_hints
from p0_core.schema import copy_object_metadata, kind_group, table_rows
from p0_core.semantic_qa import evaluate_semantic_qa
from p0_core.usage_tracker import invoke_tracked_callable, invoke_tracked_mapping, run_bounded

_load_decisions = load_decisions


def _mine_glossary(project: Path, config: dict[str, Any], segments: list[dict[str, Any]],
                   source_lang: str, target_lang: str, existing: dict[str, str]) -> tuple[dict[str, str], dict[str, Any]]:
    """Optionally ask the configured provider for document-specific terminology."""
    miner = config.get("glossary_miner")
    if not callable(miner):
        return {}, {"status": "not_configured", "entries": 0}
    max_chars = max(200, int(config.get("glossary_mining_max_chars") or 12000))
    max_terms = max(1, int(config.get("glossary_mining_max_terms") or 30))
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
            project=project, phase="p6_translate", config=config,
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


def _prepare_context(project: Path, config: dict[str, Any], rich: dict[str, Any]) -> dict[str, Any]:
    decisions = _load_decisions(project, config)
    source_lang = str(config.get("source_language") or "en")
    target_lang = str(config.get("target_language") or "hu")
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
) -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
           list[str | None], list[tuple[int, dict[str, Any]]],
           list[tuple[int, dict[str, Any], list[list[str]]]], bool]:
    pre_by_id = {item["segment_id"]: item for item in pre_analysis["segments"]}
    mock_mode = bool(config.get("mock_mode"))
    provider_missing = False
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
        elif rows and (callable(translator) or mock_mode):
            targets.append(None)
            table_pending.append((len(items) - 1, enriched_seg, rows))
        elif callable(translator):
            targets.append(None)
            pending.append((len(items) - 1, enriched_seg))
        elif seg_meta.get("classification") == "protected":
            targets.append(src)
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


_SEG_TAG_RE = re.compile(r"\[\[SEG(\d+)\]\](.*?)\[\[/SEG\1\]\]", re.DOTALL)
_SEG_TAG_STRIP_RE = re.compile(r"\[\[SEG\d+\]\]|\[\[/SEG\d+\]\]")


def _sentence_complete(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped:
        return True
    return bool(re.search(r"[.!?…][\"'»”’)\]]*$", stripped))


def _text_continues(prev_text: str, next_text: str) -> bool:
    prev = str(prev_text or "").rstrip()
    nxt = str(next_text or "").lstrip()
    if not prev or not nxt:
        return False
    if not _sentence_complete(prev):
        return True
    if prev.endswith(("-", ",", ";")):
        return True
    return nxt[:1].islower()


def _should_stitch(prev_seg: dict[str, Any], next_seg: dict[str, Any]) -> bool:
    prev_text = str(prev_seg.get("source_text") or "")
    next_text = str(next_seg.get("source_text") or "")
    if not prev_text.strip() or not next_text.strip():
        return False
    try:
        prev_page = int(prev_seg.get("page") or 0)
        next_page = int(next_seg.get("page") or 0)
    except (TypeError, ValueError):
        return False
    if next_page == prev_page:
        pb = prev_seg.get("bbox")
        nb = next_seg.get("bbox")
        if isinstance(pb, list) and isinstance(nb, list) and len(pb) == 4 and len(nb) == 4:
            try:
                pbox = [float(v) for v in pb]
                nbox = [float(v) for v in nb]
            except (TypeError, ValueError):
                return _text_continues(prev_text, next_text)
            overlap = min(pbox[2], nbox[2]) - max(pbox[0], nbox[0])
            if overlap <= 0:
                return False
            gap = nbox[1] - pbox[3]
            height = max(pbox[3] - pbox[1], nbox[3] - nbox[1], 1.0)
            if -2.0 <= gap <= max(height * 0.70, 6.0):
                return True
            return _text_continues(prev_text, next_text) and gap <= max(height * 0.90, 8.0)
        return _text_continues(prev_text, next_text)
    if next_page == prev_page + 1:
        return _text_continues(prev_text, next_text)
    return False


def _is_prose_segment(seg: dict[str, Any]) -> bool:
    if seg.get("furniture"):
        return False
    return kind_group(str(seg.get("kind") or "")) == "paragraph"


def _assemble_prose_groups(
    pending: list[tuple[int, dict[str, Any]]],
) -> list[list[tuple[int, dict[str, Any]]]]:
    groups: list[list[tuple[int, dict[str, Any]]]] = []
    current: list[tuple[int, dict[str, Any]]] = []
    for index, enriched in pending:
        if not _is_prose_segment(enriched):
            if current:
                groups.append(current)
                current = []
            continue
        if current and not _should_stitch(current[-1][1], enriched):
            groups.append(current)
            current = []
        current.append((index, enriched))
    if current:
        groups.append(current)
    return groups


def _parse_tagged_translation(text: str, count: int) -> list[str] | None:
    matches = list(_SEG_TAG_RE.finditer(text))
    if len(matches) != count:
        return None
    outside = _SEG_TAG_RE.sub("", text)
    if _SEG_TAG_STRIP_RE.sub("", outside).strip():
        return None
    parts: dict[int, str] = {}
    for match in matches:
        idx = int(match.group(1))
        if idx < 0 or idx >= count or idx in parts:
            return None
        parts[idx] = match.group(2).strip()
    if len(parts) != count:
        return None
    return [parts[i] for i in range(count)]


def _translate_single_segment(
    translator: TranslationProvider, enriched: dict[str, Any], glossary: dict[str, str],
    *, project: Path, config: dict[str, Any],
) -> str:
    return str(invoke_tracked_callable(
        translator, enriched, glossary, project=project, phase="p6_translate",
        config=config, default_provider="translator", default_model="translator",
    ))


def _translate_prose_groups(
    pending: list[tuple[int, dict[str, Any]]],
    targets: list[str | None],
    translator: TranslationProvider | None,
    glossary: dict[str, str],
    project: Path,
    config: dict[str, Any],
) -> None:
    if not callable(translator) or not pending:
        return
    groups = _assemble_prose_groups(pending)
    if not groups:
        return

    def _translate_group(group: list[tuple[int, dict[str, Any]]]) -> dict[int, str]:
        if len(group) == 1:
            index, enriched = group[0]
            return {index: _translate_single_segment(
                translator, enriched, glossary, project=project, config=config,
            )}
        tagged_parts: list[str] = []
        marker_tokens: list[dict[str, str]] = []
        for pos, (_index, enriched) in enumerate(group):
            opening, closing = f"[[SEG{pos}]]", f"[[/SEG{pos}]]"
            tagged_parts.append(f"{opening}{str(enriched.get('source_text') or '').strip()}{closing}")
            marker_tokens.extend([
                {"kind": "placeholder", "token": opening},
                {"kind": "placeholder", "token": closing},
            ])
        base = group[0][1]
        protected = list(base.get("protected_tokens") or []) + marker_tokens
        payload = {
            **base,
            "source_text": "\n".join(tagged_parts),
            "text": "\n".join(tagged_parts),
            "protected_tokens": protected,
        }
        try:
            translated = str(invoke_tracked_callable(
                translator, payload, glossary, project=project, phase="p6_translate",
                config=config, default_provider="translator", default_model="translator",
            ))
        except KeyError:
            translated = ""
        parts = _parse_tagged_translation(translated, len(group))
        if parts is None:
            return {
                index: _translate_single_segment(translator, enriched, glossary, project=project, config=config)
                for index, enriched in group
            }
        return {group[pos][0]: parts[pos] for pos in range(len(group))}

    results = run_bounded(_translate_group, groups, config.get("provider_max_workers"))
    for result in results:
        for index, target in result.items():
            targets[index] = target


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


def _translate_tables(
    table_pending: list[tuple[int, dict[str, Any], list[list[str]]]],
    targets: list[str | None], translator: TranslationProvider | None, glossary: dict[str, str],
    project: Path, config: dict[str, Any], target_lang: str,
) -> dict[int, dict[str, Any]]:
    """Compatibility helper: translate table cells in one bounded worker pool."""
    table_targets, cell_jobs = _prepare_table_jobs(table_pending, translator, target_lang)
    if cell_jobs:
        def _translate_cell(job: tuple[int, int, int, dict[str, Any]]) -> str:
            _index, _row, _col, payload = job
            return str(invoke_tracked_callable(
                translator, payload, glossary, project=project, phase="p6_translate",
                config=config, default_provider="translator", default_model="translator",
            ))

        results = run_bounded(_translate_cell, cell_jobs, config.get("provider_max_workers"))
        for (index, row_index, col_index, _payload), result in zip(cell_jobs, results):
            table_targets[index]["rows"][row_index][col_index] = result

    for index, _enriched, _rows in table_pending:
        target_rows = table_targets[index]["rows"]
        targets[index] = " ".join(
            str(cell).strip() for row in target_rows for cell in row if str(cell).strip()
        )
    return table_targets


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
) -> dict[int, dict[str, Any]]:
    """Translate prose segments and table cells in one unified bounded worker queue."""
    table_targets, cell_jobs = _prepare_table_jobs(table_pending, translator, target_lang)
    unified_jobs: list[tuple[Any, ...]] = [
        ("prose", index, enriched) for index, enriched in pending if targets[index] is None
    ] + [
        ("cell", index, row_idx, col_idx, payload)
        for index, row_idx, col_idx, payload in cell_jobs
    ]

    if unified_jobs:
        def _call_unified(job: tuple[Any, ...]) -> str:
            payload = job[-1]
            return str(invoke_tracked_callable(
                translator, payload, glossary, project=project, phase="p6_translate",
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
        target_rows = table_targets[index]["rows"]
        targets[index] = " ".join(
            str(cell).strip() for row in target_rows for cell in row if str(cell).strip()
        )

    if not pending:
        return table_targets

    configured_repairs = config.get("max_repair_attempts")
    if configured_repairs is None:
        configured_repairs = 0 if bool(config.get("mock_mode")) else 2
    max_repair_attempts = max(0, int(configured_repairs))
    repair_fn = config.get("repair_translator") or config.get("translation_repair_caller") or translator

    def _issues(enriched: dict[str, Any], target: str) -> list[dict[str, Any]]:
        return _segment_issues(
            enriched, target, glossary=glossary, decisions=decisions, config=config,
            source_lang=source_lang, target_lang=target_lang,
        )

    best_targets: dict[int, str] = {}
    best_issues: dict[int, list[dict[str, Any]]] = {}
    best_ranks: dict[int, tuple[int, int]] = {}
    seen_candidates: dict[int, set[str]] = {}
    for index, enriched in pending:
        current = str(targets[index] or "")
        issues = _issues(enriched, current)
        best_targets[index] = current
        best_issues[index] = issues
        best_ranks[index] = _repair_rank(issues)
        seen_candidates[index] = {current}

    for attempt in range(1, max_repair_attempts + 1):
        repair_pending = [
            (index, enriched, best_issues.get(index, []))
            for index, enriched in pending if best_issues.get(index, [])
        ]
        if not repair_pending:
            break

        def _repair(item: tuple[int, dict[str, Any], list[dict[str, Any]]]) -> str:
            index, enriched, issues = item
            payload = {
                **enriched, "target_text": best_targets.get(index, ""),
                "current_target": best_targets.get(index, ""),
                "validation_issues": issues, "repair_attempt": attempt,
            }
            return invoke_tracked_callable(
                repair_fn, payload, glossary, project=project, phase="p6_translate",
                config=config, default_provider="repair_translator", default_model="translator",
            )

        repaired = run_bounded(_repair, repair_pending, config.get("provider_max_workers"))
        improved = False
        for (index, enriched, _previous_issues), tgt in zip(repair_pending, repaired):
            candidate = str(tgt or "")
            if candidate in seen_candidates.setdefault(index, set()):
                continue
            seen_candidates[index].add(candidate)
            candidate_issues = _issues(enriched, candidate)
            candidate_rank = _repair_rank(candidate_issues)
            if not best_issues.get(index) or candidate_rank < best_ranks.get(index, (10**9, 10**9)):
                best_targets[index] = candidate
                best_issues[index] = candidate_issues
                best_ranks[index] = candidate_rank
                targets[index] = candidate
                improved = True
        if not improved:
            break
    for index, target in best_targets.items():
        targets[index] = target
    return table_targets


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
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, str]]:
    """Send only QA-flagged/ambiguous blocks to an optional stronger translator."""
    if not pending_ids:
        return translated, None, {}

    def _semantic(segments: list[dict[str, Any]], decision_map: dict[str, str] | None = None) -> dict[str, Any]:
        return evaluate_semantic_qa(
            segments, source_language=source_lang, target_language=target_lang,
            config=config, project=project, phase="p6_translate",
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
        return translated, initial, {}

    def _ask(job: tuple[int, dict[str, Any], str, list[dict[str, Any]], list[dict[str, Any]]]) -> str:
        _index, enriched, current, det_issues, sem_issues = job
        payload = {
            **enriched, "target_text": current, "current_target": current,
            "validation_issues": det_issues + sem_issues, "repair_attempt": 1, "escalation": True,
        }
        try:
            return str(invoke_tracked_callable(
                escalation_fn, payload, glossary, project=project, phase="p6_translate",
                config=config, default_provider="escalation_translator",
                default_model=str(config.get("llm_strong_model") or "escalation_translator"),
            ))
        except BudgetExceededError:
            raise
        except Exception:  # noqa: BLE001 - escalation boundary fails closed to current candidate
            return ""

    results = run_bounded(_ask, jobs, config.get("provider_max_workers"))
    changed = False
    fallback_decisions: dict[str, str] = {}
    if fallback_mode:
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
            if candidate != current:
                translated[index]["target_text"] = candidate
                changed = True
            fallback_decisions[str(translated[index].get("segment_id") or "")] = candidate
        final = _semantic(translated, decisions) if (changed or fallback_decisions) else initial
        final_failed_ids = {
            str(issue.get("id") or "")
            for issue in final.get("issues", [])
            if issue.get("id")
        }
        verified_fallback = {
            sid: text for sid, text in fallback_decisions.items()
            if sid not in final_failed_ids
        }
        return translated, final, verified_fallback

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
        for index, _enriched, _current, det_issues, sem_issues, candidate, candidate_det in candidate_rows:
            sid = str(translated[index].get("segment_id") or "")
            candidate_sem = sem_by_id.get(sid, []) + global_sem
            current_rank = (*_repair_rank(det_issues), len(sem_issues))
            candidate_rank = (*_repair_rank(candidate_det), len(candidate_sem))
            if candidate_rank < current_rank:
                translated[index]["target_text"] = candidate
                changed = True
    final = _semantic(translated, decisions) if changed else initial
    return translated, final, {}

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


def _write_human_review(
    project: Path, translated: list[dict[str, Any]], flags: dict[str, list[str]],
) -> Path | None:
    from p0_core.review_tsv import write_review_tsv

    path = Path(project) / "project" / "review" / "p6_translate_human_review.tsv"
    if not flags:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    segments = [seg for seg in translated if str(seg.get("segment_id") or "") in flags]
    if not segments:
        return None
    statuses = {
        sid: ("needs_review", "; ".join(codes))
        for sid, codes in flags.items()
    }
    return write_review_tsv(path, segments, "p6_translate", statuses)


def _assemble_translated(
    items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
    targets: list[str | None], table_targets: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    translated: list[dict[str, Any]] = []
    for index, ((seg, seg_meta, _enriched), tgt) in enumerate(zip(items, targets)):
        entry = {
            **seg,
            "target_text": str(tgt or ""),
            "classification": seg_meta.get("classification", "translatable"),
            "protected_tokens": seg_meta.get("protected_tokens", []),
            "named_entities": seg_meta.get("named_entities", []),
            "glossary_hits": seg_meta.get("glossary_hits", {}),
        }
        if index in table_targets:
            entry["target_table"] = table_targets[index]
        translated.append(entry)
    return translated


def _load_source_segments(project: Path) -> dict[str, Any]:
    model = read_json(committed_artifact_path(project, "p3_document", "document_model.json"))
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


def translate(project: Path, out_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    rich = _load_source_segments(project)
    translator: TranslationProvider | None = config.get("translator")
    ctx = _prepare_context(project, config, rich)
    decisions, glossary = ctx["decisions"], ctx["glossary"]
    source_lang, target_lang = ctx["source_lang"], ctx["target_lang"]
    pre_analysis, pre_path = ctx["pre_analysis"], out_dir / "pre_translation.json"
    write_json(pre_path, pre_analysis)

    items, targets, pending, table_pending, provider_missing = _build_segments(
        rich, pre_analysis, decisions, translator, config, target_lang,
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
    _translate_prose_groups(pending, targets, translator, glossary, project, config)
    table_targets = _translate_unified_and_repair(
        pending, table_pending, targets, translator, glossary, project, config,
        source_lang, target_lang, decisions,
    )
    translated = _assemble_translated(items, targets, table_targets)
    pending_ids = {str(enriched.get("segment_id") or "") for _index, enriched in pending}
    enriched_by_id = {str(enriched.get("segment_id") or ""): enriched for _index, enriched in pending}
    escalation_fn = config.get("escalation_translator") or config.get("strong_translator")
    fallback_mode = str(config.get("human_review_fallback") or "human").strip().lower() == "strong"
    max_rounds = 3 if fallback_mode else 1
    semantic_qa: dict[str, Any] | None = None
    flags: dict[str, list[str]] = {}
    previous_flags: set[str] = set()
    base_decisions = decisions
    all_fallback_decisions: dict[str, str] = {}
    for attempt in range(max_rounds):
        translated, semantic_qa, fallback_round = _escalate_ambiguous(
            translated, pending_ids, enriched_by_id, glossary, base_decisions, project, config,
            source_lang, target_lang, escalation_fn, fallback_mode=fallback_mode,
            extra_flag_ids=previous_flags,
        )
        if fallback_round:
            all_fallback_decisions.update(fallback_round)
        flags = _unresolved_flags(
            translated, pending_ids, enriched_by_id, semantic_qa, glossary, base_decisions,
            config, source_lang, target_lang,
        )
        if not flags or not fallback_mode or not fallback_round or attempt + 1 >= max_rounds:
            break
        previous_flags = set(flags)
    if all_fallback_decisions and not flags:
        decisions = {**base_decisions, **all_fallback_decisions}
    staged_decisions_path: Path | None = None
    if all_fallback_decisions and not flags:
        staged_decisions_path = out_dir / "decisions_fallback.json"
        write_json(staged_decisions_path, decisions)
    human_review_path = _write_human_review(project, translated, flags)

    ctx_path = out_dir / "context.json"
    write_json(ctx_path, {
        "schema_version": 1, "glossary": glossary,
        "config_glossary": ctx["config_glossary"],
        "mined_glossary": ctx["mined_glossary"], "glossary_mining": ctx["mining_info"],
        "glossary_entries": pre_analysis["glossary_entries"], "style": pre_analysis["style"],
        "named_entities": pre_analysis["named_entities"],
        "source_lang": source_lang, "target_lang": target_lang,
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
        "human_review_path": str(human_review_path) if human_review_path is not None else "",
        "fallback_decisions": all_fallback_decisions,
        "staged_decisions_path": staged_decisions_path,
    }


__all__ = ["translate"]
