"""Contiguous prose assembly, segment tagging, and bounded group translation."""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

from core.progress import ProgressCallback, notify_progress
from core.protocols import TranslationProvider
from core.schema import kind_group
from core.execution import invoke_tracked_callable, run_bounded

_SEG_TAG_RE = re.compile(r"\[\[SEG(\d+)\]\](.*?)\[\[/SEG\1\]\]", re.DOTALL)
_SEG_MARKER_RE = re.compile(r"\[\[SEG\d+\]\]|\[\[/SEG\d+\]\]")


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


def _combined_kb_rules(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-segment KB rule hints into one bounded group payload."""
    dnt: list[dict[str, Any]] = []
    false_friends: list[dict[str, Any]] = []
    domain_rules: list[dict[str, Any]] = []
    variant_map: dict[str, tuple[str, list[str]]] = {}
    triggered_style: list[dict[str, Any]] = []
    global_style: list[dict[str, Any]] = []
    seen_dnt: set[str] = set()
    seen_ff: set[tuple[str, str, str]] = set()
    seen_dr: set[tuple[str, str, tuple[str, ...]]] = set()
    seen_style: set[tuple[str, str, str, bool]] = set()
    for seg in segments:
        hints = seg.get("kb_rules")
        if not isinstance(hints, dict):
            continue
        for entry in hints.get("dnt") or []:
            if isinstance(entry, dict):
                term = str(entry.get("term") or "")
                normalized = dict(entry)
            else:
                term = str(entry or "")
                normalized = {"term": term, "hyphenate_suffix": False}
            key_dnt = term.casefold()
            if term and key_dnt not in seen_dnt:
                seen_dnt.add(key_dnt)
                dnt.append(normalized)
        for item in hints.get("false_friends") or []:
            if not isinstance(item, dict):
                continue
            key = (str(item.get("term") or ""), str(item.get("avoid") or ""), str(item.get("use") or ""))
            if any(key) and key not in seen_ff:
                seen_ff.add(key)
                false_friends.append(dict(item))
        for item in hints.get("domain_rules") or []:
            if not isinstance(item, dict):
                continue
            kw = tuple(str(k) for k in (item.get("context_keywords") or ()))
            key_dr = (str(item.get("term") or ""), str(item.get("use") or ""), kw)
            if key_dr[0] and key_dr not in seen_dr:
                seen_dr.add(key_dr)
                domain_rules.append(dict(item))
        for item in hints.get("accepted_variants") or []:
            if not isinstance(item, dict):
                continue
            term = str(item.get("term") or "")
            if not term:
                continue
            vkey = term.casefold()
            label, allowed = variant_map.setdefault(vkey, (term, []))
            for var in item.get("allow") or ():
                vtext = str(var or "")
                if vtext and vtext not in allowed:
                    allowed.append(vtext)
        for item in hints.get("style_rules") or []:
            if not isinstance(item, dict):
                continue
            trigger = str(item.get("trigger") or "")
            key = (
                trigger,
                str(item.get("avoid") or ""),
                str(item.get("prefer") or ""),
                bool(item.get("is_regex")),
            )
            if any(key) and key not in seen_style:
                seen_style.add(key)
                (triggered_style if trigger else global_style).append(dict(item))
    accepted_variants = [{"term": lbl, "allow": alw} for lbl, alw in variant_map.values()]
    return {
        "dnt": dnt,
        "false_friends": false_friends,
        "domain_rules": domain_rules,
        "accepted_variants": accepted_variants,
        "style_rules": (triggered_style + global_style)[:5],
    }


def assemble_prose_groups(
    pending: list[tuple[int, dict[str, Any]]],
) -> list[list[tuple[int, dict[str, Any]]]]:
    """Group consecutive pending paragraph segments that continue a sentence or block."""
    groups: list[list[tuple[int, dict[str, Any]]]] = []
    current: list[tuple[int, dict[str, Any]]] = []
    for index, enriched in pending:
        if not _is_prose_segment(enriched):
            if current:
                groups.append(current)
                current = []
            continue
        if current and (index != current[-1][0] + 1 or not _should_stitch(current[-1][1], enriched)):
            groups.append(current)
            current = []
        current.append((index, enriched))
    if current:
        groups.append(current)
    return groups


def parse_tagged_translation(text: str, count: int) -> list[str] | None:
    """Extract ordered per-segment translations from [[SEG#]]...[[/SEG#]] tags."""
    matches = list(_SEG_TAG_RE.finditer(text))
    if len(matches) != count:
        return None
    if _SEG_TAG_RE.sub("", text).strip():
        return None
    parts = {match.group(1): match.group(2).strip() for match in matches}
    ordered = [parts.get(str(i), "") for i in range(count)]
    if any(not part or _SEG_MARKER_RE.search(part) for part in ordered):
        return None
    return ordered


def _translate_single_segment(
    translator: TranslationProvider,
    enriched: dict[str, Any],
    glossary: dict[str, str],
    *,
    project: Path,
    config: dict[str, Any],
) -> str:
    return str(
        invoke_tracked_callable(
            translator,
            enriched,
            glossary,
            project=project,
            phase="translate",
            config=config,
            default_provider="translator",
            default_model="translator",
        )
    )


def translate_prose_groups(
    pending: list[tuple[int, dict[str, Any]]],
    targets: list[str | None],
    translator: TranslationProvider | None,
    glossary: dict[str, str],
    project: Path,
    config: dict[str, Any],
    *,
    progress: ProgressCallback | None = None,
) -> None:
    """Translate assembled prose groups with segment tags and per-segment fallback."""
    if not callable(translator) or not pending:
        return
    active_translator: TranslationProvider = translator
    groups = assemble_prose_groups(pending)
    if not groups:
        return
    total_groups = len(groups)
    total_segments = sum(len(group) for group in groups)
    progress_lock = threading.Lock()
    completed_groups = 0
    completed_segments = 0
    notify_progress(
        progress,
        f"Prose translation started: {total_segments} segment(s) in {total_groups} group(s)",
    )

    def _record_group_progress(group_size: int) -> None:
        nonlocal completed_groups, completed_segments
        with progress_lock:
            completed_groups += 1
            completed_segments += group_size
            done_groups = completed_groups
            done_segments = completed_segments
        notify_progress(
            progress,
            f"Prose translation: {done_groups}/{total_groups} group(s), "
            f"{done_segments}/{total_segments} segment(s) done",
        )

    def _translate_group(group: list[tuple[int, dict[str, Any]]]) -> dict[int, str]:
        result: dict[int, str]
        if len(group) == 1:
            index, enriched = group[0]
            result = {
                index: _translate_single_segment(
                    active_translator, enriched, glossary, project=project, config=config,
                )
            }
            _record_group_progress(len(group))
            return result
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
        segments = [seg for _, seg in group]
        protected = [token for seg in segments for token in seg.get("protected_tokens") or []]
        entities = [name for seg in segments for name in seg.get("named_entities") or []]
        hits = {key: value for seg in segments for key, value in (seg.get("glossary_hits") or {}).items()}
        contexts = [seg.get("adjacent_context") or {} for seg in segments]
        context = {k: v for k, v in contexts[0].items() if k.startswith("prev_")}
        context.update({k: v for k, v in contexts[-1].items() if k.startswith("next_")})
        context["cross_page_continuation"] = any(c.get("cross_page_continuation") for c in contexts)
        payload = {
            **base,
            "source_text": "\n".join(tagged_parts),
            "text": "\n".join(tagged_parts),
            "protected_tokens": protected + marker_tokens,
            "named_entities": list(dict.fromkeys(entities)),
            "glossary_hits": hits,
            "kb_rules": _combined_kb_rules(segments),
            "adjacent_context": context,
        }
        try:
            translated = str(
                invoke_tracked_callable(
                    active_translator,
                    payload,
                    glossary,
                    project=project,
                    phase="translate",
                    config=config,
                    default_provider="translator",
                    default_model="translator",
                )
            )
        except KeyError:
            translated = ""
        parts = parse_tagged_translation(translated, len(group))
        if parts is None:
            result = {
                index: _translate_single_segment(active_translator, enriched, glossary, project=project, config=config)
                for index, enriched in group
            }
        else:
            result = {group[pos][0]: parts[pos] for pos in range(len(group))}
        _record_group_progress(len(group))
        return result

    results = run_bounded(_translate_group, groups, config.get("provider_max_workers"))
    for result in results:
        for index, target in result.items():
            targets[index] = target


__all__ = [
    "assemble_prose_groups",
    "parse_tagged_translation",
    "translate_prose_groups",
]
