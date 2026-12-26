"""Shared bilingual sentence-aligned review TSV contract (10 columns)."""
from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from core.io_utils import read_tsv_rows, write_tsv_rows
from pipeline.pre_translation import mask_protected

REVIEW_TSV_COLUMNS = (
    "alignment_id",
    "source_object_ids",
    "page",
    "section",
    "source_text",
    "target_text",
    "stage",
    "qa_status",
    "review_comment",
    "proposed_target_text",
)

_SENTENCE_END_RE = re.compile(r"[.!?]+[\"')\]]*(?=\s+|$)")


def review_tsv_path(project: Path | str) -> Path:
    """Canonical path of the human-review TSV for a project workspace."""
    return Path(project) / "project" / "review" / "translate_human_review.tsv"


def review_candidates_path(project: Path | str) -> Path:
    """Canonical path of the review candidates sidecar for a project workspace."""
    return Path(project) / "project" / "review" / "translate_candidates.json"


def review_paths(project: Path | str) -> tuple[Path, Path]:
    """Return (review TSV path, candidates sidecar path) for a project workspace."""
    return review_tsv_path(project), review_candidates_path(project)


def row_segment_ids(row: Mapping[str, Any]) -> list[str]:
    """Extract deduplicated source segment IDs from a review TSV row."""
    ids = [
        part.strip()
        for part in str(row.get("source_object_ids") or "").split(",")
        if part.strip()
    ]
    if not ids and row.get("alignment_id"):
        prefix = str(row["alignment_id"]).split(":", 1)[0].strip()
        if prefix:
            ids = [prefix]
    return list(dict.fromkeys(ids))


def sentence_order(row: Mapping[str, Any]) -> int:
    """Return the 1-based sentence index from alignment_id ('<id>:s<N>'), or 0."""
    aid = str(row.get("alignment_id") or "")
    if ":s" in aid:
        suffix = aid.rsplit(":s", 1)[1].strip()
        if suffix.isdigit():
            return int(suffix)
    return 0


def split_sentences(text: Any) -> list[str]:
    """Lossless sentence spans that never split inside protected tokens."""
    raw = str(text or "")
    if not raw.strip():
        return []
    masked = mask_protected(raw)
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(masked):
        if match.start() < start:
            continue
        chunk = raw[start:match.end()].strip()
        if chunk:
            sentences.append(chunk)
        start = match.end()
    tail = raw[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [raw.strip()]


def align_sentences(seg: Mapping[str, Any]) -> list[dict[str, str]]:
    """Align source and target sentences one-to-one; fall back to one segment row."""
    sid = str(seg.get("segment_id") or "")
    source_text = str(seg.get("source_text") or "")
    target_text = str(seg.get("target_text") or "")
    src = split_sentences(source_text)
    tgt = split_sentences(target_text)
    if len(src) == len(tgt) and src:
        pairs = list(zip(src, tgt))
    else:
        pairs = [(source_text.strip(), target_text.strip())]
    return [
        {
            "alignment_id": f"{sid}:s{index}",
            "source_object_ids": sid,
            "source_text": src_text,
            "target_text": tgt_text,
        }
        for index, (src_text, tgt_text) in enumerate(pairs, 1)
    ]


BITEXT_COLUMNS = (
    "segment_id",
    "page",
    "section",
    "source_text",
    "target_text",
)


def write_bitext_tsv(path: Path | str, segments: list[dict[str, Any]]) -> Path:
    """Write the project-local source/target bitext artifact."""
    target = Path(path)
    rows = [
        [
            str(seg.get("segment_id") or ""),
            seg.get("page", ""),
            str(seg.get("section") or ""),
            str(seg.get("source_text") or ""),
            str(seg.get("target_text") or ""),
        ]
        for seg in segments
        if isinstance(seg, dict)
    ]
    return write_tsv_rows(target, BITEXT_COLUMNS, rows)


def segment_statuses(
    segments: list[dict[str, Any]],
    validator_report: Mapping[str, Any],
    qa_report: Mapping[str, Any],
) -> dict[str, tuple[str, str]]:
    """Derive per-segment TSV QA status/comment after validator and QA have run."""
    by_id: dict[str, list[str]] = {}
    global_codes: list[str] = []
    for report in (validator_report, qa_report):
        for issue in report.get("issues") or []:
            if not isinstance(issue, Mapping):
                continue
            code = str(issue.get("code") or "issue")
            sid = issue.get("id")
            if sid:
                by_id.setdefault(str(sid), []).append(code)
            else:
                global_codes.append(code)
    doc_passed = bool(validator_report.get("passed") and qa_report.get("passed"))
    statuses: dict[str, tuple[str, str]] = {}
    for seg in segments:
        sid = seg["segment_id"]
        codes = by_id.get(str(sid), [])
        if codes:
            statuses[sid] = ("failed", "; ".join(sorted(dict.fromkeys(codes))))
        elif not doc_passed:
            statuses[sid] = ("failed", "; ".join(sorted(dict.fromkeys(global_codes))) or "document_gate_failed")
        else:
            statuses[sid] = ("passed", "")
    return statuses


def build_review_rows(
    segments: list[dict[str, Any]],
    stage: str,
    statuses: Mapping[str, tuple[str, str]],
    *,
    source_language: str = "en",
    target_language: str = "hu",
    terminology_dir: Path | str | None = None,
) -> list[list[Any]]:
    """Build review TSV rows, marking clean sibling sentences of multi-sentence segments."""
    from pipeline.validator_api import validate_candidate_text

    rows_out: list[list[Any]] = []
    for seg in segments:
        sid = seg["segment_id"]
        status, comment = statuses.get(sid, ("failed", "missing_qa_status"))
        aligned = align_sentences(seg)
        seg_glossary = seg.get("glossary_hits") if isinstance(seg.get("glossary_hits"), Mapping) else {}
        for row in aligned:
            row_status = status
            row_comment = comment
            if len(aligned) > 1 and status == "needs_review":
                src_lower = row["source_text"].lower()
                row_glossary = {
                    term: val for term, val in seg_glossary.items()
                    if str(term).lower() in src_lower
                }
                rep = validate_candidate_text(
                    segment_id=sid,
                    source_text=row["source_text"],
                    candidate_text=row["target_text"],
                    source_language=source_language,
                    target_language=target_language,
                    glossary=row_glossary,
                    terminology_dir=terminology_dir,
                )
                if rep["passed"]:
                    row_status = "passed"
                    row_comment = ""
            rows_out.append([
                row["alignment_id"],
                row["source_object_ids"],
                seg.get("page", ""),
                seg.get("section", ""),
                row["source_text"],
                row["target_text"],
                stage,
                row_status,
                row_comment,
                seg.get("proposed_target_text", ""),
            ])
    return rows_out


def write_review_tsv(
    path: Path | str,
    segments: list[dict[str, Any]],
    stage: str,
    statuses: Mapping[str, tuple[str, str]],
    *,
    source_language: str = "en",
    target_language: str = "hu",
    terminology_dir: Path | str | None = None,
) -> Path:
    target = Path(path)
    rows = build_review_rows(
        segments, stage, statuses,
        source_language=source_language,
        target_language=target_language,
        terminology_dir=terminology_dir,
    )
    return write_tsv_rows(target, REVIEW_TSV_COLUMNS, rows)


def _read_review_rows(path: Path) -> list[dict[str, str]]:
    return read_tsv_rows(path, REVIEW_TSV_COLUMNS, id_column="alignment_id")


def merge_review_proposals(target: Path | str, source: Path | str | None) -> Path:
    """Carry saved proposal columns from a prior review TSV into a regenerated TSV.

    Proposals are matched by ``alignment_id`` and only fill rows whose proposal is
    currently empty, so newly saved values in ``target`` always win.
    """
    target_path = Path(target)
    if source is None:
        return target_path
    source_path = Path(source)
    if not source_path.is_file() or not target_path.is_file():
        return target_path
    try:
        if source_path.resolve() == target_path.resolve():
            return target_path
    except OSError:
        return target_path
    source_proposals = {
        row["alignment_id"]: row["proposed_target_text"]
        for row in _read_review_rows(source_path)
        if row.get("proposed_target_text", "").strip()
    }
    if not source_proposals:
        return target_path
    rows = _read_review_rows(target_path)
    changed = False
    for row in rows:
        if str(row.get("proposed_target_text") or "").strip():
            continue
        proposal = source_proposals.get(row["alignment_id"], "")
        if proposal:
            row["proposed_target_text"] = proposal
            changed = True
    if not changed:
        return target_path
    write_tsv_rows(
        target_path,
        REVIEW_TSV_COLUMNS,
        [[str(row.get(col) or "") for col in REVIEW_TSV_COLUMNS] for row in rows],
    )
    return target_path


def resolve_segment_proposals(
    rows: Iterable[Mapping[str, str]],
) -> tuple[dict[str, str], set[str]]:
    """Join complete per-segment proposals in sentence order; return (resolved, cleared_ids)."""
    by_seg: dict[str, list[Mapping[str, str]]] = {}
    for row in rows:
        for sid in row_segment_ids(row):
            by_seg.setdefault(sid, []).append(row)

    resolved: dict[str, str] = {}
    cleared: set[str] = set()
    for sid, seg_rows in by_seg.items():
        ordered = sorted(seg_rows, key=sentence_order)
        has_proposal = any(str(r.get("proposed_target_text") or "").strip() for r in ordered)
        unresolved_flagged = any(
            not str(r.get("proposed_target_text") or "").strip()
            and str(r.get("qa_status") or "").strip().casefold() not in {"", "passed"}
            for r in ordered
        )
        if ordered and has_proposal and not unresolved_flagged:
            parts = [
                str(r.get("proposed_target_text") or "").strip()
                or str(r.get("target_text") or "").strip()
                for r in ordered
            ]
            if all(parts):
                resolved[sid] = " ".join(parts)
                continue
        if not has_proposal or unresolved_flagged:
            cleared.add(sid)
    return resolved, cleared


def issues_by_segment(*reports: Mapping[str, Any] | None) -> dict[str, list[str]]:
    """Collect deduplicated issue codes keyed by segment ID across gate reports."""
    found: dict[str, list[str]] = {}
    for report in reports:
        if not isinstance(report, Mapping):
            continue
        for issue in report.get("issues") or ():
            if not isinstance(issue, Mapping):
                continue
            code = str(issue.get("code") or "translation_issue")
            ids = [str(issue["id"])] if issue.get("id") else []
            raw_ids = issue.get("ids")
            if isinstance(raw_ids, list):
                ids.extend(str(item) for item in raw_ids if item)
            for sid in ids:
                if code not in found.setdefault(sid, []):
                    found[sid].append(code)
    return found


def failed_segment_ids(report: Mapping[str, Any] | None) -> set[str]:
    """Return all segment IDs referenced by issues in a gate report."""
    return set(issues_by_segment(report))


def _merge_preserved_review_tsv(
    path: Path,
    segments: list[dict[str, Any]],
    flags: Mapping[str, list[str]],
    statuses: Mapping[str, tuple[str, str]],
    *,
    stage: str,
    source_language: str,
    target_language: str,
    terminology_dir: Path | str | None,
) -> Path | None:
    kept_rows: list[dict[str, str]] = []
    existing_ids: set[str] = set()
    seg_by_id = {str(seg.get("segment_id") or ""): seg for seg in segments}
    with path.open(encoding="utf-8", newline="") as handle:
        existing_rows = list(csv.DictReader(handle, delimiter="\t"))
    proposed_segments = {
        sid
        for existing in existing_rows
        if str(existing.get("proposed_target_text") or "").strip()
        for sid in row_segment_ids(existing)
    }
    for row in existing_rows:
        aid = str(row.get("alignment_id") or "")
        if not aid:
            continue
        seg_ids = row_segment_ids(row)
        has_proposal = bool(str(row.get("proposed_target_text") or "").strip())
        still_flagged = any(sid in flags for sid in seg_ids)
        if not has_proposal and not still_flagged and not any(sid in proposed_segments for sid in seg_ids):
            continue
        if still_flagged and not has_proposal:
            cur_seg = seg_by_id.get(seg_ids[0] if seg_ids else "")
            if cur_seg is not None and len(align_sentences(cur_seg)) == 1:
                row["target_text"] = str(cur_seg.get("target_text") or row.get("target_text") or "")
            row["qa_status"] = "needs_review"
            row["review_comment"] = "; ".join(
                dict.fromkeys(code for sid in seg_ids for code in flags.get(sid, ()))
            )
        existing_ids.add(aid)
        kept_rows.append({col: str(row.get(col) or "") for col in REVIEW_TSV_COLUMNS})
    missing = [
        seg for seg in segments
        if all(row["alignment_id"] not in existing_ids for row in align_sentences(seg))
    ]
    missing_rows = build_review_rows(
        missing, stage, statuses,
        source_language=source_language,
        target_language=target_language,
        terminology_dir=terminology_dir,
    ) if missing else []
    if not kept_rows and not missing_rows:
        path.unlink(missing_ok=True)
        return None
    all_rows = [
        *[[r.get(col, "") for col in REVIEW_TSV_COLUMNS] for r in kept_rows],
        *missing_rows,
    ]
    return write_tsv_rows(path, REVIEW_TSV_COLUMNS, all_rows)


def write_human_review(
    project: Path,
    segments: list[dict[str, Any]],
    flags: Mapping[str, list[str]],
    *,
    stage: str = "translate",
    config: Mapping[str, Any] | None = None,
    preserve: bool = False,
    fallback_all_on_doc_issue: bool = False,
) -> Path | None:
    """Write, update, or clear ``project/review/translate_human_review.tsv``."""
    from core.config import RuntimeConfig

    path = review_tsv_path(project)
    cfg = config or {}
    rt = RuntimeConfig.from_mapping(cfg)
    selected = [seg for seg in segments if str(seg.get("segment_id") or "") in flags]
    statuses = {
        sid: ("needs_review", "; ".join(dict.fromkeys(codes)))
        for sid, codes in flags.items()
        if sid != "<document>"
    }
    if not selected and fallback_all_on_doc_issue and flags:
        doc_codes = flags.get("<document>") or [
            c for codes in flags.values() for c in codes
        ] or ["translation_review_required"]
        selected = [seg for seg in segments if str(seg.get("segment_id") or "").strip()]
        statuses = {
            str(seg["segment_id"]): ("needs_review", "; ".join(dict.fromkeys(doc_codes)))
            for seg in selected
        }
    if preserve and path.is_file():
        return _merge_preserved_review_tsv(
            path, selected, flags, statuses,
            stage=stage,
            source_language=rt.source_language,
            target_language=rt.target_language,
            terminology_dir=cfg.get("terminology_dir"),
        )
    if not flags or not selected:
        if not preserve:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_review_tsv(
        path, selected, stage, statuses,
        source_language=rt.source_language,
        target_language=rt.target_language,
        terminology_dir=cfg.get("terminology_dir"),
    )


__all__ = [
    "BITEXT_COLUMNS",
    "REVIEW_TSV_COLUMNS",
    "align_sentences",
    "build_review_rows",
    "failed_segment_ids",
    "issues_by_segment",
    "merge_review_proposals",
    "review_candidates_path",
    "resolve_segment_proposals",
    "review_paths",
    "review_tsv_path",
    "row_segment_ids",
    "segment_statuses",
    "sentence_order",
    "split_sentences",
    "write_bitext_tsv",
    "write_human_review",
    "write_review_tsv",
]
