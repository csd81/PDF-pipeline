"""Shared bilingual sentence-aligned review TSV contract (10 columns)."""
from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.io_utils import write_text_atomic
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


def write_review_tsv(
    path: Path | str,
    segments: list[dict[str, Any]],
    stage: str,
    statuses: Mapping[str, tuple[str, str]],
) -> Path:
    target = Path(path)
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(REVIEW_TSV_COLUMNS)
    for seg in segments:
        sid = seg["segment_id"]
        status, comment = statuses.get(sid, ("failed", "missing_qa_status"))
        for row in align_sentences(seg):
            writer.writerow([
                row["alignment_id"],
                row["source_object_ids"],
                seg.get("page", ""),
                seg.get("section", ""),
                row["source_text"],
                row["target_text"],
                stage,
                status,
                comment,
                seg.get("proposed_target_text", ""),
            ])
    write_text_atomic(target, buf.getvalue())
    return target


__all__ = [
    "REVIEW_TSV_COLUMNS",
    "align_sentences",
    "review_candidates_path",
    "review_paths",
    "review_tsv_path",
    "row_segment_ids",
    "segment_statuses",
    "sentence_order",
    "split_sentences",
    "write_review_tsv",
]
