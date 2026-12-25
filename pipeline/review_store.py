"""SSOT store reading review TSV + translation metadata with atomic locked saves."""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from core.concurrency import locked_path
from pipeline.decisions import decisions_file
from core.io_utils import read_json, write_json, write_text_atomic
from pipeline.phase_helpers import resolve_translation_path
from pipeline.pre_translation import extract_named_entities, extract_protected_tokens
from pipeline.review_tsv import (
    REVIEW_TSV_COLUMNS, review_candidates_path, review_tsv_path,
    row_segment_ids, sentence_order, split_sentences,
)
from pipeline.rule_distiller import KnowledgeDB
from pipeline.validator_api import validate_candidate_text


def default_review_tsv(project: Path | str) -> Path:
    root = Path(project)
    candidates = (
        review_tsv_path(root),
        root / "project" / "artifacts" / "translate" / "review.tsv",
        root / "project" / "artifacts" / "translate" / "final_approved.tsv",
    )
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def _parse_issue_codes(comment: str) -> list[str]:
    return [part.strip() for part in str(comment or "").split(";") if part.strip()]


_NON_DETERMINISTIC_ISSUE_CODES = frozenset({
    "semantic_evaluator_issue",
    "semantic_evaluator_failed",
    "semantic_evaluator_invalid",
    "semantic_evaluator_mismatch",
    "semantic_evaluator_missing",
    "reverse_translation_mismatch",
    "semantic_length_truncation",
    "semantic_length_expansion",
    "untranslated_source_copy",
})


class ReviewStore:
    """Thread- and process-safe store backed directly by the 10-column review TSV."""

    def __init__(
        self,
        project: Path | str | None = None,
        *,
        tsv_path: Path | str | None = None,
        candidates_path: Path | str | None = None,
        knowledge_db: KnowledgeDB | None = None,
    ) -> None:
        self.project: Path | None = Path(project).resolve() if project is not None else None
        if tsv_path is not None:
            self.tsv_path: Path | None = Path(tsv_path).resolve()
        elif self.project is not None:
            self.tsv_path = default_review_tsv(self.project)
        else:
            self.tsv_path = None
        self.candidates_path: Path | None = (
            Path(candidates_path).resolve()
            if candidates_path is not None
            else (
                self._resolve_candidates_path(self.project)
                if self.project is not None
                else None
            )
        )
        self._translation_path: Path | None = (
            self._resolve_translation_path(self.project)
            if self.project is not None
            else None
        )
        self._snapshots_dir: Path | None = (
            self._resolve_snapshots_dir(self.project)
            if self.project is not None
            else None
        )
        self.knowledge_db = knowledge_db or KnowledgeDB()

    @staticmethod
    def _resolve_candidates_path(project: Path) -> Path:
        return review_candidates_path(project)

    @staticmethod
    def _resolve_translation_path(project: Path) -> Path:
        return resolve_translation_path(project)

    @staticmethod
    def _resolve_snapshots_dir(project: Path) -> Path:
        return project / "project" / "artifacts" / "ingest" / "snapshots"

    def read_rows(self) -> list[dict[str, str]]:
        if self.tsv_path is None or not self.tsv_path.is_file():
            return []
        with self.tsv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            rows: list[dict[str, str]] = []
            for raw in reader:
                row = {col: str(raw.get(col) or "") for col in REVIEW_TSV_COLUMNS}
                if row["alignment_id"].strip():
                    rows.append(row)
            return rows

    def write_rows(self, rows: list[dict[str, str]]) -> None:
        if self.tsv_path is None:
            raise ValueError("No workspace loaded. Upload or open a project first.")
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
        writer.writerow(REVIEW_TSV_COLUMNS)
        for row in rows:
            writer.writerow([str(row.get(col) or "") for col in REVIEW_TSV_COLUMNS])
        write_text_atomic(self.tsv_path, buf.getvalue())

    def _load_translation_meta(self) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        default_meta = {"source_language": "en", "target_language": "hu", "glossary": {}}
        if self._translation_path is None or not self._translation_path.is_file():
            return {}, default_meta
        try:
            doc = read_json(self._translation_path)
        except (OSError, ValueError):
            return {}, default_meta
        if not isinstance(doc, dict):
            return {}, default_meta
        segments = doc.get("segments") or []
        by_id: dict[str, dict[str, Any]] = {}
        ordered_ids: list[str] = []
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            sid = str(seg.get("segment_id") or "")
            if sid:
                by_id[sid] = seg
                ordered_ids.append(sid)
        for idx, sid in enumerate(ordered_ids):
            prev_seg = by_id[ordered_ids[idx - 1]] if idx > 0 else None
            next_seg = by_id[ordered_ids[idx + 1]] if idx + 1 < len(ordered_ids) else None
            by_id[sid] = {
                **by_id[sid],
                "_prev_source": str(prev_seg.get("source_text") or "") if prev_seg else "",
                "_prev_target": str(prev_seg.get("target_text") or "") if prev_seg else "",
                "_next_source": str(next_seg.get("source_text") or "") if next_seg else "",
                "_next_target": str(next_seg.get("target_text") or "") if next_seg else "",
            }
        meta = {
            "source_language": str(doc.get("source_language") or "en"),
            "target_language": str(doc.get("target_language") or "hu"),
            "glossary": dict(doc.get("glossary") or {}),
        }
        return by_id, meta

    def _load_candidates(self) -> dict[str, list[dict[str, str]]]:
        if self.candidates_path is None or not self.candidates_path.is_file():
            return {}
        try:
            raw = read_json(self.candidates_path)
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        normalized: dict[str, list[dict[str, str]]] = {}
        for key, items in raw.items():
            if not isinstance(items, list):
                continue
            entries: list[dict[str, str]] = []
            for idx, item in enumerate(items, 1):
                if isinstance(item, str) and item.strip():
                    entries.append({"label": f"Candidate {idx}", "text": item})
                elif isinstance(item, dict) and str(item.get("text") or "").strip():
                    entries.append({
                        "label": str(item.get("label") or f"Candidate {idx}"),
                        "text": str(item["text"]),
                    })
            if entries:
                normalized[str(key)] = entries
        return normalized

    def _primary_segment_id(self, row: dict[str, str]) -> str:
        ids = row_segment_ids(row)
        return ids[0] if ids else row["alignment_id"].split(":")[0]

    def save_candidate(self, alignment_id: str, label: str, text: str) -> None:
        if self.candidates_path is None:
            raise ValueError("No workspace loaded. Upload or open a project first.")
        cleaned = str(text or "").strip()
        if not cleaned:
            return
        with locked_path(self.candidates_path):
            raw: dict[str, Any] = {}
            if self.candidates_path.is_file():
                try:
                    loaded = read_json(self.candidates_path)
                    if isinstance(loaded, dict):
                        raw = loaded
                except (OSError, ValueError):
                    raw = {}
            entries = list(raw.get(alignment_id) or [])
            if not any(
                (isinstance(e, dict) and str(e.get("text") or "").strip() == cleaned)
                or (isinstance(e, str) and e.strip() == cleaned)
                for e in entries
            ):
                entries.append({"label": label, "text": cleaned})
            raw[alignment_id] = entries
            self.candidates_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(self.candidates_path, raw, compact=False)

    def page_snapshot_path(self, page: int) -> Path | None:
        if page < 1 or self._snapshots_dir is None:
            return None
        candidate = self._snapshots_dir / f"page_{page:03d}.png"
        return candidate if candidate.is_file() else None

    def get_queue(self) -> dict[str, Any]:
        rows = self.read_rows()
        issue_counts: dict[str, int] = {}
        pages: set[int] = set()
        items: list[dict[str, Any]] = []
        resolved = 0
        for row in rows:
            proposed = row["proposed_target_text"].strip()
            is_resolved = bool(proposed)
            if is_resolved:
                resolved += 1
            codes = _parse_issue_codes(row["review_comment"])
            for code in codes:
                issue_counts[code] = issue_counts.get(code, 0) + 1
            try:
                page_no = int(row["page"])
                if page_no > 0:
                    pages.add(page_no)
            except ValueError:
                page_no = 0
            items.append({
                "alignment_id": row["alignment_id"],
                "source_object_ids": row["source_object_ids"],
                "page": page_no,
                "section": row["section"],
                "stage": row["stage"],
                "qa_status": row["qa_status"],
                "issues": codes,
                "resolved": is_resolved,
                "source_preview": row["source_text"][:100],
            })
        return {
            "workspace_loaded": self.project is not None,
            "project": str(self.project) if self.project is not None else "",
            "tsv_path": str(self.tsv_path) if self.tsv_path is not None else "",
            "total": len(items),
            "resolved": resolved,
            "pending": len(items) - resolved,
            "issue_counts": dict(sorted(issue_counts.items())),
            "pages": sorted(pages),
            "items": items,
        }

    def get_item(self, alignment_id: str) -> dict[str, Any] | None:
        rows = self.read_rows()
        target_row = next((r for r in rows if r["alignment_id"] == alignment_id), None)
        if target_row is None:
            return None
        by_id, doc_meta = self._load_translation_meta()
        candidates_map = self._load_candidates()

        primary_seg_id = self._primary_segment_id(target_row)
        seg = by_id.get(primary_seg_id, {})
        source_text = target_row["source_text"]
        target_text = target_row["target_text"]
        proposed = target_row["proposed_target_text"]

        protected = seg.get("protected_tokens") or extract_protected_tokens(source_text)
        named_entities = seg.get("named_entities") or extract_named_entities(source_text)
        glossary_hits = seg.get("glossary_hits") or {}
        if not glossary_hits and doc_meta["glossary"]:
            src_lower = source_text.lower()
            glossary_hits = {
                term: val
                for term, val in doc_meta["glossary"].items()
                if term.lower() in src_lower
            }

        candidates: list[dict[str, str]] = [{"label": "Current Draft", "text": target_text}]
        seen_texts = {target_text.strip()}
        row_sentence_idx = sentence_order(target_row)
        for key in (alignment_id, primary_seg_id):
            for cand in candidates_map.get(key, ()):
                cand_text = str(cand.get("text") or "")
                # Paragraph-level candidates keyed by the primary segment must be
                # projected to the selected review sentence row.
                if key == primary_seg_id and key != alignment_id and row_sentence_idx > 0:
                    sentences = split_sentences(cand_text)
                    if row_sentence_idx > len(sentences):
                        continue
                    cand_text = sentences[row_sentence_idx - 1]
                if cand_text.strip() not in seen_texts:
                    candidates.append({**cand, "text": cand_text})
                    seen_texts.add(cand_text.strip())
        if proposed.strip() and proposed.strip() not in seen_texts:
            candidates.append({"label": "Saved Proposal", "text": proposed})

        try:
            page_no = int(target_row["page"])
        except ValueError:
            page_no = 0

        return {
            **target_row,
            "page": page_no,
            "primary_segment_id": primary_seg_id,
            "issues": _parse_issue_codes(target_row["review_comment"]),
            "resolved": bool(proposed.strip()),
            "source_language": doc_meta["source_language"],
            "target_language": doc_meta["target_language"],
            "protected_tokens": protected,
            "named_entities": named_entities,
            "glossary_hits": glossary_hits,
            "candidates": candidates,
            "context": {
                "prev_source": seg.get("_prev_source", ""),
                "prev_target": seg.get("_prev_target", ""),
                "next_source": seg.get("_next_source", ""),
                "next_target": seg.get("_next_target", ""),
            },
            "has_page_snapshot": self.page_snapshot_path(page_no) is not None,
        }

    def save_proposal(self, alignment_id: str, proposed_target_text: str) -> dict[str, Any]:
        """Atomically update proposed_target_text for alignment_id in the review TSV."""
        if self.project is None or self.tsv_path is None:
            raise ValueError("No workspace loaded. Upload or open a project first.")
        with locked_path(self.tsv_path):
            rows = self.read_rows()
            found = False
            cleaned = str(proposed_target_text or "").replace("\t", " ").replace("\r", "").strip()
            for row in rows:
                if row["alignment_id"] == alignment_id:
                    row["proposed_target_text"] = cleaned
                    found = True
                    break
            if not found:
                raise KeyError(f"Unknown alignment_id: {alignment_id!r}")
            self.write_rows(rows)
        item = self.get_item(alignment_id)
        assert item is not None
        return item

    def export_decisions_json(self) -> dict[str, Any]:
        """Export resolved TSV proposals into decisions.json (merges with existing)."""
        if self.project is None or self.tsv_path is None:
            raise ValueError("No workspace loaded. Upload or open a project first.")
        rows = self.read_rows()
        by_seg: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            for sid in row_segment_ids(row):
                by_seg.setdefault(sid, []).append(row)

        updates: dict[str, str] = {}
        cleared: set[str] = set()
        for sid, seg_rows in by_seg.items():
            ordered = sorted(seg_rows, key=sentence_order)
            has_proposal = any(r["proposed_target_text"].strip() for r in ordered)
            unresolved_flagged = any(
                not r["proposed_target_text"].strip()
                and str(r.get("qa_status") or "").strip().casefold() not in {"", "passed"}
                for r in ordered
            )
            if ordered and has_proposal and not unresolved_flagged:
                parts = [
                    r["proposed_target_text"].strip() or r["target_text"].strip()
                    for r in ordered
                ]
                if all(parts):
                    updates[sid] = " ".join(parts)
                    continue
            if not has_proposal or unresolved_flagged:
                cleared.add(sid)

        dec_path = decisions_file(self.project, {})
        with locked_path(dec_path):
            existing: dict[str, str] = {}
            if dec_path.is_file():
                raw = read_json(dec_path)
                if isinstance(raw, dict):
                    existing = {
                        str(k): str(v)
                        for k, v in raw.items()
                        if str(k) not in cleared
                    }
            merged = {**existing, **updates}
            write_json(dec_path, merged, compact=False)
        return {
            "decisions_path": str(dec_path),
            "exported_segments": len(updates),
            "total_decisions": len(merged),
        }

    def revalidate_pending(self, *, mark_clean_resolved: bool = False) -> dict[str, Any]:
        """Re-run deterministic checks on all pending rows against the updated Knowledge DB."""
        if self.tsv_path is None:
            return {
                "checked": 0,
                "now_clean_count": 0,
                "now_clean_ids": [],
                "still_failing_count": 0,
            }
        locked = locked_path(self.tsv_path)
        with locked:
            rows = self.read_rows()
            by_id, doc_meta = self._load_translation_meta()
            checked = 0
            now_clean_ids: list[str] = []
            still_failing_ids: list[str] = []
            term_dir = self.knowledge_db.terminology_dir
            modified = False

            for row in rows:
                if row["proposed_target_text"].strip():
                    continue
                checked += 1
                aid = row["alignment_id"]
                primary_seg_id = self._primary_segment_id(row)
                seg = by_id.get(primary_seg_id, {})
                src_lower = row["source_text"].lower()
                glossary_hits = {
                    term: val
                    for term, val in (seg.get("glossary_hits") or {}).items()
                    if str(term).lower() in src_lower
                }
                rep = validate_candidate_text(
                    segment_id=primary_seg_id,
                    source_text=row["source_text"],
                    candidate_text=row["target_text"],
                    source_language=doc_meta["source_language"],
                    target_language=doc_meta["target_language"],
                    glossary=glossary_hits,
                    terminology_dir=term_dir,
                )
                if rep["passed"]:
                    existing_codes = set(_parse_issue_codes(row["review_comment"]))
                    if existing_codes & _NON_DETERMINISTIC_ISSUE_CODES:
                        still_failing_ids.append(aid)
                        continue
                    now_clean_ids.append(aid)
                    if mark_clean_resolved and str(row["target_text"]).strip():
                        row["proposed_target_text"] = row["target_text"].strip()
                        row["qa_status"] = "passed"
                        row["review_comment"] = ""
                        modified = True
                else:
                    still_failing_ids.append(aid)

            if modified:
                self.write_rows(rows)

        return {
            "checked": checked,
            "now_clean_count": len(now_clean_ids),
            "now_clean_ids": now_clean_ids,
            "still_failing_count": len(still_failing_ids),
        }


__all__ = ["ReviewStore", "default_review_tsv"]
