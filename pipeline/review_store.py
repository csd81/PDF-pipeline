"""SSOT store reading review TSV + translation metadata with atomic locked saves."""
# ruff: noqa: E501, E701, E702
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.concurrency import locked_path
from pipeline.decisions import decisions_file
from core.io_utils import read_json, read_tsv_rows, write_json, write_tsv_rows
from pipeline.state import resolve_translation_path
from pipeline.pre_translation import extract_named_entities, extract_protected_tokens
from pipeline.review_tsv import (
    REVIEW_TSV_COLUMNS, resolve_segment_proposals, review_candidates_path,
    review_tsv_path, row_segment_ids, sentence_order, split_sentences,
)
from pipeline.kb import KBPaths
from pipeline.validator_api import validate_candidate_text

_NON_DETERMINISTIC_ISSUE_CODES = frozenset({
    "semantic_evaluator_issue", "semantic_evaluator_failed", "semantic_evaluator_invalid",
    "semantic_evaluator_mismatch", "semantic_evaluator_missing", "reverse_translation_mismatch",
    "semantic_length_truncation", "semantic_length_expansion", "untranslated_source_copy",
})


def default_review_tsv(project: Path | str) -> Path:
    root = Path(project)
    candidates = (
        review_tsv_path(root),
        root / "project" / "artifacts" / "translate" / "review.tsv",
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


def _parse_issue_codes(comment: str) -> list[str]:
    return [part.strip() for part in str(comment or "").split(";") if part.strip()]


def _decision_groups(rows: list[dict[str, str]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        for sid in row_segment_ids(row):
            groups.setdefault(sid, []).append(index)
    return groups


def _row_proposal(row: dict[str, str]) -> str:
    return str(row.get("proposed_target_text") or "").strip()


def _assign_sentences(result: list[dict[str, str]], ordered: list[int], decision: str) -> bool:
    sentences = [part.strip() for part in split_sentences(decision) if part.strip()]
    if len(sentences) != len(ordered):
        return False
    for row_index, sentence in zip(ordered, sentences):
        result[row_index]["proposed_target_text"] = sentence
    return True


def _apply_saved_decision(result: list[dict[str, str]], indices: list[int], decision: str) -> None:
    ordered = sorted(indices, key=lambda i: (sentence_order(result[i]), i))
    if len(ordered) == 1:
        result[ordered[0]]["proposed_target_text"] = decision
        return
    if _assign_sentences(result, ordered, decision):
        return
    joined_target = " ".join(str(result[i].get("target_text") or "").strip() for i in ordered).strip()
    if joined_target == decision:
        for row_index in ordered:
            result[row_index]["proposed_target_text"] = str(result[row_index].get("target_text") or "").strip()
    else:
        result[ordered[0]]["proposed_target_text"] = decision


def _neighbor_context(prev_seg: dict[str, Any] | None, next_seg: dict[str, Any] | None) -> dict[str, str]:
    return {
        "_prev_source": str((prev_seg or {}).get("source_text") or ""),
        "_prev_target": str((prev_seg or {}).get("target_text") or ""),
        "_next_source": str((next_seg or {}).get("source_text") or ""),
        "_next_target": str((next_seg or {}).get("target_text") or ""),
    }


def _with_neighbor_context(segments: list[Any]) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    for seg in segments:
        if isinstance(seg, dict) and (sid := str(seg.get("segment_id") or "")):
            by_id[sid] = seg
            ordered_ids.append(sid)
    for idx, sid in enumerate(ordered_ids):
        prev_seg = by_id[ordered_ids[idx - 1]] if idx > 0 else None
        next_seg = by_id[ordered_ids[idx + 1]] if idx + 1 < len(ordered_ids) else None
        by_id[sid] = {**by_id[sid], **_neighbor_context(prev_seg, next_seg)}
    return by_id


def _load_json_dict(path: Path) -> dict[str, Any]:
    try:
        loaded = read_json(path)
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _normalize_candidate_entries(items: list[Any]) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for idx, item in enumerate(items, 1):
        if isinstance(item, str) and item.strip():
            entries.append({"label": f"Candidate {idx}", "text": item})
        elif isinstance(item, dict) and str(item.get("text") or "").strip():
            entries.append({"label": str(item.get("label") or f"Candidate {idx}"), "text": str(item["text"])})
    return entries


def _candidate_matches(entry: Any, cleaned: str) -> bool:
    if isinstance(entry, dict):
        return str(entry.get("text") or "").strip() == cleaned
    return isinstance(entry, str) and entry.strip() == cleaned


def _page_number(raw: str) -> int:
    try:
        return int(raw)
    except ValueError:
        return 0


def _item_glossary_hits(seg: dict[str, Any], doc_glossary: dict[str, Any], source_text: str) -> dict[str, Any]:
    hits = seg.get("glossary_hits") or {}
    if hits or not doc_glossary:
        return hits
    src_lower = source_text.lower()
    return {term: val for term, val in doc_glossary.items() if term.lower() in src_lower}


def _project_candidate_text(cand_text: str, *, project: bool, row_sentence_idx: int) -> str | None:
    if not project or row_sentence_idx <= 0:
        return cand_text
    sentences = split_sentences(cand_text)
    if row_sentence_idx > len(sentences):
        return None
    return sentences[row_sentence_idx - 1]


def _item_candidates(  # noqa: PLR0913, PLR0917
    alignment_id: str, primary_seg_id: str, target_text: str, proposed: str,
    candidates_map: dict[str, list[dict[str, str]]], row_sentence_idx: int,
) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = [{"label": "Current Draft", "text": target_text}]
    seen_texts = {target_text.strip()}
    for key in (alignment_id, primary_seg_id):
        project = key == primary_seg_id and key != alignment_id
        for cand in candidates_map.get(key, ()):
            cand_text = _project_candidate_text(
                str(cand.get("text") or ""), project=project, row_sentence_idx=row_sentence_idx,
            )
            if cand_text is None or cand_text.strip() in seen_texts:
                continue
            candidates.append({**cand, "text": cand_text})
            seen_texts.add(cand_text.strip())
    if proposed.strip() and proposed.strip() not in seen_texts:
        candidates.append({"label": "Saved Proposal", "text": proposed})
    return candidates


def _clean_proposal_text(value: str) -> str:
    return str(value or "").replace("\t", " ").replace("\r", "").strip()


def _set_row_proposal(rows: list[dict[str, str]], alignment_id: str, cleaned: str) -> str:
    for row in rows:
        if row["alignment_id"] == alignment_id:
            row["proposed_target_text"] = cleaned
            row_ids = row_segment_ids(row)
            return row_ids[0] if row_ids else alignment_id.split(":", 1)[0]
    raise KeyError(f"Unknown alignment_id: {alignment_id!r}")


class ReviewStore:
    """Thread- and process-safe store backed directly by the 10-column review TSV."""

    def __init__(
        self, project: Path | str | None = None, *, tsv_path: Path | str | None = None,
        candidates_path: Path | str | None = None, kb_paths: KBPaths | None = None,
    ) -> None:
        self.project: Path | None = Path(project).resolve() if project is not None else None
        if tsv_path is not None:
            self.tsv_path: Path | None = Path(tsv_path).resolve()
        elif self.project is not None:
            self.tsv_path = default_review_tsv(self.project)
        else:
            self.tsv_path = None
        self.candidates_path = self._optional_path(candidates_path, review_candidates_path)
        self._translation_path = self._optional_path(None, resolve_translation_path)
        self._snapshots_dir = (
            self.project / "project" / "artifacts" / "ingest" / "snapshots"
            if self.project is not None else None
        )
        self.kb_paths = kb_paths or KBPaths.resolve()

    def _optional_path(self, raw: Path | str | None, resolver: Any) -> Path | None:
        if raw is not None:
            return Path(raw).resolve()
        return resolver(self.project) if self.project is not None else None

    def _read_tsv_rows(self) -> list[dict[str, str]]:
        if self.tsv_path is None:
            return []
        return read_tsv_rows(self.tsv_path, REVIEW_TSV_COLUMNS, id_column="alignment_id")

    def _saved_decisions(self) -> dict[str, str]:
        if self.project is None:
            return {}
        raw = _load_json_dict(decisions_file(self.project, {}))
        return {
            str(sid): str(value).strip()
            for sid, value in raw.items()
            if str(sid).strip() and str(value).strip()
        }

    def _rows_with_decisions(self, rows: list[dict[str, str]]) -> list[dict[str, str]]:
        """Overlay saved decisions.json proposals onto rows whose TSV proposal is empty."""
        if not rows or self.project is None:
            return rows
        decisions = self._saved_decisions()
        if not decisions:
            return rows
        result = [dict(row) for row in rows]
        for sid, indices in _decision_groups(result).items():
            decision = decisions.get(sid, "")
            if decision and not any(_row_proposal(result[i]) for i in indices):
                _apply_saved_decision(result, indices, decision)
        return result

    def read_rows(self) -> list[dict[str, str]]:
        return self._rows_with_decisions(self._read_tsv_rows())

    def _remove_decision(self, segment_id: str) -> None:
        if self.project is None or not segment_id:
            return
        path = decisions_file(self.project, {})
        if not path.is_file():
            return
        with locked_path(path):
            raw = _load_json_dict(path)
            if segment_id not in raw:
                return
            raw.pop(segment_id, None)
            write_json(path, raw, compact=False)

    def write_rows(self, rows: list[dict[str, str]]) -> None:
        if self.tsv_path is None:
            raise ValueError("No workspace loaded. Upload or open a project first.")
        write_tsv_rows(
            self.tsv_path, REVIEW_TSV_COLUMNS,
            [[str(row.get(col) or "") for col in REVIEW_TSV_COLUMNS] for row in rows],
        )

    def _load_translation_meta(self) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        default_meta = {"source_language": "en", "target_language": "hu", "glossary": {}}
        if self._translation_path is None or not self._translation_path.is_file():
            return {}, default_meta
        doc = _load_json_dict(self._translation_path)
        if not doc:
            return {}, default_meta
        meta = {
            "source_language": str(doc.get("source_language") or "en"),
            "target_language": str(doc.get("target_language") or "hu"),
            "glossary": dict(doc.get("glossary") or {}),
        }
        return _with_neighbor_context(doc.get("segments") or []), meta

    def _load_candidates(self) -> dict[str, list[dict[str, str]]]:
        if self.candidates_path is None or not self.candidates_path.is_file():
            return {}
        normalized: dict[str, list[dict[str, str]]] = {}
        for key, items in _load_json_dict(self.candidates_path).items():
            entries = _normalize_candidate_entries(items) if isinstance(items, list) else []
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
            raw = _load_json_dict(self.candidates_path) if self.candidates_path.is_file() else {}
            entries = list(raw.get(alignment_id) or [])
            if not any(_candidate_matches(entry, cleaned) for entry in entries):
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
            is_resolved = bool(_row_proposal(row))
            resolved += int(is_resolved)
            codes = _parse_issue_codes(row["review_comment"])
            for code in codes:
                issue_counts[code] = issue_counts.get(code, 0) + 1
            page_no = _page_number(row["page"])
            if page_no > 0:
                pages.add(page_no)
            items.append({
                "alignment_id": row["alignment_id"], "source_object_ids": row["source_object_ids"],
                "page": page_no, "section": row["section"], "stage": row["stage"],
                "qa_status": row["qa_status"], "issues": codes, "resolved": is_resolved,
                "source_preview": row["source_text"][:100],
            })
        return {
            "workspace_loaded": self.project is not None,
            "project": str(self.project) if self.project is not None else "",
            "tsv_path": str(self.tsv_path) if self.tsv_path is not None else "",
            "total": len(items), "resolved": resolved, "pending": len(items) - resolved,
            "issue_counts": dict(sorted(issue_counts.items())), "pages": sorted(pages), "items": items,
        }

    def get_item(self, alignment_id: str) -> dict[str, Any] | None:
        rows = self.read_rows()
        target_row = next((r for r in rows if r["alignment_id"] == alignment_id), None)
        if target_row is None:
            return None
        by_id, doc_meta = self._load_translation_meta()
        primary_seg_id = self._primary_segment_id(target_row)
        seg = by_id.get(primary_seg_id, {})
        source_text, target_text = target_row["source_text"], target_row["target_text"]
        proposed = target_row["proposed_target_text"]
        page_no = _page_number(target_row["page"])
        return {
            **target_row, "page": page_no, "primary_segment_id": primary_seg_id,
            "issues": _parse_issue_codes(target_row["review_comment"]),
            "resolved": bool(proposed.strip()),
            "source_language": doc_meta["source_language"], "target_language": doc_meta["target_language"],
            "protected_tokens": seg.get("protected_tokens") or extract_protected_tokens(source_text),
            "named_entities": seg.get("named_entities") or extract_named_entities(source_text),
            "glossary_hits": _item_glossary_hits(seg, doc_meta["glossary"], source_text),
            "candidates": _item_candidates(
                alignment_id, primary_seg_id, target_text, proposed,
                self._load_candidates(), sentence_order(target_row),
            ),
            "context": {
                "prev_source": seg.get("_prev_source", ""), "prev_target": seg.get("_prev_target", ""),
                "next_source": seg.get("_next_source", ""), "next_target": seg.get("_next_target", ""),
            },
            "has_page_snapshot": self.page_snapshot_path(page_no) is not None,
        }

    def save_proposal(self, alignment_id: str, proposed_target_text: str) -> dict[str, Any]:
        """Atomically update proposed_target_text for alignment_id in the review TSV."""
        if self.project is None or self.tsv_path is None:
            raise ValueError("No workspace loaded. Upload or open a project first.")
        cleaned = _clean_proposal_text(proposed_target_text)
        with locked_path(self.tsv_path):
            rows = self._read_tsv_rows()
            target_sid = _set_row_proposal(rows, alignment_id, cleaned)
            self.write_rows(rows)
            if not cleaned and target_sid:
                self._clear_stale_decision(rows, target_sid)
        item = self.get_item(alignment_id)
        assert item is not None
        return item

    def _clear_stale_decision(self, rows: list[dict[str, str]], target_sid: str) -> None:
        still_proposed = any(target_sid in row_segment_ids(row) and _row_proposal(row) for row in rows)
        if not still_proposed:
            self._remove_decision(target_sid)

    def export_decisions_json(self) -> dict[str, Any]:
        """Export resolved TSV proposals into decisions.json (merges with existing)."""
        if self.project is None or self.tsv_path is None:
            raise ValueError("No workspace loaded. Upload or open a project first.")
        updates, cleared = resolve_segment_proposals(self.read_rows())
        dec_path = decisions_file(self.project, {})
        with locked_path(dec_path):
            existing = {
                str(k): str(v)
                for k, v in _load_json_dict(dec_path).items()
                if str(k) not in cleared
            }
            merged = {**existing, **updates}
            write_json(dec_path, merged, compact=False)
        return {
            "decisions_path": str(dec_path),
            "exported_segments": len(updates), "total_decisions": len(merged),
        }

    def revalidate_pending(self, *, mark_clean_resolved: bool = False) -> dict[str, Any]:
        """Re-run deterministic checks on all pending rows against the updated Knowledge DB."""
        if self.tsv_path is None:
            return {"checked": 0, "now_clean_count": 0, "now_clean_ids": [], "still_failing_count": 0}
        with locked_path(self.tsv_path):
            rows = self.read_rows()
            by_id, doc_meta = self._load_translation_meta()
            checked = 0
            now_clean_ids: list[str] = []
            still_failing_ids: list[str] = []
            modified = False
            for row in rows:
                if _row_proposal(row):
                    continue
                checked += 1
                aid = row["alignment_id"]
                seg = by_id.get(self._primary_segment_id(row), {})
                rep = self._validate_pending_row(row, seg, rows, doc_meta)
                if not rep["passed"]:
                    still_failing_ids.append(aid)
                    continue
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
            if modified:
                self.write_rows(rows)
        return {
            "checked": checked, "now_clean_count": len(now_clean_ids),
            "now_clean_ids": now_clean_ids, "still_failing_count": len(still_failing_ids),
        }

    def _validate_pending_row(
        self, row: dict[str, str], seg: dict[str, Any],
        rows: list[dict[str, str]], doc_meta: dict[str, Any],
    ) -> dict[str, Any]:
        primary_seg_id = self._primary_segment_id(row)
        sibling_rows = [r for r in rows if self._primary_segment_id(r) == primary_seg_id]
        term_dir = self.kb_paths.terminology_dir
        if len(sibling_rows) > 1 and str(seg.get("source_text") or "").strip():
            return _validate_sibling_rows(primary_seg_id, seg, sibling_rows, doc_meta, term_dir)
        src_lower = row["source_text"].lower()
        glossary_hits = {
            term: val for term, val in (seg.get("glossary_hits") or {}).items()
            if str(term).lower() in src_lower
        }
        return validate_candidate_text(
            segment_id=primary_seg_id, source_text=row["source_text"],
            candidate_text=row["target_text"], source_language=doc_meta["source_language"],
            target_language=doc_meta["target_language"], glossary=glossary_hits,
            terminology_dir=term_dir,
        )


def _validate_sibling_rows(
    primary_seg_id: str, seg: dict[str, Any], sibling_rows: list[dict[str, str]],
    doc_meta: dict[str, Any], term_dir: Path,
) -> dict[str, Any]:
    joined_candidate = " ".join(
        (r["proposed_target_text"].strip() or r["target_text"].strip())
        for r in sorted(sibling_rows, key=sentence_order)
    )
    return validate_candidate_text(
        segment_id=primary_seg_id, source_text=str(seg.get("source_text") or ""),
        candidate_text=joined_candidate, source_language=doc_meta["source_language"],
        target_language=doc_meta["target_language"],
        glossary=dict(seg.get("glossary_hits") or {}), terminology_dir=term_dir,
    )


__all__ = ["ReviewStore", "default_review_tsv"]
