"""Project artifact loading: source segments, prior target tables, and bitext reuse."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from core.io_utils import read_json
from core.schema import copy_object_metadata
from pipeline.decisions import load_decisions
from pipeline.pre_translation import extract_protected_tokens
from pipeline.state import committed_artifact_path, resolve_translation_path


def _normalize_bitext_source(text: Any) -> str:
    return " ".join(str(text or "").split())


def _load_project_bitext(project: Path, config: dict[str, Any] | None = None) -> dict[str, str]:
    """Load exact source->target pairs already stored in this project workspace.

    Precedence: explicit human proposals in review/final TSVs override committed
    translation targets; the project's own translation artifacts remain the
    source of reuse so pages/files in the same project are never re-translated
    identically. Nothing is read from or written to the central KB here.
    """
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
