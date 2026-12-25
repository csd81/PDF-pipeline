"""Automatic rule learning from transient human-review edits (no sentence storage)."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pipeline.rule_distiller import KnowledgeDB, distill_rules


def distill_edit_to_candidates(
    kb: KnowledgeDB,
    *,
    source_en: str,
    draft_hu: str,
    approved_hu: str,
    segment_id: str,
    project: Path | None = None,
    config: Mapping[str, Any] | None = None,
    project_id: str = "",
    domain: str = "ml",
) -> dict[str, Any]:
    """Distill an edit triplet into rule candidates and discard the sentence texts."""
    cfg = dict(config or {})
    distiller_fn = cfg.get("rule_distiller")
    empty: dict[str, Any] = {"promoted": [], "staged": [], "proposals": []}
    if not cfg.get("auto_distill_rules", True):
        return empty
    if not callable(distiller_fn):
        return empty
    src = str(source_en or "").strip()
    draft = str(draft_hu or "").strip()
    approved = str(approved_hu or "").strip()
    if not (src and draft and approved) or approved == draft:
        return empty
    proposals = distill_rules(
        source_en,
        draft_hu,
        approved_hu,
        distiller_fn=distiller_fn,
        project=project if project is not None and config is not None else None,
        config=cfg if project is not None and config is not None else None,
        domain=domain,
    )
    if not proposals:
        return empty
    raw_threshold = cfg.get("rule_promotion_threshold")
    threshold = max(1, int(raw_threshold)) if raw_threshold is not None else 2
    gate = kb.record_candidate_rules(
        proposals,
        segment_id=segment_id,
        project_id=project_id,
        auto_promote_threshold=threshold,
        source="hitl",
    )
    return {
        **gate,
        "proposals": [proposal.to_dict() for proposal in proposals],
    }


def distill_review_rows(
    kb: KnowledgeDB,
    rows: Iterable[Mapping[str, Any]],
    *,
    project: Path | None = None,
    config: Mapping[str, Any] | None = None,
    project_id: str = "",
    domain: str = "ml",
) -> dict[str, Any]:
    """Distill all edited rows from a review TSV into rule candidates."""
    cfg = dict(config or {})
    if not cfg.get("auto_distill_rules", True):
        return {"promoted": [], "staged": [], "proposals": []}
    if not callable(cfg.get("rule_distiller")):
        return {"promoted": [], "staged": [], "proposals": []}
    promoted: list[dict[str, Any]] = []
    staged: list[dict[str, Any]] = []
    proposals: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        source = str(row.get("source_text") or "")
        draft = str(row.get("target_text") or "")
        approved = str(row.get("proposed_target_text") or "")
        if (
            not (source.strip() and draft.strip() and approved.strip())
            or approved.strip() == draft.strip()
        ):
            continue
        alignment_id = str(row.get("alignment_id") or row.get("source_object_ids") or "")
        gate = distill_edit_to_candidates(
            kb,
            source_en=source,
            draft_hu=draft,
            approved_hu=approved,
            segment_id=alignment_id,
            project=project,
            config=cfg,
            project_id=project_id,
            domain=domain,
        )
        promoted.extend(gate.get("promoted") or [])
        staged.extend(gate.get("staged") or [])
        proposals.extend(gate.get("proposals") or [])
    return {"promoted": promoted, "staged": staged, "proposals": proposals}


__all__ = ["distill_edit_to_candidates", "distill_review_rows"]
