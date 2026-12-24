"""KB-aware live redrafting and parallel fix propagation for review_ui."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from p0_core.execution import invoke_tracked_callable, run_bounded
from p0_core.learned_memory import load_learned_examples, retrieve_central_few_shot
from p0_core.terminology_loader import terminology_hints
from p0_core.text_utils import alnum_tokens
from review_ui.validator_api import validate_candidate_text

if TYPE_CHECKING:
    from review_ui.store import ReviewStore


def redraft_item(
    store: ReviewStore,
    alignment_id: str,
    translator_fn: Callable[..., Any],
    *,
    max_examples: int = 3,
    candidate_label: str = "Live Redraft (KB)",
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-translate a flagged item using the latest Knowledge DB + central FTS5 memory."""
    item = store.get_item(alignment_id)
    if item is None:
        raise KeyError(f"Unknown alignment_id: {alignment_id!r}")

    term_dir = store.knowledge_db.terminology_dir
    kb_glossary = terminology_hints({"terminology_dir": str(term_dir)})
    merged_glossary = {**kb_glossary, **dict(item.get("glossary_hits") or {})}

    learned = load_learned_examples(store.knowledge_db.learned_jsonl)
    few_shot = retrieve_central_few_shot(
        item["source_text"],
        store=store.knowledge_db.sqlite_store,
        max_examples=max_examples,
        fallback_examples=learned,
    )

    seg_payload = {
        "segment_id": item["primary_segment_id"],
        "source_text": item["source_text"],
        "target_text": item["target_text"],
        "section": item.get("section") or "",
        "protected_tokens": item.get("protected_tokens") or [],
        "named_entities": item.get("named_entities") or [],
        "glossary_hits": merged_glossary,
        "few_shot_examples": few_shot,
        "validation_issues": [{"code": c} for c in (item.get("issues") or ())],
        "repair_attempt": 1,
    }
    tracked_config = dict(config or {})
    tracked_config.setdefault("run_id", "review-ui")
    raw_out = invoke_tracked_callable(
        translator_fn,
        seg_payload,
        merged_glossary,
        project=store.project,
        phase="review_redraft",
        config=tracked_config,
        default_provider="translator",
        default_model=str(tracked_config.get("llm_model") or "translator"),
    )
    new_text = str(raw_out or "").strip()
    if not new_text:
        raise RuntimeError("Translator returned an empty redraft.")

    store.save_candidate(alignment_id, candidate_label, new_text)
    updated_item = store.get_item(alignment_id)
    assert updated_item is not None
    validation = validate_candidate_text(
        segment_id=updated_item["primary_segment_id"],
        source_text=updated_item["source_text"],
        candidate_text=new_text,
        source_language=updated_item["source_language"],
        target_language=updated_item["target_language"],
        glossary=merged_glossary,
        terminology_dir=term_dir,
    )
    return {
        "redrafted": True,
        "text": new_text,
        "few_shot_used": len(few_shot),
        "item": updated_item,
        "validation": validation,
    }


def propagate_fixes(
    store: ReviewStore,
    *,
    source_alignment_id: str = "",
    source_term: str = "",
    forbidden_hu: str = "",
    translator_fn: Callable[..., Any] | None = None,
    auto_apply_clean: bool = False,
    max_items: int = 20,
    min_similarity: float = 0.15,
    max_workers: int = 4,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Forward-propagate a human fix or promoted rule to affected pending sentences."""
    rows = store.read_rows()
    src_item = store.get_item(source_alignment_id) if source_alignment_id else None
    src_tokens = (
        frozenset(alnum_tokens(src_item["source_text"], min_length=3))
        if src_item is not None
        else frozenset()
    )
    term_norm = str(source_term or "").strip().casefold()
    forb_norm = str(forbidden_hu or "").strip().casefold()

    affected: list[tuple[float, str, str]] = []
    for row in rows:
        aid = row["alignment_id"]
        if aid == source_alignment_id or row["proposed_target_text"].strip():
            continue
        row_src = row["source_text"]
        row_tgt = row["target_text"]
        reason = ""
        score = 0.0

        if term_norm and term_norm in row_src.casefold():
            score = 1.0
            reason = f"term:{source_term}"
        elif forb_norm and forb_norm in row_tgt.casefold():
            score = 0.95
            reason = f"false_friend:{forbidden_hu}"
        elif src_tokens:
            cand_tokens = frozenset(alnum_tokens(row_src, min_length=3))
            if cand_tokens:
                inter = len(src_tokens & cand_tokens)
                union = len(src_tokens | cand_tokens)
                sim = inter / union if union > 0 else 0.0
                if sim >= min_similarity:
                    score = sim
                    reason = f"similar:{sim:.2f}"

        if score > 0.0:
            affected.append((score, aid, reason))

    affected.sort(key=lambda item: (-item[0], item[1]))
    selected = affected[: max(1, int(max_items or 20))]
    affected_ids = [aid for _score, aid, _reason in selected]

    if not selected or not callable(translator_fn):
        return {
            "affected_count": len(affected_ids),
            "affected_ids": affected_ids,
            "redrafted_count": 0,
            "clean_count": 0,
            "auto_applied_count": 0,
            "results": [
                {"alignment_id": aid, "reason": reason, "status": "matched_only"}
                for _score, aid, reason in selected
            ],
        }

    def _redraft_one(entry: tuple[float, str, str]) -> dict[str, Any]:
        _score, aid, reason = entry
        try:
            res = redraft_item(
                store,
                aid,
                translator_fn,
                candidate_label="Propagated Fix (KB)",
                config=config,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "alignment_id": aid,
                "reason": reason,
                "status": "error",
                "error": str(exc),
                "passed": False,
                "auto_applied": False,
            }
        passed = bool(res["validation"]["passed"])
        auto_applied = False
        if auto_apply_clean and passed:
            store.save_proposal(aid, res["text"])
            auto_applied = True
        return {
            "alignment_id": aid,
            "reason": reason,
            "status": "redrafted",
            "text": res["text"],
            "passed": passed,
            "auto_applied": auto_applied,
        }

    results = run_bounded(_redraft_one, selected, max_workers=max_workers)
    redrafted_count = sum(1 for r in results if r["status"] == "redrafted")
    clean_count = sum(1 for r in results if r.get("passed"))
    auto_applied_count = sum(1 for r in results if r.get("auto_applied"))
    return {
        "affected_count": len(affected_ids),
        "affected_ids": affected_ids,
        "redrafted_count": redrafted_count,
        "clean_count": clean_count,
        "auto_applied_count": auto_applied_count,
        "results": results,
    }


__all__ = ["propagate_fixes", "redraft_item"]
