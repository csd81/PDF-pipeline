"""Stage 2 execution: translation, proofreading QA, and figure translation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.execution import run_bounded
from core.io_utils import read_json, write_json
from pipeline.state import committed_artifact_path, resolve_document_model_path
from core.progress import ProgressCallback, notify_progress
from core.schema import is_visual_object
from pipeline.review_tsv import issues_by_segment, review_paths, write_human_review
from . import translation_implementation as p6_impl
from . import figure_implementation as p7_impl
from . import proofread_implementation as p8_impl
from . import validator as stage_val


def _ensure_translation_review(
    project: Path,
    p6_res: dict[str, Any],
    v_t: dict[str, Any],
    q_t: dict[str, Any],
    *,
    config: dict[str, Any] | None = None,
    preserve_review: bool = False,
) -> None:
    review_tsv, _cand = review_paths(project)
    if review_tsv.is_file() and preserve_review:
        return
    issue_map = issues_by_segment(v_t, q_t)
    segments = (p6_res.get("doc") or {}).get("segments") or []
    write_human_review(project, segments, issue_map, config=config, fallback_all_on_doc_issue=True)


def _revert_proofread_regressions(
    project: Path,
    proof_res: dict[str, Any],
    trans_doc: dict[str, Any],
    p8_reports: tuple[dict[str, Any], ...],
) -> bool:
    """Revert proofreader edits whose segment introduced a regression."""
    issue_map = issues_by_segment(*p8_reports)
    if not issue_map:
        return False
    p6_by_id = {
        str(seg.get("segment_id") or ""): seg
        for seg in trans_doc.get("segments", []) if isinstance(seg, dict)
    }
    doc = proof_res.get("doc")
    if not isinstance(doc, dict):
        return False
    decisions = proof_res.get("decisions") or {}
    changed = False
    for seg in doc.get("segments", []):
        if not isinstance(seg, dict):
            continue
        sid = str(seg.get("segment_id") or "")
        codes = issue_map.get(sid, [])
        if not codes:
            continue
        prior = p6_by_id.get(sid)
        if prior is None:
            continue
        prior_target = str(prior.get("target_text") or "")
        current_target = str(seg.get("target_text") or "")
        if current_target == prior_target:
            continue
        # Proofreading introduced a gate failure on an edited segment (including
        # terminology/math/semantic/leakage regressions): restore the verified draft.
        seg["target_text"] = str(decisions[sid]) if sid in decisions else prior_target
        changed = True
    if not changed:
        return False
    out_path = proof_res.get("out_path")
    if isinstance(out_path, Path):
        write_json(out_path, doc)
    return True


def run_translation(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    s1_dir = committed_artifact_path(project, "ingest")
    model_path = resolve_document_model_path(project, ingest_dir=s1_dir)

    review_tsv, _cand = review_paths(project)
    configured_tsv = str(config.get("review_tsv_path") or "")
    resolved_configured = str(Path(configured_tsv).resolve()) if configured_tsv else ""
    preserve_review = bool(resolved_configured) and str(review_tsv.resolve()) == resolved_configured
    if review_tsv.is_file() and not preserve_review:
        try:
            review_tsv.unlink()
        except OSError:
            pass

    trans_res = p6_impl.translate(
        project, out_dir, config, model_path=model_path, progress=progress,
    )
    if not trans_res.get("passed"):
        return {
            "passed": False,
            "stage": "translate",
            "error": trans_res.get("error", "translation_failed"),
            "translate": trans_res,
            "doc": trans_res.get("doc", {}),
        }

    segment_count = len((trans_res.get("doc") or {}).get("segments") or [])
    notify_progress(
        progress,
        f"Translation draft ready ({segment_count} segment(s)); validating translation quality gates...",
    )
    v_t = stage_val.translation_val_validate(trans_res, config)
    q_t = stage_val.translation_qa_evaluate(trans_res, config)
    if not (v_t.get("passed") and q_t.get("passed")):
        _ensure_translation_review(
            project, trans_res, v_t, q_t, config=config, preserve_review=preserve_review,
        )
        notify_progress(progress, "Flagged segments require human review; review queue prepared")
        return {
            "passed": True,
            "stage": "translate_review",
            "doc": trans_res["doc"],
            "translate": trans_res,
            "figures": None,
            "proofread": None,
            "translate_v": v_t,
            "translate_q": q_t,
            "project": project,
        }

    model_doc = read_json(model_path) if model_path.is_file() else {}
    has_figures = any(
        is_visual_object(obj)
        for page in model_doc.get("pages", []) if isinstance(page, dict)
        for obj in page.get("objects", []) if isinstance(obj, dict)
    )
    if has_figures:
        notify_progress(progress, "Running proofreading and figure translation concurrently...")
    else:
        notify_progress(progress, "Running proofreading...")
    tasks: list[Any] = [
        lambda: p8_impl.proofread(
            project, out_dir, config, translation_path=trans_res["trans_path"],
        )
    ]
    if has_figures:
        tasks.append(
            lambda: p7_impl.translate_images(
                project, out_dir, config, s1_dir=s1_dir, context_path=trans_res["ctx_path"],
            )
        )
    parallel_results = run_bounded(lambda fn: fn(), tasks, max_workers=2)
    proof_res = parallel_results[0]
    fig_res = parallel_results[1] if has_figures else None
    notify_progress(progress, "Proofreading and figure translation finished; validating final quality gates...")

    if not proof_res.get("passed", True):
        issue_map = {"<document>": [str(proof_res.get("error") or "proofread_failed")]}
        write_human_review(
            project, trans_res.get("doc", {}).get("segments", []), issue_map,
            config=config, fallback_all_on_doc_issue=True,
        )
        return {
            "passed": True,
            "stage": "proofread_failed",
            "doc": proof_res.get("doc") or trans_res["doc"],
            "translate": trans_res,
            "figures": fig_res,
            "proofread": proof_res,
            "translate_v": v_t,
            "translate_q": q_t,
            "project": project,
        }

    v_p = stage_val.proofread_val_validate(proof_res, config)
    q_p = stage_val.proofread_qa_evaluate(proof_res, config)
    if not (v_p.get("passed") and q_p.get("passed")):
        if _revert_proofread_regressions(project, proof_res, trans_res["doc"], (v_p, q_p)):
            v_p = stage_val.proofread_val_validate(proof_res, config)
            q_p = stage_val.proofread_qa_evaluate(proof_res, config)
        if not (v_p.get("passed") and q_p.get("passed")):
            issue_map = issues_by_segment(v_p, q_p)
            write_human_review(
                project, proof_res.get("doc", {}).get("segments", []), issue_map,
                config=config, fallback_all_on_doc_issue=True,
            )
            return {
                "passed": True,
                "stage": "proofread_review",
                "doc": proof_res.get("doc") or trans_res["doc"],
                "translate": trans_res,
                "figures": fig_res,
                "proofread": proof_res,
                "translate_v": v_t,
                "translate_q": q_t,
                "proofread_v": v_p,
                "proofread_q": q_p,
                "project": project,
            }

    # Publish the proofread document as the canonical stage translation only
    # after its gates passed; failed proofread docs must not leak to disk.
    if proof_res.get("doc") is not None and Path(trans_res["trans_path"]).parent == Path(out_dir):
        write_json(trans_res["trans_path"], proof_res["doc"])

    if fig_res is not None and not fig_res.get("passed", True):
        return {
            "passed": True,
            "stage": "figures_failed",
            "doc": proof_res.get("doc") or trans_res["doc"],
            "translate": trans_res,
            "figures": fig_res,
            "proofread": proof_res,
            "translate_v": v_t,
            "translate_q": q_t,
            "proofread_v": v_p,
            "proofread_q": q_p,
            "project": project,
        }

    notify_progress(progress, "Translate stage finalized.")
    return {
        "passed": True,
        "stage": "complete",
        "doc": proof_res.get("doc") or trans_res["doc"],
        "translate": trans_res,
        "proofread": proof_res,
        "figures": fig_res,
        "translate_v": v_t,
        "translate_q": q_t,
        "proofread_v": v_p,
        "proofread_q": q_p,
        "project": project,
    }
