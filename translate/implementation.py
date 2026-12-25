"""Stage 2 execution: translation, proofreading QA, and figure translation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from core.config import RuntimeConfig
from core.io_utils import write_json
from pipeline.phase_helpers import committed_artifact_path, resolve_document_model_path
from core.progress import ProgressCallback, notify_progress
from pipeline.review_tsv import review_paths, write_review_tsv
from . import translation_implementation as p6_impl
from . import figure_implementation as p7_impl
from . import proofread_implementation as p8_impl
from . import validator as stage_val

_PROOFREAD_REGRESSION_CODES = frozenset({
    "proofread_numeric_regression",
    "proofread_negation_regression",
    "proofread_protected_regression",
    "human_decision_overwritten",
})


def _write_human_review(
    project: Path,
    segments: list[dict[str, Any]],
    issue_map: dict[str, list[str]],
    *,
    stage: str = "translate",
    config: dict[str, Any] | None = None,
) -> Path | None:
    if not issue_map:
        return None
    p2_tsv, _p2_cand = review_paths(project)
    p2_tsv.parent.mkdir(parents=True, exist_ok=True)
    selected = [seg for seg in segments if str(seg.get("segment_id") or "") in issue_map]
    statuses = {
        sid: ("needs_review", "; ".join(dict.fromkeys(codes)))
        for sid, codes in issue_map.items()
        if sid != "<document>"
    }
    if not selected:
        doc_codes = issue_map.get("<document>")
        if not doc_codes:
            # Issue keys may not match segment IDs (e.g. document-level gates);
            # route the whole segment list to human review fail-closed.
            all_codes = [code for codes in issue_map.values() for code in codes]
            doc_codes = all_codes or ["translation_review_required"]
        selected = [seg for seg in segments if str(seg.get("segment_id") or "").strip()]
        statuses = {
            str(seg.get("segment_id")): ("needs_review", "; ".join(dict.fromkeys(doc_codes)))
            for seg in selected
        }
    if not selected:
        return None
    cfg = config or {}
    rt = RuntimeConfig.from_mapping(cfg)
    return write_review_tsv(
        p2_tsv, selected, stage, statuses,
        source_language=rt.source_language,
        target_language=rt.target_language,
        terminology_dir=cfg.get("terminology_dir"),
    )


def _issues_by_segment(*reports: dict[str, Any]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for report in reports:
        if not isinstance(report, dict):
            continue
        for issue in report.get("issues", []) or []:
            if not isinstance(issue, dict):
                continue
            code = str(issue.get("code") or "translation_issue")
            ids: list[str] = []
            if issue.get("id"):
                ids.append(str(issue["id"]))
            raw_ids = issue.get("ids")
            if isinstance(raw_ids, list):
                ids.extend(str(item) for item in raw_ids if item)
            for sid in ids:
                found.setdefault(sid, []).append(code)
    return found


def _ensure_translation_review(
    project: Path,
    p6_res: dict[str, Any],
    v_t: dict[str, Any],
    q_t: dict[str, Any],
    *,
    config: dict[str, Any] | None = None,
) -> None:
    review_tsv, _cand = review_paths(project)
    if review_tsv.is_file():
        return
    issue_map = _issues_by_segment(v_t, q_t)
    segments = (p6_res.get("doc") or {}).get("segments") or []
    _write_human_review(project, segments, issue_map, config=config)


def _revert_proofread_regressions(
    project: Path,
    proof_res: dict[str, Any],
    trans_doc: dict[str, Any],
    p8_reports: tuple[dict[str, Any], ...],
) -> bool:
    """Revert proofreader edits whose segment introduced a regression."""
    issue_map = _issues_by_segment(*p8_reports)
    if not issue_map:
        return False
    p6_by_id = {
        str(seg.get("segment_id") or ""): seg
        for seg in trans_doc.get("segments", []) if isinstance(seg, dict)
    }
    doc = proof_res.get("doc")
    if not isinstance(doc, dict):
        return False
    changed = False
    for seg in doc.get("segments", []):
        if not isinstance(seg, dict):
            continue
        sid = str(seg.get("segment_id") or "")
        codes = issue_map.get(sid, [])
        if not codes or not (set(codes) & _PROOFREAD_REGRESSION_CODES):
            continue
        prior = p6_by_id.get(sid)
        if prior is None:
            continue
        seg["target_text"] = str(prior.get("target_text") or "")
        if str(seg.get("segment_id") or "") in (proof_res.get("decisions") or {}):
            seg["target_text"] = str(proof_res["decisions"][sid])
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
    v_t = stage_val.validate_translation(trans_res, config)
    q_t = stage_val.evaluate_translation(trans_res, config)
    if not (v_t.get("passed") and q_t.get("passed")):
        _ensure_translation_review(project, trans_res, v_t, q_t, config=config)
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

    has_lock = (s1_dir / "source_lock.json").is_file()
    if has_lock:
        notify_progress(progress, "Running proofreading and figure translation concurrently...")
    else:
        notify_progress(progress, "Running proofreading...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        proof_fut = pool.submit(
            p8_impl.proofread, project, out_dir, config,
            translation_path=trans_res["trans_path"],
        )
        fig_fut = (
            pool.submit(
                p7_impl.translate_images, project, out_dir, config,
                s1_dir=s1_dir, context_path=trans_res["ctx_path"],
            )
            if has_lock else None
        )
        proof_res = proof_fut.result()
        fig_res = fig_fut.result() if fig_fut is not None else None
    notify_progress(progress, "Proofreading and figure translation finished; validating final quality gates...")

    if not proof_res.get("passed", True):
        issue_map = {"<document>": [str(proof_res.get("error") or "proofread_failed")]}
        _write_human_review(project, trans_res.get("doc", {}).get("segments", []), issue_map, config=config)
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

    v_p = stage_val.validate_proofread(proof_res, config)
    q_p = stage_val.evaluate_proofread(proof_res, config)
    if not (v_p.get("passed") and q_p.get("passed")):
        if _revert_proofread_regressions(project, proof_res, trans_res["doc"], (v_p, q_p)):
            v_p = stage_val.validate_proofread(proof_res, config)
            q_p = stage_val.evaluate_proofread(proof_res, config)
        if not (v_p.get("passed") and q_p.get("passed")):
            issue_map = _issues_by_segment(v_p, q_p)
            _write_human_review(
                project, proof_res.get("doc", {}).get("segments", []), issue_map,
                config=config,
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
