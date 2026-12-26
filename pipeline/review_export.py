"""Finalize reviewed translations and publish deliverables."""
# ruff: noqa: E501, E701, E702
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.config import RuntimeConfig, is_pure_mock
from pipeline.decisions import decisions_file
from core.io_utils import read_json, write_text_atomic
from core.schema import flatten_table_rows, table_rows
from pipeline.orchestrator import PhaseOrchestrator
from pipeline.state import resolve_document_model_path, resolve_translation_path
from pipeline.orchestrator import restore_source_config
from pipeline.review_tsv import review_tsv_path, row_segment_ids
from pipeline.workspaces import workspace_source_paths
from pipeline.validator_api import validate_candidate_text

if TYPE_CHECKING:
    from pipeline.review_store import ReviewStore


def _translation_inputs(project: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]], dict[str, str]]:
    trans_path = resolve_translation_path(project)
    model_path = resolve_document_model_path(project)
    trans_doc = read_json(trans_path) if trans_path.is_file() else {}
    model_doc = read_json(model_path) if model_path.is_file() else {}
    trans_by_id = {
        str(s.get("segment_id") or ""): dict(s)
        for s in (trans_doc.get("segments") or ())
        if isinstance(s, dict) and s.get("segment_id")
    }
    drafts_by_id = {sid: str(seg.get("target_text") or "") for sid, seg in trans_by_id.items()}
    return trans_doc, model_doc, trans_by_id, drafts_by_id


def _keep_target_table(seg: dict[str, Any], oid: str, decisions: Mapping[str, str]) -> dict[str, Any] | None:
    target_table = seg.get("target_table")
    if not isinstance(target_table, dict):
        return None
    if oid not in decisions or (
        flatten_table_rows(table_rows(seg, "target_table")).strip() == str(decisions[oid]).strip()
    ):
        return target_table
    return None


def _merge_object(
    obj: dict[str, Any], page_no: int, trans_by_id: dict[str, dict[str, Any]],
    decisions: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    oid = str(obj.get("id") or "")
    seg = trans_by_id.get(oid, {})
    src = str(obj.get("text") or seg.get("source_text") or "")
    tgt = str(decisions.get(oid) or seg.get("target_text") or src)
    merged = {**obj, "target_text": tgt}
    target_table = _keep_target_table(seg, oid, decisions)
    if target_table is not None:
        merged["target_table"] = target_table
    segment = {
        "segment_id": oid, "page": page_no,
        "section": str(obj.get("section") or seg.get("section") or ""),
        "source_text": src, "target_text": tgt,
    }
    return merged, segment


def _build_page(
    page: dict[str, Any], trans_by_id: dict[str, dict[str, Any]],
    decisions: Mapping[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pno = int(page.get("page") or 1)
    new_objs: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    for obj in page.get("objects") or ():
        if not isinstance(obj, dict):
            continue
        merged, segment = _merge_object(obj, pno, trans_by_id, decisions)
        new_objs.append(merged)
        segments.append(segment)
    return {**page, "objects": new_objs}, segments


def _fallback_pages(
    trans_by_id: dict[str, dict[str, Any]], decisions: Mapping[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    objs: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    for sid, seg in trans_by_id.items():
        src = str(seg.get("source_text") or "")
        tgt = str(decisions.get(sid) or seg.get("target_text") or src)
        objs.append({
            "id": sid, "kind": str(seg.get("kind") or "paragraph"),
            "section": str(seg.get("section") or ""), "text": src, "target_text": tgt,
        })
        segments.append({
            "segment_id": sid, "page": int(seg.get("page") or 1),
            "section": str(seg.get("section") or ""), "source_text": src, "target_text": tgt,
        })
    return [{"page": 1, "width": 595.0, "height": 842.0, "objects": objs}], segments


def assemble_export_document(
    project: Path, decisions: Mapping[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Build target document, segment list, and original machine drafts from canonical stage artifacts."""
    _trans_doc, model_doc, trans_by_id, drafts_by_id = _translation_inputs(project)
    pages: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    if isinstance(model_doc.get("pages"), list) and model_doc["pages"]:
        for page in model_doc["pages"]:
            page_doc, page_segments = _build_page(page, trans_by_id, decisions)
            pages.append(page_doc)
            segments.extend(page_segments)
    else:
        pages, segments = _fallback_pages(trans_by_id, decisions)
    return {"schema_version": 1, "pages": pages}, segments, drafts_by_id


def _effective_glossary(project: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    glossary: dict[str, Any] = {}
    translate_root = project / "project" / "artifacts" / "translate"
    for name in ("proofread_final.json", "translation.json", "context.json"):
        path = translate_root / name
        if not path.is_file():
            continue
        try:
            meta = read_json(path)
        except (OSError, ValueError):
            continue
        if isinstance(meta, Mapping) and isinstance(meta.get("glossary"), Mapping):
            glossary.update(dict(meta["glossary"]))
    config_glossary = config.get("glossary")
    if isinstance(config_glossary, Mapping):
        glossary.update(dict(config_glossary))
    return glossary


def _override_failure(
    seg: dict[str, Any], decisions: Mapping[str, str],
    rt: RuntimeConfig, glossary: dict[str, Any], store: ReviewStore,
) -> str | None:
    sid = str(seg.get("segment_id") or "")
    if sid not in decisions:
        return None
    report = validate_candidate_text(
        segment_id=sid,
        source_text=str(seg.get("source_text") or ""),
        candidate_text=str(seg.get("target_text") or ""),
        source_language=rt.source_language,
        target_language=rt.target_language,
        glossary=glossary,
        terminology_dir=store.kb_paths.terminology_dir,
        is_override=True,
    )
    if report["passed"]:
        return None
    codes = sorted({str(i.get("code") or "issue") for i in report["issues"]})
    return f"{sid} ({', '.join(codes)})"


def _validate_human_overrides(
    store: ReviewStore,
    segments: list[dict[str, Any]],
    decisions: Mapping[str, str],
    config: Mapping[str, Any],
) -> None:
    """Fail closed if human-approved targets violate deterministic QA gates."""
    if is_pure_mock(config):
        return
    rt = RuntimeConfig.from_mapping(config)
    glossary = _effective_glossary(store.project, config)
    failures = [
        failure
        for seg in segments
        if (failure := _override_failure(seg, decisions, rt, glossary, store)) is not None
    ]
    if failures:
        preview = "; ".join(failures[:5])
        suffix = "" if len(failures) <= 5 else f"; ... {len(failures) - 5} more"  # noqa: PLR2004
        raise ValueError(
            f"Cannot finalize: deterministic QA failed on {len(failures)} segment(s): "
            f"{preview}{suffix}"
        )


def _pending_ids(rows: list[dict[str, str]]) -> list[str]:
    return [
        row["alignment_id"]
        for row in rows
        if not row["proposed_target_text"].strip()
        and str(row.get("qa_status") or "").strip().casefold() != "passed"
    ]


def _sync_canonical_tsv(store: ReviewStore) -> Path:
    canonical_tsv = review_tsv_path(store.project)
    try:
        same_tsv = store.tsv_path.resolve() == canonical_tsv.resolve()
    except OSError:
        same_tsv = False
    if not same_tsv and store.tsv_path.is_file():
        # Preserve user edits outside the committed translate directory before
        # the phase re-run atomically swaps that directory.
        canonical_tsv.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(canonical_tsv, store.tsv_path.read_text(encoding="utf-8"))
    return canonical_tsv if canonical_tsv.is_file() else store.tsv_path


def _load_decisions(project: Path) -> dict[str, str]:
    dec_path = decisions_file(project, {})
    if not dec_path.is_file():
        return {}
    raw = read_json(dec_path)
    return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}


def _approved_ids(rows: list[dict[str, str]], decisions: Mapping[str, str]) -> set[str]:
    approved_ids = set(decisions)
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        for sid in row_segment_ids(row):
            grouped.setdefault(sid, []).append(row)
    for sid, seg_rows in grouped.items():
        if all(
            row["proposed_target_text"].strip()
            or str(row.get("qa_status") or "").strip().casefold() == "passed"
            for row in seg_rows
        ):
            approved_ids.add(sid)
    return approved_ids


def _phase_record(orch_res: Any, phase: str | None) -> Any:
    return next(
        (
            r for r in (getattr(orch_res, "records", None) or ())
            if getattr(r, "phase", None) == phase
        ),
        None,
    )


def _issue_codes(record: Any) -> list[str]:
    return [
        str(i.get("code") if isinstance(i, Mapping) else i)
        for i in (getattr(record, "issues", None) or ())
        if i
    ]


def _orchestrator_failure(orch_res: Any) -> RuntimeError:
    failed_phase = getattr(orch_res, "failed_phase", None)
    codes = _issue_codes(_phase_record(orch_res, failed_phase))
    detail = ", ".join(codes) or str(getattr(orch_res, "status", "") or "pipeline_failed")
    return RuntimeError(f"Export failed at {failed_phase or 'pipeline'}: {detail}")


def _read_json_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        doc = read_json(path)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, Mapping) else {}


def _rule_candidate_counts(store: ReviewStore, orch_res: Any) -> tuple[int, int]:
    translate_rec = _phase_record(orch_res, "translate")
    if translate_rec is None or getattr(translate_rec, "skipped", False):
        return 0, 0
    ctx_doc = _read_json_mapping(
        store.project / "project" / "artifacts" / "translate" / "context.json"
    )
    distillation = ctx_doc.get("rule_distillation")
    if not isinstance(distillation, Mapping):
        return 0, 0
    return int(distillation.get("promoted") or 0), int(distillation.get("staged") or 0)


def _deliverables(results_dir: Path) -> list[dict[str, Any]]:
    deliverables: list[dict[str, Any]] = []
    for fname in (
        "target.docx", "target.md", "source.md",
        "final_approved.tsv", "summary.json", "summary.md",
    ):
        fpath = results_dir / fname
        if fpath.is_file():
            deliverables.append({
                "name": fname, "size": fpath.stat().st_size,
                "url": f"/api/download/{fname}",
            })
    return deliverables


def finalize_and_export(
    store: ReviewStore,
    *,
    pipeline_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Finalize reviewed translations, resume ingest → translate → export, and lock approved pairs."""
    if store.project is None or store.tsv_path is None:
        raise ValueError("No workspace loaded. Upload or open a project first.")
    rows = store.read_rows()
    pending = _pending_ids(rows)
    if pending:
        raise ValueError(
            f"Cannot finalize: {len(pending)} flagged segment(s) still pending review "
            f"(first: {pending[0]})."
        )
    if not rows and not workspace_source_paths(store.project):
        raise ValueError("No segments to export: the project has no source files.")

    review_source = _sync_canonical_tsv(store)
    store.export_decisions_json()
    cfg = {**dict(pipeline_config or {}), "review_tsv_path": str(review_source)}
    decisions = _load_decisions(store.project)
    _target_doc, segments, _drafts_by_id = assemble_export_document(store.project, decisions)
    approved_ids = _approved_ids(rows, decisions)
    _validate_human_overrides(store, segments, decisions, cfg)
    restore_source_config(store.project, cfg)
    orch_res = PhaseOrchestrator(store.project, config=cfg, resume=True).run()
    if not orch_res.passed:
        raise _orchestrator_failure(orch_res)
    doc_path = store.project / "project" / "artifacts" / "export" / "target_document.json"
    if not doc_path.is_file():
        raise RuntimeError("export did not produce target_document.json.")
    promoted_n, staged_n = _rule_candidate_counts(store, orch_res)
    results_dir = store.project / "results"
    return {
        "exported": True,
        "mode": "pipeline",
        "results_dir": str(results_dir),
        "approved_segments": len(approved_ids),
        "rule_candidates": {
            "promoted": promoted_n,
            "staged": staged_n,
            "proposals": promoted_n + staged_n,
        },
        "files": _deliverables(results_dir),
    }


__all__ = ["assemble_export_document", "finalize_and_export"]
