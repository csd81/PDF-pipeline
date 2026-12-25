"""Finalize reviewed translations, publish deliverables, and lock human-approved pairs into the KB."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.decisions import decisions_file
from core.io_utils import read_json
from core.knowledge_home import TRUST_TIER_HUMAN
from core.orchestrator import PhaseOrchestrator
from core.review_tsv import row_segment_ids
from ui.validator_api import validate_candidate_text

if TYPE_CHECKING:
    from ui.store import ReviewStore


def approved_segment_ids(rows: list[dict[str, str]], decisions: Mapping[str, str]) -> set[str]:
    """Segments whose review rows are all passed/resolved, plus explicit human decisions."""
    approved = set(decisions)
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
            approved.add(sid)
    return approved


def assemble_export_document(
    project: Path, decisions: Mapping[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Build target document, segment list, and original machine drafts from canonical stage artifacts."""
    trans_root = project / "project" / "artifacts" / "translate"
    trans_candidates = (trans_root / "proofread_final.json", trans_root / "translation.json")
    ingest_root = project / "project" / "artifacts" / "ingest"
    model_candidates = (
        ingest_root / "locked" / "document_model.json",
        ingest_root / "document_model.json",
    )
    trans_path = next((p for p in trans_candidates if p.is_file()), None)
    model_path = next((p for p in model_candidates if p.is_file()), None)
    trans_doc = read_json(trans_path) if trans_path is not None else {}
    model_doc = read_json(model_path) if model_path is not None else {}

    trans_by_id: dict[str, dict[str, Any]] = {
        str(s.get("segment_id") or ""): dict(s)
        for s in (trans_doc.get("segments") or ())
        if isinstance(s, dict) and s.get("segment_id")
    }
    drafts_by_id = {sid: str(seg.get("target_text") or "") for sid, seg in trans_by_id.items()}

    pages: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    if isinstance(model_doc.get("pages"), list) and model_doc["pages"]:
        for page in model_doc["pages"]:
            pno = int(page.get("page") or 1)
            new_objs: list[dict[str, Any]] = []
            for obj in page.get("objects") or ():
                if not isinstance(obj, dict):
                    continue
                oid = str(obj.get("id") or "")
                seg = trans_by_id.get(oid, {})
                src = str(obj.get("text") or seg.get("source_text") or "")
                tgt = str(decisions.get(oid) or seg.get("target_text") or src)
                merged = {**obj, "target_text": tgt}
                if oid not in decisions and isinstance(seg.get("target_table"), dict):
                    merged["target_table"] = seg["target_table"]
                new_objs.append(merged)
                segments.append({
                    "segment_id": oid,
                    "page": pno,
                    "section": str(obj.get("section") or seg.get("section") or ""),
                    "source_text": src,
                    "target_text": tgt,
                })
            pages.append({**page, "objects": new_objs})
    else:
        objs: list[dict[str, Any]] = []
        for sid, seg in trans_by_id.items():
            src = str(seg.get("source_text") or "")
            tgt = str(decisions.get(sid) or seg.get("target_text") or src)
            objs.append({
                "id": sid,
                "kind": str(seg.get("kind") or "paragraph"),
                "section": str(seg.get("section") or ""),
                "text": src,
                "target_text": tgt,
            })
            segments.append({
                "segment_id": sid,
                "page": int(seg.get("page") or 1),
                "section": str(seg.get("section") or ""),
                "source_text": src,
                "target_text": tgt,
            })
        pages.append({"page": 1, "width": 595.0, "height": 842.0, "objects": objs})

    return {"schema_version": 1, "pages": pages}, segments, drafts_by_id


def _restore_source_config(project: Path, cfg: dict[str, Any]) -> None:
    """Restore ingest source input config so resumed stages fingerprint-match."""
    if cfg.get("source_document") and cfg.get("source_pdf"):
        return
    manifest_path = project / "project" / "artifacts" / "ingest" / "manifest.json"
    source_path = ""
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path)
            entry = ((manifest.get("inputs") or {}).get("source_document") or {})
            if isinstance(entry, Mapping):
                raw = str(entry.get("path") or "")
                if raw:
                    candidate = Path(raw)
                    if not candidate.is_absolute():
                        candidate = project / candidate
                    if candidate.is_file():
                        source_path = str(candidate.resolve())
        except (OSError, ValueError, TypeError):
            source_path = ""
    if not source_path:
        ingest_dir = project / "project" / "artifacts" / "ingest"
        for candidate in sorted(ingest_dir.glob("source.*")):
            if candidate.is_file():
                source_path = str(candidate.resolve())
                break
    if source_path:
        cfg.setdefault("source_document", source_path)
        cfg.setdefault("source_pdf", source_path)
        suffix = Path(source_path).suffix.lower()
        if suffix:
            cfg.setdefault("source_format", suffix.lstrip("."))
        if "strict_source_lock" not in cfg:
            cfg["strict_source_lock"] = suffix in {".pdf", ".tex"}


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


def _validate_human_overrides(
    store: ReviewStore,
    segments: list[dict[str, Any]],
    decisions: Mapping[str, str],
    config: Mapping[str, Any],
) -> None:
    """Fail closed if human-approved targets violate deterministic QA gates."""
    pure_mock = bool(config.get("mock_mode")) and not callable(config.get("translator"))
    if pure_mock:
        return
    glossary = _effective_glossary(store.project, config)
    failures: list[str] = []
    for seg in segments:
        sid = str(seg.get("segment_id") or "")
        if sid not in decisions:
            continue
        report = validate_candidate_text(
            segment_id=sid,
            source_text=str(seg.get("source_text") or ""),
            candidate_text=str(seg.get("target_text") or ""),
            source_language=str(config.get("source_language") or "en"),
            target_language=str(config.get("target_language") or "hu"),
            glossary=glossary,
            terminology_dir=store.knowledge_db.terminology_dir,
        )
        if not report["passed"]:
            codes = sorted({str(i.get("code") or "issue") for i in report["issues"]})
            failures.append(f"{sid} ({', '.join(codes)})")
    if failures:
        preview = "; ".join(failures[:5])
        suffix = "" if len(failures) <= 5 else f"; ... {len(failures) - 5} more"
        raise ValueError(
            f"Cannot finalize: deterministic QA failed on {len(failures)} segment(s): "
            f"{preview}{suffix}"
        )


def finalize_and_export(
    store: ReviewStore,
    *,
    pipeline_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Finalize reviewed translations, resume ingest → translate → export, and lock approved pairs."""
    if store.project is None or store.tsv_path is None:
        raise ValueError("No workspace loaded. Upload or open a project first.")
    rows = store.read_rows()
    pending = [
        row["alignment_id"]
        for row in rows
        if not row["proposed_target_text"].strip()
        and str(row.get("qa_status") or "").strip().casefold() != "passed"
    ]
    if pending:
        raise ValueError(
            f"Cannot finalize: {len(pending)} flagged segment(s) still pending review "
            f"(first: {pending[0]})."
        )

    store.export_decisions_json()
    dec_path = decisions_file(store.project, {})
    decisions: dict[str, str] = {}
    if dec_path.is_file():
        raw = read_json(dec_path)
        if isinstance(raw, dict):
            decisions = {str(k): str(v) for k, v in raw.items()}

    target_doc, segments, drafts_by_id = assemble_export_document(store.project, decisions)
    initial_drafts = dict(drafts_by_id)
    approved_ids = approved_segment_ids(rows, decisions)

    cfg = {**dict(pipeline_config or {}), "review_tsv_path": str(store.tsv_path)}
    _validate_human_overrides(store, segments, decisions, cfg)
    _restore_source_config(store.project, cfg)
    orch_res = PhaseOrchestrator(store.project, config=cfg, resume=True).run()
    if not orch_res.passed:
        failed_phase = getattr(orch_res, "failed_phase", None)
        record = next(
            (
                r for r in (getattr(orch_res, "records", None) or ())
                if getattr(r, "phase", None) == failed_phase
            ),
            None,
        )
        codes = [
            str(i.get("code") if isinstance(i, Mapping) else i)
            for i in (getattr(record, "issues", None) or ())
            if i
        ]
        detail = ", ".join(codes) or str(getattr(orch_res, "status", "") or "pipeline_failed")
        raise RuntimeError(f"Export failed at {failed_phase or 'pipeline'}: {detail}")

    doc_path = store.project / "project" / "artifacts" / "export" / "target_document.json"
    if not doc_path.is_file():
        raise RuntimeError("export did not produce target_document.json.")
    target_doc = read_json(doc_path)
    # Ensure segment list reflects the published target document while preserving
    # any pre-existing machine draft for contrastive KB memory.
    if isinstance(target_doc.get("pages"), list):
        _, segments, post_drafts = assemble_export_document(store.project, decisions)
        drafts_by_id = {
            **post_drafts,
            **{sid: text for sid, text in initial_drafts.items() if text},
        }

    results_dir = store.project / "results"
    kb_rows = [
        {
            "source_en": seg["source_text"],
            "approved_hu": seg["target_text"],
            "draft_hu": drafts_by_id.get(seg["segment_id"], ""),
            "trust_tier": TRUST_TIER_HUMAN,
            "domain": str((pipeline_config or {}).get("terminology_domain") or "ml"),
            "project_id": store.project.name,
            "alignment_id": f"{seg['segment_id']}:final",
            "page": int(seg.get("page") or 1),
        }
        for seg in segments
        if seg["segment_id"] in approved_ids
        and seg["source_text"].strip()
        and seg["target_text"].strip()
    ]
    kb_counts = store.knowledge_db.memory_store.record_examples_batch(
        kb_rows, default_trust_tier=TRUST_TIER_HUMAN
    )

    deliverables: list[dict[str, Any]] = []
    for fname in (
        "target.pdf", "target.docx", "target.md", "source.md",
        "final_approved.tsv", "target.tex", "summary.json", "summary.md",
    ):
        fpath = results_dir / fname
        if fpath.is_file():
            deliverables.append({
                "name": fname,
                "size": fpath.stat().st_size,
                "url": f"/api/download/{fname}",
            })

    return {
        "exported": True,
        "mode": "pipeline",
        "results_dir": str(results_dir),
        "locked_examples": kb_counts["added"] + kb_counts["updated"],
        "files": deliverables,
    }


__all__ = ["approved_segment_ids", "assemble_export_document", "finalize_and_export"]
