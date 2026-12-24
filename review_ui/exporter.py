"""Finalize & Export logic for reviewed workspaces (digital direct + full pipeline)."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from p0_core.decisions import decisions_file
from p0_core.docx_export import export_docx
from p0_core.io_utils import read_json, write_text_atomic
from p0_core.knowledge_home import TRUST_TIER_HUMAN
from p0_core.review_tsv import row_segment_ids, write_review_tsv
from p9_export.markdown_export import render_markdown
from review_ui.validator_api import validate_candidate_text

if TYPE_CHECKING:
    from review_ui.store import ReviewStore


def approved_segment_ids(
    rows: list[dict[str, str]],
    decisions: Mapping[str, str],
) -> set[str]:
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
    project: Path,
    decisions: Mapping[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Build target document, segment list, and original machine drafts from p3/p6 artifacts."""
    trans_path = project / "project" / "artifacts" / "p6_translate" / "translation.json"
    model_path = project / "project" / "artifacts" / "p3_document" / "document_model.json"
    trans_doc = read_json(trans_path) if trans_path.is_file() else {}
    model_doc = read_json(model_path) if model_path.is_file() else {}

    trans_by_id: dict[str, dict[str, Any]] = {
        str(s.get("segment_id") or ""): dict(s)
        for s in (trans_doc.get("segments") or ())
        if isinstance(s, dict) and s.get("segment_id")
    }
    drafts_by_id: dict[str, str] = {
        sid: str(seg.get("target_text") or "") for sid, seg in trans_by_id.items()
    }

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


def _validate_digital_export_segments(
    segments: list[dict[str, Any]],
    *,
    source_language: str,
    target_language: str,
    glossary: Mapping[str, Any] | None = None,
    terminology_dir: Path | str | None,
) -> None:
    """Fail closed when any exported segment fails deterministic QA gates."""
    failures: list[str] = []
    for seg in segments:
        source_text = str(seg.get("source_text") or "")
        target_text = str(seg.get("target_text") or "")
        if not source_text.strip() and not target_text.strip():
            continue
        report = validate_candidate_text(
            segment_id=str(seg.get("segment_id") or ""),
            source_text=source_text,
            candidate_text=target_text,
            source_language=source_language,
            target_language=target_language,
            glossary=glossary,
            terminology_dir=terminology_dir,
        )
        if not report["passed"]:
            codes = sorted({str(i.get("code") or "issue") for i in report["issues"]})
            failures.append(f"{seg.get('segment_id') or '<unknown>'} ({', '.join(codes)})")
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
    """Finalize reviewed translations, lock approved segments into central KB, and export.

    For full PDF projects (with ``p5_verify/source_lock.json``), runs the remaining
    phases through publication and adds ``results/target.docx``. Failure of the full
    pipeline fails closed instead of silently falling back to a draft export.
    For digital-only workspaces (.md/.docx/.txt), exports ``target.md``,
    ``source.md``, ``target.docx``, and ``final_approved.tsv`` into ``results/``.
    """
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
    approved_ids = approved_segment_ids(rows, decisions)

    results_dir = store.project / "results"

    p5_lock = store.project / "project" / "artifacts" / "p5_verify" / "source_lock.json"
    export_mode = "digital_direct"
    if p5_lock.is_file():
        from p0_core.orchestrator import PhaseOrchestrator
        from p0_core.phase_contract import CONTRACT_PHASES

        cfg = {
            **dict(pipeline_config or {}),
            "review_tsv_path": str(store.tsv_path),
        }
        orch_res = PhaseOrchestrator(
            store.project,
            required_phases=CONTRACT_PHASES,
            config=cfg,
            resume=True,
        ).run()
        if not orch_res.passed:
            failed_phase = getattr(orch_res, "failed_phase", None)
            record = next(
                (
                    r
                    for r in (getattr(orch_res, "records", None) or ())
                    if getattr(r, "phase", None) == failed_phase
                ),
                None,
            )
            codes = [
                str(i.get("code") if isinstance(i, Mapping) else i)
                for i in (getattr(record, "issues", None) or ())
                if i
            ]
            detail = ", ".join(codes) or str(
                getattr(orch_res, "status", "") or "pipeline_failed"
            )
            raise RuntimeError(
                f"Full pipeline export failed at {failed_phase or 'pipeline'}: {detail}"
            )
        p9_doc_path = (
            store.project / "project" / "artifacts" / "p9_export" / "target_document.json"
        )
        if not p9_doc_path.is_file():
            raise RuntimeError("p9_export did not produce target_document.json.")
        target_doc = read_json(p9_doc_path)
        export_mode = "full_pipeline"

    if export_mode == "digital_direct":
        cfg_langs = dict(pipeline_config or {})
        pure_mock = bool(cfg_langs.get("mock_mode")) and not callable(
            cfg_langs.get("translator")
        )
        if not pure_mock:
            trans_path = (
                store.project / "project" / "artifacts" / "p6_translate" / "translation.json"
            )
            trans_meta_raw = read_json(trans_path) if trans_path.is_file() else {}
            trans_meta: Mapping[str, Any] = (
                trans_meta_raw if isinstance(trans_meta_raw, Mapping) else {}
            )
            trans_glossary = (
                trans_meta.get("glossary")
                if isinstance(trans_meta.get("glossary"), Mapping)
                else {}
            )
            cfg_glossary = (
                cfg_langs.get("glossary")
                if isinstance(cfg_langs.get("glossary"), Mapping)
                else {}
            )
            effective_glossary = {**dict(trans_glossary), **dict(cfg_glossary)}
            _validate_digital_export_segments(
                segments,
                source_language=str(
                    cfg_langs.get("source_language")
                    or trans_meta.get("source_language")
                    or "en"
                ),
                target_language=str(
                    cfg_langs.get("target_language")
                    or trans_meta.get("target_language")
                    or "hu"
                ),
                glossary=effective_glossary,
                terminology_dir=store.knowledge_db.terminology_dir,
            )

    results_dir.mkdir(parents=True, exist_ok=True)

    if export_mode == "digital_direct":
        import time

        from p0_core.io_utils import sha256_file, write_json
        from p0_core.publication import _render_summary_md
        from p0_core.usage_tracker import aggregate_api_usage

        export_docx(target_doc, results_dir / "target.docx", text_key="target_text")
        pages = target_doc.get("pages") or []
        write_text_atomic(
            results_dir / "source.md",
            render_markdown(pages, "text", "Document (Source)"),
        )
        write_text_atomic(
            results_dir / "target.md",
            render_markdown(pages, "target_text", "Document (Target)"),
        )
        statuses = {seg["segment_id"]: ("passed", "") for seg in segments}
        write_review_tsv(
            results_dir / "final_approved.tsv",
            segments,
            "final_export",
            statuses,
        )
        published_map: dict[str, dict[str, Any]] = {}
        for fname in ("target.docx", "target.md", "source.md", "final_approved.tsv"):
            fpath = results_dir / fname
            if fpath.is_file():
                published_map[fname] = {
                    "path": f"results/{fname}",
                    "sha256": sha256_file(fpath),
                    "size": fpath.stat().st_size,
                }
        summary = {
            "schema_version": 1,
            "status": "complete",
            "run_id": str((pipeline_config or {}).get("run_id") or "studio-export"),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_language": str((pipeline_config or {}).get("source_language") or "en"),
            "target_language": str((pipeline_config or {}).get("target_language") or "hu"),
            "pdf_status": "not_requested",
            "stats": {
                "page_count": len(pages),
                "object_count": sum(len(p.get("objects", [])) for p in pages),
                "segment_count": len(segments),
            },
            "phase_timings": {},
            "api_usage": aggregate_api_usage(store.project),
            "gates": {"verified": True, "failed": [], "manifest_errors": []},
            "discrepancies": [],
            "release": {
                "schema_version": 1,
                "pdf_status": "not_requested",
                "deliverables": sorted(published_map.keys()),
                "editable": True,
            },
            "deliverables": published_map,
        }
        write_json(results_dir / "summary.json", summary)
        write_text_atomic(results_dir / "summary.md", _render_summary_md(summary))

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
    kb_counts = store.knowledge_db.sqlite_store.record_examples_batch(
        kb_rows, default_trust_tier=TRUST_TIER_HUMAN
    )

    deliverables: list[dict[str, Any]] = []
    for fname in (
        "target.pdf",
        "target.docx",
        "target.md",
        "source.md",
        "final_approved.tsv",
        "target.tex",
        "summary.json",
        "summary.md",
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
        "mode": export_mode,
        "results_dir": str(results_dir),
        "locked_examples": kb_counts["added"] + kb_counts["updated"],
        "files": deliverables,
    }


__all__ = ["approved_segment_ids", "assemble_export_document", "finalize_and_export"]
