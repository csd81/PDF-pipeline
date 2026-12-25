"""Target page assembly, PDF compilation, and target_document serialization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.docx_export import export_docx
from core.errors import InsufficientDiskSpaceError
from core.io_utils import (
    read_json,
    sha256_file,
    write_bytes_atomic,
    write_json,
    write_text_atomic,
)
from core.phase_contract import resolve_resource_limits
from core.phase_helpers import committed_artifact_path
from core.resources import ensure_disk_capacity
from core.tex_utils import compile_tex_to_pdf
from core.text_utils import coverage_key

from .pdf_verifier import _verify_pdf
from .reflow_latex import LayoutOverflowError, _safe_comment, render_target_latex


def normalize_pdf_mode(raw: Any) -> str:
    if raw is None or raw is False:
        return "not_requested"
    if raw is True:
        return "required"
    mode = str(raw).strip().lower()
    if mode in {"", "not_requested", "none", "off"}:
        return "not_requested"
    if mode in {"optional", "auto"}:
        return "optional"
    if mode in {"required", "require", "mandatory"}:
        return "required"
    return "invalid"


def _expansion_metrics(objects: list[dict[str, Any]], max_ratio: float, min_chars: int = 40) -> dict[str, Any]:
    entries: dict[str, Any] = {}
    over_ratio: list[str] = []
    src_total = tgt_total = 0
    for obj in objects:
        src_key = coverage_key(obj.get("text"))
        tgt_key = coverage_key(obj.get("target_text"))
        if len(src_key) < min_chars:
            continue
        src_total += len(src_key)
        tgt_total += len(tgt_key)
        ratio = round(len(tgt_key) / len(src_key), 4)
        entries[str(obj.get("id"))] = {"source_chars": len(src_key), "target_chars": len(tgt_key), "ratio": ratio}
        if ratio > max_ratio:
            over_ratio.append(str(obj.get("id")))
    document_ratio = round(tgt_total / src_total, 4) if src_total else 1.0
    # Planning budget applies to the document as a whole; normal short-block
    # language expansion is absorbed across the layout.
    exceeded = (over_ratio or ["__document__"]) if document_ratio > max_ratio else []
    return {
        "max_ratio": max_ratio,
        "document_ratio": document_ratio,
        "exceeded": exceeded,
        "objects": entries,
    }


def _assemble_target_pages(
    project: Path, out_dir: Path, model: dict[str, Any], proof: dict[str, Any],
    figures_doc: dict[str, Any], *, figures_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[tuple[str, Path]]]:
    p10_dir = Path(figures_dir) if figures_dir is not None else committed_artifact_path(project, "translate")
    figures = figures_doc.get("figures") or {}
    proof_by_id = {s["segment_id"]: s for s in proof["segments"]}
    missing_translation: list[str] = []
    asset_paths: list[tuple[str, Path]] = []
    assets_dir = out_dir / "assets"
    copied_assets: dict[str, tuple[str, str]] = {}
    pages: list[dict[str, Any]] = []
    for p in model["pages"]:
        objs = []
        for o in p["objects"]:
            proof_seg = proof_by_id.get(o["id"]) or {}
            target_text = proof_seg.get("target_text")
            if target_text is None:
                missing_translation.append(o["id"])
                target_text = o["text"]
            obj = {**o, "target_text": target_text}
            if isinstance(proof_seg.get("target_table"), dict):
                obj["target_table"] = proof_seg["target_table"]
            figure = figures.get(o["id"])
            if isinstance(figure, dict):
                asset_file = figure.get("asset_file")
                copied_path = None
                copied_sha = figure.get("asset_sha256")
                if isinstance(asset_file, str) and asset_file:
                    source = p10_dir / asset_file
                    if source.is_file():
                        if asset_file not in copied_assets:
                            assets_dir.mkdir(parents=True, exist_ok=True)
                            name = f"{len(copied_assets) + 1:03d}_{_safe_comment(Path(asset_file).stem)}{Path(asset_file).suffix}"
                            dest = assets_dir / name
                            copied_sha = sha256_file(source)
                            write_bytes_atomic(dest, source.read_bytes())
                            copied_assets[asset_file] = (f"assets/{name}", copied_sha)
                            asset_paths.append((f"figure_asset_{Path(name).stem}", dest))
                        copied_path, copied_sha = copied_assets[asset_file]
                obj["figure"] = {
                    "asset_path": copied_path, "sha256": copied_sha,
                    "disposition": figure.get("disposition"), "bbox": figure.get("bbox"),
                    "labels": [
                        {"label_id": l.get("label_id"), "source_text": l.get("source_text"),
                         "target_text": l.get("target_text"), "bbox": l.get("bbox")}
                        for l in figure.get("labels", []) if isinstance(l, dict)
                    ],
                }
            objs.append(obj)
        pages.append({**p, "objects": objs})
    objects = [o for p in pages for o in p["objects"]]
    return pages, objects, missing_translation, asset_paths


def _compile_target_pdf(
    project: Path, out_dir: Path, config: dict[str, Any], pages: list[dict[str, Any]],
    objects: list[dict[str, Any]], proof: dict[str, Any], asset_paths: list[tuple[str, Path]],
    *, source_pdf_path: Path | None = None,
) -> dict[str, Any]:
    pdf_mode = normalize_pdf_mode(config.get("pdf_mode", "not_requested"))
    result: dict[str, Any] = {
        "pdf_mode": pdf_mode, "pdf_status": "not_requested", "pdf_path": None,
        "tex_path": None, "error": "", "verification": {},
    }
    if pdf_mode == "invalid":
        result["pdf_status"] = "failed"
        result["error"] = "invalid_pdf_mode"
        return result
    if pdf_mode not in {"optional", "required"}:
        return result
    tex_path = out_dir / "target.tex"
    candidate_pdf = out_dir / "target.pdf"
    source_pdf = (
        Path(source_pdf_path)
        if source_pdf_path is not None
        else committed_artifact_path(project, "ingest", "source.pdf")
    )
    vector_assets: list[tuple[str, Path]] = []
    cpu_workers = resolve_resource_limits(config)["cpu"]
    try:
        ensure_disk_capacity(candidate_pdf, 0, safety_bytes=int(config.get("min_free_disk_bytes") or 0))
        compile_allowed, compile_error = True, ""
    except InsufficientDiskSpaceError as exc:
        compile_allowed = False
        compile_error = "insufficient_disk_space"
        result["error"] = str(exc)
    if compile_allowed:
        try:
            rendered = render_target_latex(
                {"pages": pages}, source_pdf=source_pdf, out_dir=out_dir,
                vector_asset_paths=vector_assets, cpu_workers=cpu_workers,
            )
        except LayoutOverflowError as exc:
            result["layout_overflows"] = [{"page": exc.page, "ids": exc.item_ids}]
            result["error"] = "layout_flow_overflow"
            compile_allowed = False
            ok = False
            compile_error = "layout_flow_overflow"
        else:
            write_text_atomic(tex_path, rendered)
            result["tex_path"] = tex_path
            asset_paths.extend(vector_assets)
            ok, compile_error = compile_tex_to_pdf(
                tex_path, candidate_pdf, out_dir,
                compiler=config.get("target_pdf_compiler") or config.get("tex_compiler"),
                engine=str(config.get("target_pdf_engine") or config.get("tex_engine") or "tectonic"),
                timeout_s=float(config.get("tex_timeout_s") or 120.0),
            )
    else:
        ok = False
    if ok:
        verification = _verify_pdf(candidate_pdf, objects, {
            "pages": pages, "lock_id": proof["lock_id"],
            "source_language": proof.get("source_language") or config.get("source_language") or "en",
            "target_language": proof.get("target_language") or config.get("target_language") or "hu",
        }, cpu_workers=cpu_workers)
        result["verification"] = verification
        if verification.get("verified"):
            result["pdf_status"] = "published"
            result["pdf_path"] = candidate_pdf
        else:
            result["error"] = verification.get("error") or "target_pdf_verification_failed"
    else:
        result["error"] = compile_error or "target_pdf_compile_failed"
    if result["pdf_status"] != "published":
        result["pdf_status"] = "not_feasible" if pdf_mode == "optional" else "failed"
        try:
            candidate_pdf.unlink()
        except OSError:
            pass
    return result


def build_target(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, s1_dir: Path | None = None, s2_dir: Path | None = None,
) -> dict[str, Any]:
    if s1_dir is not None and s2_dir is not None:
        s1_root, s2_root = Path(s1_dir), Path(s2_dir)
        locked_model = s1_root / "locked" / "document_model.json"
        model = read_json(locked_model if locked_model.is_file() else (s1_root / "document_model.json"))
        proof_file = s2_root / "proofread_final.json"
        if not proof_file.is_file():
            proof_file = s2_root / "translation.json"
        proof = read_json(proof_file)
        figures_file = s2_root / "figures.json"
        figures_doc = read_json(figures_file) if figures_file.is_file() else {"figures": {}}
        fig_root: Path | None = s2_root if figures_file.is_file() else None
        src_pdf: Path | None = s1_root / "source.pdf"
    else:
        model = read_json(committed_artifact_path(project, "ingest", "locked", "document_model.json"))
        proof = read_json(committed_artifact_path(project, "translate", "proofread_final.json"))
        figures_doc = read_json(committed_artifact_path(project, "translate", "figures.json"))
        fig_root = None
        src_pdf = None
    figures = figures_doc.get("figures") or {}
    pages, objects, missing_translation, asset_paths = _assemble_target_pages(
        project, out_dir, model, proof, figures_doc, figures_dir=fig_root,
    )
    max_ratio = float(config.get("max_expansion_ratio") or 1.25)
    expansion = _expansion_metrics(objects, max_ratio)
    compiled = _compile_target_pdf(
        project, out_dir, config, pages, objects, proof, asset_paths,
        source_pdf_path=src_pdf,
    )
    pdf_mode = compiled["pdf_mode"]
    pdf_status = compiled["pdf_status"]
    pdf_path = compiled["pdf_path"]
    tex_path = compiled["tex_path"]
    error = compiled["error"]
    verification = compiled["verification"]
    out_path = out_dir / "target_document.json"
    doc = {
        "schema_version": 1, "lock_id": proof["lock_id"],
        "source_language": proof.get("source_language") or config.get("source_language") or "en",
        "target_language": proof.get("target_language") or config.get("target_language") or "hu",
        "pdf_mode": pdf_mode, "pdf_status": pdf_status,
        "pdf_path": pdf_path.name if pdf_path is not None else None,
        "pages": pages, "stats": {"page_count": len(pages), "object_count": len(objects)},
        "expansion": expansion, "pdf_verification": verification,
        "expected_figure_ids": list(figures.keys()),
        "missing_translation_ids": missing_translation,
        "missing_pdf_text_ids": verification.get("missing_text_ids", []),
        "layout_overflows": compiled.get("layout_overflows", []),
        "error": error,
    }
    write_json(out_path, doc)
    docx_path = export_docx(doc, out_dir / "target.docx", text_key="target_text")
    return {
        "passed": True, "path": out_path, "docx_path": docx_path, "doc": doc,
        "pdf_mode": pdf_mode, "pdf_status": pdf_status,
        "pdf_path": pdf_path, "tex_path": tex_path,
        "missing_translation": missing_translation,
        "missing_texts": verification.get("missing_text_ids", []),
        "error": error, "out_dir": out_dir, "asset_paths": asset_paths,
        "pdf_verification": verification, "expansion": expansion,
        "layout_overflows": compiled.get("layout_overflows", []),
        "expected_figure_ids": list(figures.keys()),
    }
