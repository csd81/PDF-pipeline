"""Target page assembly and target_document serialization."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.config import RuntimeConfig
from core.docx_export import export_docx
from core.io_utils import read_json, sha256_file, write_bytes_atomic, write_json
from core.text_utils import safe_filename_stem
from pipeline.state import (
    committed_artifact_path,
    resolve_document_model_path,
    resolve_translation_path,
)


@dataclass
class _FigureContext:
    p10_dir: Path
    assets_dir: Path
    copied_assets: dict[str, tuple[str, str]] = field(default_factory=dict)
    asset_paths: list[tuple[str, Path]] = field(default_factory=list)


def _copy_figure_asset(asset_file: str, ctx: _FigureContext) -> tuple[str, str] | None:
    source = ctx.p10_dir / asset_file
    if not source.is_file():
        return None
    if asset_file not in ctx.copied_assets:
        ctx.assets_dir.mkdir(parents=True, exist_ok=True)
        stem = safe_filename_stem(Path(asset_file).stem, fallback="")
        name = f"{len(ctx.copied_assets) + 1:03d}_{stem}{Path(asset_file).suffix}"
        dest = ctx.assets_dir / name
        copied_sha = sha256_file(source)
        write_bytes_atomic(dest, source.read_bytes())
        ctx.copied_assets[asset_file] = (f"assets/{name}", copied_sha)
        ctx.asset_paths.append((f"figure_asset_{Path(name).stem}", dest))
    return ctx.copied_assets[asset_file]


def _assemble_figure(figure: dict[str, Any], ctx: _FigureContext) -> dict[str, Any]:
    asset_file = figure.get("asset_file")
    copied_sha = figure.get("asset_sha256")
    copied = None
    if isinstance(asset_file, str) and asset_file:
        copied = _copy_figure_asset(asset_file, ctx)
    copied_path, copied_sha = copied if copied is not None else (None, copied_sha)
    return {
        "asset_path": copied_path, "sha256": copied_sha,
        "disposition": figure.get("disposition"), "bbox": figure.get("bbox"),
        "labels": [
            {"label_id": lbl.get("label_id"), "source_text": lbl.get("source_text"),
             "target_text": lbl.get("target_text"), "bbox": lbl.get("bbox")}
            for lbl in figure.get("labels", []) if isinstance(lbl, dict)
        ],
    }


def _assemble_object(
    obj: dict[str, Any], proof_by_id: dict[str, Any],
    figures: dict[str, Any], ctx: _FigureContext,
) -> tuple[dict[str, Any], bool]:
    proof_seg = proof_by_id.get(obj["id"]) or {}
    target_text = proof_seg.get("target_text")
    missing = target_text is None
    if missing:
        target_text = obj["text"]
    assembled = {**obj, "target_text": target_text}
    if isinstance(proof_seg.get("target_table"), dict):
        assembled["target_table"] = proof_seg["target_table"]
    figure = figures.get(obj["id"])
    if isinstance(figure, dict):
        assembled["figure"] = _assemble_figure(figure, ctx)
    return assembled, missing


def _assemble_target_pages(
    project: Path, out_dir: Path, model: dict[str, Any], proof: dict[str, Any],
    figures_doc: dict[str, Any], *, figures_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[tuple[str, Path]]]:
    p10_dir = Path(figures_dir) if figures_dir is not None else committed_artifact_path(project, "translate")
    ctx = _FigureContext(p10_dir=p10_dir, assets_dir=out_dir / "assets")
    figures = figures_doc.get("figures") or {}
    proof_by_id = {s["segment_id"]: s for s in proof["segments"]}
    missing_translation: list[str] = []
    pages: list[dict[str, Any]] = []
    for p in model["pages"]:
        objs = []
        for o in p["objects"]:
            obj, missing = _assemble_object(o, proof_by_id, figures, ctx)
            if missing:
                missing_translation.append(o["id"])
            objs.append(obj)
        pages.append({**p, "objects": objs})
    objects = [o for p in pages for o in p["objects"]]
    return pages, objects, missing_translation, ctx.asset_paths


def build_target(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, s1_dir: Path | None = None, s2_dir: Path | None = None,
) -> dict[str, Any]:
    if s1_dir is not None and s2_dir is not None:
        s1_root, s2_root = Path(s1_dir), Path(s2_dir)
        model = read_json(resolve_document_model_path(project, ingest_dir=s1_root))
        proof = read_json(resolve_translation_path(project, translate_dir=s2_root))
        figures_file = s2_root / "figures.json"
        figures_doc = read_json(figures_file) if figures_file.is_file() else {"figures": {}}
        fig_root: Path | None = s2_root if figures_file.is_file() else None
    else:
        model = read_json(resolve_document_model_path(project))
        proof = read_json(resolve_translation_path(project))
        figures_doc = read_json(committed_artifact_path(project, "translate", "figures.json"))
        fig_root = None
    figures = figures_doc.get("figures") or {}
    pages, objects, missing_translation, asset_paths = _assemble_target_pages(
        project, out_dir, model, proof, figures_doc, figures_dir=fig_root,
    )
    rt = RuntimeConfig.from_mapping(config)
    out_path = out_dir / "target_document.json"
    doc = {
        "schema_version": 1, "lock_id": proof["lock_id"],
        "source_language": proof.get("source_language") or rt.source_language,
        "target_language": proof.get("target_language") or rt.target_language,
        "pages": pages, "stats": {"page_count": len(pages), "object_count": len(objects)},
        "expected_figure_ids": list(figures.keys()),
        "missing_translation_ids": missing_translation,
    }
    write_json(out_path, doc)
    docx_path = export_docx(doc, out_dir / "target.docx", text_key="target_text")
    return {
        "passed": True, "path": out_path, "docx_path": docx_path, "doc": doc,
        "missing_translation": missing_translation,
        "out_dir": out_dir, "asset_paths": asset_paths,
        "expected_figure_ids": list(figures.keys()),
    }
