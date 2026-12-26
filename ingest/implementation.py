"""Stage 1 phase: unified ingest and modeling."""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from core.geometry import normalize_page_origin
from core.io_utils import (
    canonical_json_hash,
    read_json,
    sha256_file,
    write_bytes_atomic,
    write_json,
)
from core.multiformat_ingest import DIGITAL_EXTENSIONS, ingest_to_document_model
from core.progress import ProgressCallback, notify_progress
from core.schema import copy_object_metadata
from pipeline.state import (
    PhaseRequest,
    PhaseResult,
    commit_phase_result,
    staging_phase_dir,
)
from . import extract_native as native_mod
from . import validator
from . import vision_implementation as p2_impl

SUPPORTED_INGEST_EXTENSIONS = frozenset({".pdf", *DIGITAL_EXTENSIONS})
_BBOX_SIZE = 4


def _pdf_is_scanned(pages: list[dict[str, Any]]) -> bool:
    """True when any non-blank page lacks a native text layer (scanned content)."""
    for page in pages:
        if not isinstance(page, dict) or page.get("is_blank"):
            continue
        if str(page.get("page_type") or "").casefold() == "scanned" or page.get("has_text_layer") is False:
            return True
    return False


def _digital_result(
    project: Path,
    out_dir: Path,
    source_path: Path,
    model: dict[str, Any],
    model_path: Path,
    *,
    source_format: str,
) -> dict[str, Any]:
    return {
        "passed": True,
        "mode": "digital",
        "strict": False,
        "source_format": source_format,
        "model_path": model_path,
        "doc": model,
        "roundtrip_ok": read_json(model_path) == model,
        "project": project,
        "out_dir": out_dir,
        "source_document": source_path,
        "asset_paths": [],
    }


def _document_model_object(obj: dict[str, Any], page_no: int, order: int) -> dict[str, Any]:
    bbox = obj.get("bbox")
    record: dict[str, Any] = {
        "id": str(obj.get("id") or f"p{page_no}_obj_{order}"),
        "page": page_no,
        "reading_order": order,
        "kind": str(obj.get("kind") or "paragraph"),
        "text": str(obj.get("text") or ""),
        "bbox": (
            [float(v) for v in bbox]
            if isinstance(bbox, list) and len(bbox) == _BBOX_SIZE
            else [36.0, 36.0, 550.0, 750.0]
        ),
        "section": str(obj.get("section") or ""),
    }
    if isinstance(obj.get("labels"), list):
        record["labels"] = obj["labels"]
    if isinstance(obj.get("asset_path"), str) and obj["asset_path"]:
        record["asset_path"] = obj["asset_path"]
    if obj.get("furniture"):
        record["furniture"] = True
    for key in ("font_names", "font_sizes", "primary_font_size", "primary_font_name"):
        if key in obj:
            record[key] = obj[key]
    copy_object_metadata(obj, record)
    return record


def _document_model_assets(
    page: dict[str, Any], page_no: int, prefix: str, use_vision: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    assets: list[dict[str, Any]] = []
    image_objects: list[dict[str, Any]] = []
    for image in page.get("images") or []:
        if not isinstance(image, dict) or not image.get("asset_file"):
            continue
        source_file = str(image["asset_file"])
        asset_path = f"{prefix}/{source_file}"
        assets.append({
            "id": image.get("id"),
            "kind": "image",
            "bbox": image.get("bbox"),
            "width": image.get("width"),
            "height": image.get("height"),
            "sha256": image.get("sha256"),
            "source_phase": "ingest",
            "source_file": source_file,
            "asset_path": asset_path,
        })
        bbox = image.get("bbox")
        if not use_vision and isinstance(bbox, list) and len(bbox) == _BBOX_SIZE:
            image_objects.append({
                "id": str(image.get("id") or f"p{page_no}_img{len(image_objects) + 1}"),
                "page": page_no,
                "kind": "figure",
                "text": "",
                "bbox": [float(v) for v in bbox],
                "section": "",
                "asset_path": asset_path,
            })
    return assets, image_objects


def _document_model_page(
    raw_page: dict[str, Any], vis_page: dict[str, Any] | None, prefix: str,
) -> dict[str, Any]:
    page = normalize_page_origin(raw_page)
    pno = int(page["page"])
    vis = vis_page or {}
    regions = vis.get("regions") or []
    use_vision = bool(vis.get("vision_used") and regions)
    raw_items = regions if use_vision else list(page.get("blocks") or [])
    objects = [
        _document_model_object(obj, pno, order)
        for order, obj in enumerate(raw_items, 1) if isinstance(obj, dict)
    ]
    assets, image_objects = _document_model_assets(page, pno, prefix, use_vision)
    for image_obj in image_objects:
        image_obj["reading_order"] = len(objects) + 1
        objects.append(image_obj)
    return {
        "page": pno,
        "width": page["width"],
        "height": page["height"],
        "objects": objects,
        "decisions": [],
        "assets": assets,
    }


def _build_pdf_document_model(
    out_dir: Path,
    extracted_doc: dict[str, Any],
    vision_doc: dict[str, Any],
    *,
    asset_path_prefix: str = "project/artifacts/ingest/assets",
) -> tuple[dict[str, Any], Path, bool]:
    """Build canonical DocumentModel directly from native extraction and vision OCR."""
    vis_by_page = {
        int(p["page"]): p
        for p in vision_doc.get("pages", [])
        if isinstance(p, dict) and p.get("page") is not None
    }
    prefix = asset_path_prefix.rstrip("/")
    pages = [
        _document_model_page(raw, vis_by_page.get(int(raw["page"])), prefix)
        for raw in extracted_doc.get("pages", []) if isinstance(raw, dict)
    ]
    model: dict[str, Any] = {
        "schema_version": 1,
        "phase": "ingest",
        "source_sha256": extracted_doc["source_sha256"],
        "page_count": len(pages),
        "pages": pages,
    }
    out_path = out_dir / "document_model.json"
    write_json(out_path, model)
    return model, out_path, read_json(out_path) == model


def ingest_document(
    project: Path,
    out_dir: Path,
    source_path: Path,
    config: dict[str, Any],
    *,
    progress: ProgressCallback | None = None,
    asset_path_prefix: str | None = None,
) -> dict[str, Any]:
    ext = source_path.suffix.lower()
    if ext not in SUPPORTED_INGEST_EXTENSIONS:
        return {
            "passed": False,
            "error": f"unsupported_format:{ext}",
            "mode": "invalid",
            "source_format": ext.lstrip("."),
        }

    if ext in DIGITAL_EXTENSIONS:
        if not source_path.is_file() or source_path.stat().st_size == 0:
            return {"passed": False, "error": "empty_document", "mode": "digital"}
        notify_progress(
            progress,
            f"Reading digital {ext.lstrip('.').upper()} document "
            f"({source_path.stat().st_size / 1024.0:.1f} KB)",
        )
        archived = out_dir / f"source{ext}"
        write_bytes_atomic(archived, source_path.read_bytes())
        os.chmod(archived, 0o444)
        try:
            model = ingest_to_document_model(archived)
            model["phase"] = "ingest"
            model["source_filename"] = source_path.name
            model["source_sha256"] = sha256_file(source_path)
        except Exception as exc:  # noqa: BLE001 - parser boundary fails closed
            return {
                "passed": False,
                "error": "digital_parse_failed",
                "detail": f"{type(exc).__name__}: {exc}",
                "mode": "digital",
            }
        model_path = out_dir / "document_model.json"
        write_json(model_path, model)
        result = _digital_result(
            project, out_dir, source_path, model, model_path,
            source_format=ext.lstrip("."),
        )
        result["archived"] = archived
        return result

    notify_progress(progress, "Inspecting source PDF (page inventory and readability)...")

    ingest_res = native_mod.ingest_pdf(project, out_dir, source_path, config)
    if not ingest_res.get("passed"):
        return {
            "passed": False, "error": ingest_res.get("error", "ingest_failed"),
            "mode": "pdf", "source_format": ext.lstrip("."),
            "p1": {"passed": False, "error": ingest_res.get("error", "ingest_failed"), "ingest": ingest_res, "extract": {}},
        }
    notify_progress(progress, "Extracting native PDF text, fonts, images, and drawings...")
    extract_res = native_mod.extract_native(project, out_dir, config, p1_dir=out_dir)
    if not extract_res.get("passed"):
        return {
            "passed": False, "error": extract_res.get("error", "extract_failed"),
            "mode": "pdf", "source_format": ext.lstrip("."),
            "p1": {"passed": False, "error": extract_res.get("error", "extract_failed"), "ingest": ingest_res, "extract": extract_res},
        }
    extracted_pages = list(extract_res.get("doc", {}).get("pages", []))
    scanned_pdf = _pdf_is_scanned(extracted_pages)
    page_count = len(extracted_pages)
    if scanned_pdf:
        notify_progress(progress, f"Scanned PDF detected ({page_count} page(s)) — extracting text via vision OCR")
    else:
        notify_progress(progress, f"Born-digital PDF detected ({page_count} page(s))")
    p1_res = {
        "passed": True, "ingest": ingest_res, "extract": extract_res,
        "archived": ingest_res["archived"], "inventory_path": ingest_res["inventory_path"],
        "inventory": ingest_res["inventory"], "path": extract_res["path"],
        "doc": extract_res["doc"], "out_dir": out_dir, "asset_paths": extract_res.get("asset_paths", []),
    }

    notify_progress(progress, "Running vision analysis and layout pass...")
    p2_res = p2_impl.run_vision(project, out_dir, config, p1_dir=out_dir, progress=progress)
    if not p2_res.get("passed"):
        return {
            "passed": False, "error": p2_res.get("error", "vision_failed"),
            "mode": "pdf", "source_format": ext.lstrip("."), "p1": p1_res, "p2": p2_res,
        }

    notify_progress(progress, "Assembling DocumentModel...")
    model, model_path, roundtrip_ok = _build_pdf_document_model(
        out_dir, extract_res["doc"], p2_res["doc"],
        asset_path_prefix=asset_path_prefix or "project/artifacts/ingest/assets",
    )
    object_count = sum(len(p.get("objects", [])) for p in model.get("pages", []))
    notify_progress(progress, f"DocumentModel ready: {page_count} page(s), {object_count} object(s)")

    asset_paths: list[tuple[str, Path]] = []
    for key, path in p1_res.get("asset_paths", []):
        asset_paths.append((key, path))
    for idx, snapshot in enumerate(p2_res.get("snapshots", []), 1):
        asset_paths.append((f"page_snapshot_{idx:03d}", snapshot))

    return {
        "passed": True,
        "mode": "pdf",
        "strict": False,
        "scanned_pdf": scanned_pdf,
        "source_format": ext.lstrip("."),
        "archived": p1_res["archived"],
        "inventory_path": p1_res["inventory_path"],
        "extracted_path": p1_res["path"],
        "vision_path": p2_res["path"],
        "model_path": model_path,
        "doc": model,
        "roundtrip_ok": roundtrip_ok,
        "p1": p1_res,
        "p2": p2_res,
        "project": project,
        "out_dir": out_dir,
        "asset_paths": asset_paths,
    }


def _relative_to_or_str(path: Path | str, root: Path) -> str:
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(candidate.resolve())


def _merge_component_models(
    out_dir: Path,
    source_paths: list[Path],
    components: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[str, Path]]]:
    """Merge per-source DocumentModels into one sequentially paged canonical model."""
    merged_pages: list[dict[str, Any]] = []
    source_files: list[dict[str, Any]] = []
    page_map: list[dict[str, Any]] = []
    asset_paths: list[tuple[str, Path]] = []
    for index, (source_path, comp) in enumerate(zip(source_paths, components), start=1):
        comp_pages = (comp.get("doc") or {}).get("pages") or []
        page_start = len(merged_pages) + 1
        asset_prefix = f"project/artifacts/ingest/sources/source_{index:03d}/assets"
        for local_page in comp_pages:
            if not isinstance(local_page, dict):
                continue
            global_page = len(merged_pages) + 1
            old_page = local_page.get("page")
            page = deepcopy(local_page)
            page["page"] = global_page
            page["source_index"] = index
            page["source_file"] = source_path.name
            page["source_page"] = old_page
            preserve_ids = index == 1 and global_page == old_page
            asset_path_by_file: dict[str, str] = {}
            for asset in page.get("assets") or []:
                if not isinstance(asset, dict):
                    continue
                source_file = str(asset.get("source_file") or "")
                if source_file:
                    canonical_asset_path = f"{asset_prefix}/{source_file}"
                    asset["asset_path"] = canonical_asset_path
                    asset_path_by_file[source_file] = canonical_asset_path
                if not preserve_ids and asset.get("id"):
                    old_id = str(asset["id"])
                    suffix = old_id.split("_", 1)[1] if "_" in old_id else old_id
                    asset["id"] = f"p{global_page}_{suffix}"
            for order, obj in enumerate(page.get("objects") or [], start=1):
                if not isinstance(obj, dict):
                    continue
                old_obj_id = str(obj.get("id") or "")
                old_asset_path = str(obj.get("asset_path") or "")
                obj["page"] = global_page
                if not preserve_ids or not obj.get("id"):
                    obj["id"] = f"p{global_page}_b{order}"
                new_obj_id = str(obj["id"])
                if new_obj_id != old_obj_id and isinstance(obj.get("labels"), list):
                    for l_idx, lbl in enumerate(obj["labels"], start=1):
                        if isinstance(lbl, dict):
                            lbl["label_id"] = f"{new_obj_id}_l{l_idx}"
                if old_asset_path:
                    asset_name = Path(old_asset_path).name
                    if asset_name in asset_path_by_file:
                        obj["asset_path"] = asset_path_by_file[asset_name]
                    elif (
                        "assets/" in old_asset_path
                        and f"/sources/source_{index:03d}/" not in old_asset_path
                    ):
                        obj["asset_path"] = f"{asset_prefix}/{asset_name}"
            merged_pages.append(page)
            page_map.append({
                "page": global_page,
                "component_index": index - 1,
                "source_page": old_page,
            })
        source_files.append({
            "source_index": index,
            "filename": source_path.name,
            "sha256": sha256_file(source_path) if source_path.is_file() else "",
            "format": comp.get("source_format") or source_path.suffix.lstrip("."),
            "mode": comp.get("mode"),
            "page_start": page_start,
            "page_count": len(comp_pages),
            "archived": _relative_to_or_str(comp["archived"], out_dir) if comp.get("archived") else "",
        })
        for key, path in comp.get("asset_paths") or []:
            asset_paths.append((f"source_{index:03d}_{key}", Path(path)))
    source_digest = canonical_json_hash([
        {"filename": item["filename"], "sha256": item["sha256"]} for item in source_files
    ])
    merged: dict[str, Any] = {
        "schema_version": 1,
        "phase": "ingest",
        "source_sha256": source_digest,
        "source_filename": " + ".join(item["filename"] for item in source_files),
        "source_format": "multi",
        "source_files": source_files,
        "page_count": len(merged_pages),
        "pages": merged_pages,
    }
    return merged, page_map, asset_paths


def ingest_documents(
    project: Path,
    out_dir: Path,
    source_paths: list[Path] | tuple[Path, ...],
    config: dict[str, Any],
    *,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Ingest one or more source files into a single canonical DocumentModel."""
    paths = [Path(path) for path in source_paths]
    if not paths:
        return {"passed": False, "error": "missing_source_document", "mode": "multi"}
    if len(paths) == 1:
        return ingest_document(project, out_dir, paths[0], config, progress=progress)

    for index, source_path in enumerate(paths, start=1):
        ext = source_path.suffix.lower()
        if ext not in SUPPORTED_INGEST_EXTENSIONS:
            return {
                "passed": False,
                "error": f"unsupported_format:{ext}",
                "mode": "multi",
                "failed_source": source_path.name,
                "source_index": index,
            }
        if not source_path.is_file():
            return {
                "passed": False,
                "error": "missing_source_document",
                "mode": "multi",
                "failed_source": source_path.name,
                "source_index": index,
            }
        if source_path.stat().st_size == 0:
            return {
                "passed": False,
                "error": "empty_document",
                "mode": "multi",
                "failed_source": source_path.name,
                "source_index": index,
            }

    components: list[dict[str, Any]] = []
    for index, source_path in enumerate(paths, start=1):
        sub_out = out_dir / "sources" / f"source_{index:03d}"
        sub_out.mkdir(parents=True, exist_ok=True)
        asset_prefix = f"project/artifacts/ingest/sources/source_{index:03d}/assets"
        notify_progress(
            progress,
            f"Importing source {index}/{len(paths)}: {source_path.name}",
        )
        comp = ingest_document(
            project, sub_out, source_path, config,
            progress=progress, asset_path_prefix=asset_prefix,
        )
        if not comp.get("passed"):
            return {
                "passed": False,
                "error": comp.get("error", "ingest_failed"),
                "mode": "multi",
                "failed_source": source_path.name,
                "source_index": index,
                "components": components,
            }
        components.append(comp)

    merged_model, page_map, asset_paths = _merge_component_models(out_dir, paths, components)
    model_path = out_dir / "document_model.json"
    write_json(model_path, merged_model)
    notify_progress(
        progress,
        f"Combined {len(paths)} source file(s) into {merged_model['page_count']} page(s) "
        f"and {sum(len(p.get('objects', [])) for p in merged_model['pages'])} object(s)",
    )
    return {
        "passed": True,
        "mode": "multi",
        "strict": any(bool(comp.get("strict")) for comp in components),
        "scanned_pdf": any(bool(comp.get("scanned_pdf")) for comp in components),
        "source_format": "multi",
        "model_path": model_path,
        "doc": merged_model,
        "roundtrip_ok": read_json(model_path) == merged_model,
        "components": components,
        "source_files": merged_model["source_files"],
        "page_map": page_map,
        "asset_paths": asset_paths,
        "project": project,
        "out_dir": out_dir,
    }


def _resolve_source_paths(request: PhaseRequest, cfg: dict) -> list[Path]:
    raw = cfg.get("source_documents")
    paths: list[Path] = []
    if isinstance(raw, (list, tuple)) and raw:
        for item in raw:
            candidate = Path(str(item))
            if not candidate.is_absolute():
                candidate = Path(request.project) / candidate
            paths.append(candidate.resolve())
    else:
        src = (
            request.input_path("source_document")
            or request.input_path("source_pdf")
            or request.input_path("source")
        )
        if src is not None:
            paths.append(Path(src))
    return paths


class IngestPhase:
    phase = "ingest"

    def run(self, request: PhaseRequest) -> PhaseResult:
        cfg = dict(request.config)
        source_paths = _resolve_source_paths(request, cfg)
        if not source_paths or any(not path.is_file() for path in source_paths):
            v = {"status": "failed", "passed": False, "issues": [{"code": "missing_source_document"}]}
            q = {"status": "not_evaluated", "passed": False}
            return commit_phase_result(
                phase=self.phase, project=request.project,
                validator_report=v, qa_report=q, inputs={}, outputs={}, config=cfg,
            )

        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        progress = request.progress
        ingest_progress = (
            (lambda message: progress(f"ingest: {message}"))
            if callable(progress) else None
        )
        res = ingest_documents(
            request.project, staged, source_paths, cfg, progress=ingest_progress,
        )
        if callable(progress):
            progress("ingest: validating outputs and page gates")
        v = validator.validate(res)
        q = validator.evaluate(res, cfg)
        outputs: dict = {}
        detail: dict = {}

        if res.get("passed"):
            model = res["doc"]
            pages = model.get("pages", [])
            outputs["document_model"] = res["model_path"]
            if res.get("archived") is not None and getattr(res["archived"], "is_file", lambda: False)():
                outputs["source_document"] = res["archived"]
            if res.get("mode") != "digital":
                for key, res_key in (
                    ("source_pdf", "archived"),
                    ("inventory", "inventory_path"),
                    ("extracted", "extracted_path"),
                    ("vision", "vision_path"),
                ):
                    value = res.get(res_key)
                    if value is not None and getattr(value, "is_file", lambda: False)():
                        outputs[key] = value
                for key, asset_path in res.get("asset_paths", []):
                    outputs[key] = asset_path
            detail = {
                "mode": res.get("mode"),
                "strict": bool(res.get("strict")),
                "scanned_pdf": bool(res.get("scanned_pdf")),
                "source_format": res.get("source_format"),
                "source_count": len(source_paths),
                "source_files": [
                    item.get("filename") for item in (res.get("source_files") or [])
                ] if isinstance(res.get("source_files"), list) else [path.name for path in source_paths],
                "page_count": len(pages),
                "object_count": sum(len(p.get("objects", [])) for p in pages),
            }

        inputs: dict[str, Path] = {"source_document": source_paths[0]}
        for index, path in enumerate(source_paths[1:], start=2):
            inputs[f"source_document_{index}"] = path
        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            validator_report=v,
            qa_report=q,
            inputs=inputs,
            outputs=outputs,
            staged_dir=staged,
            config=cfg,
            detail=detail,
        )


phase = IngestPhase()
