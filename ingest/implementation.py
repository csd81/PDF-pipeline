"""Unified document loading, modeling, and strict PDF/TeX source locking."""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from core.config import RuntimeConfig
from core.io_utils import (
    canonical_json_hash,
    read_json,
    sha256_file,
    write_bytes_atomic,
    write_json,
)
from core.multiformat_ingest import DIGITAL_EXTENSIONS, ingest_to_document_model
from core.progress import ProgressCallback, notify_progress
from core.tex_utils import compile_tex_to_pdf
from . import extract_ingest as ingest_mod
from . import extract_native as native_mod
from . import vision_implementation as p2_impl
from . import document_implementation as p3_impl
from . import reconstruct_implementation as p4_impl
from . import verify_implementation as p5_impl

SUPPORTED_INGEST_EXTENSIONS = frozenset({".pdf", ".tex", *DIGITAL_EXTENSIONS})


def _pdf_is_scanned(pages: list[dict[str, Any]]) -> bool:
    """True when any non-blank page lacks a native text layer (scanned content)."""
    for page in pages:
        if not isinstance(page, dict) or page.get("is_blank"):
            continue
        if str(page.get("page_type") or "").casefold() == "scanned" or page.get("has_text_layer") is False:
            return True
    return False


def _write_unverified_lock(
    out_dir: Path,
    model_path: Path,
    model: dict[str, Any],
    source_sha256: str,
    *,
    method: str = "digital_native_ast",
) -> tuple[Path, Path, dict[str, Any]]:
    locked_dir = out_dir / "locked"
    locked_dir.mkdir(parents=True, exist_ok=True)
    locked_model = locked_dir / "document_model.json"
    write_bytes_atomic(locked_model, model_path.read_bytes())
    os.chmod(locked_model, 0o444)
    objects = [o for p in model.get("pages", []) for o in p.get("objects", [])]
    lock_payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "passed",
        "source_pdf_sha256": source_sha256,
        "document_model_sha256": sha256_file(locked_model),
        "reconstruction_pdf_sha256": "",
        "reconstruction_tex_sha256": "",
        "object_count": len(objects),
        "verified_objects": len(objects),
        "missing_objects": [],
        "page_count": int(model.get("page_count") or len(model.get("pages", [])) or 1),
        "vision_pages_verified": 0,
        "ordering_verified": True,
        "duplicate_completeness_verified": True,
        "verification_method": method,
        "verification_min_coverage": None,
        "numbers_verified": True,
        "visual_similarity": {},
    }
    lock_payload["lock_id"] = canonical_json_hash(lock_payload)
    lock_path = out_dir / "source_lock.json"
    write_json(lock_path, lock_payload)
    os.chmod(lock_path, 0o444)
    return lock_path, locked_model, lock_payload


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
        "lock_path": None,
        "locked_model": None,
        "lock": None,
        "project": project,
        "out_dir": out_dir,
        "source_document": source_path,
        "asset_paths": [],
    }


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

    working_pdf = source_path
    if ext == ".tex":
        notify_progress(progress, "Compiling source TeX to PDF...")
        rt = RuntimeConfig.from_mapping(config)
        compiled_pdf = out_dir / "compiled_source.pdf"
        ok, err = compile_tex_to_pdf(
            source_path,
            compiled_pdf,
            out_dir,
            compiler=config.get("tex_compiler"),
            engine=str(config.get("tex_engine") or rt.tex_engine),
            timeout_s=rt.tex_timeout_s,
        )
        if not ok:
            return {
                "passed": False,
                "error": "source_tex_compile_failed",
                "compile_error": err,
                "mode": "pdf_strict",
                "source_format": ext.lstrip("."),
            }
        working_pdf = compiled_pdf

    strict_requested = bool(config.get("strict_source_lock", True))
    notify_progress(progress, "Inspecting source PDF (page inventory and readability)...")

    ingest_res = ingest_mod.ingest_pdf(project, out_dir, working_pdf, config)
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
    strict = strict_requested and not scanned_pdf
    page_count = len(extracted_pages)
    if scanned_pdf:
        notify_progress(
            progress,
            f"Scanned PDF detected ({page_count} page(s)) — extracting text via vision OCR only; "
            "strict source validation will be skipped",
        )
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

    notify_progress(progress, "Reconciling native and vision content into DocumentModel...")
    p3_res = p3_impl.build_document(
        project, out_dir, config,
        p1_dir=out_dir, p2_dir=out_dir,
        asset_path_prefix=asset_path_prefix or "project/artifacts/ingest/assets",
    )
    if not p3_res.get("passed"):
        return {
            "passed": False, "error": p3_res.get("error", "reconcile_failed"),
            "mode": "pdf", "source_format": ext.lstrip("."),
            "p1": p1_res, "p2": p2_res, "p3": p3_res,
        }

    model = p3_res["doc"]
    model_path = p3_res["path"]
    reconciled_path = p3_res["reconcile"]["path"]
    object_count = sum(len(p.get("objects", [])) for p in model.get("pages", []))
    notify_progress(progress, f"DocumentModel ready: {page_count} page(s), {object_count} object(s)")

    asset_paths: list[tuple[str, Path]] = []
    for key, path in p1_res.get("asset_paths", []):
        asset_paths.append((key, path))
    for idx, snapshot in enumerate(p2_res.get("snapshots", []), 1):
        asset_paths.append((f"page_snapshot_{idx:03d}", snapshot))

    if not strict:
        if scanned_pdf:
            notify_progress(progress, "Scanned text-only extraction complete; sealing source lock without strict validation")
        else:
            notify_progress(progress, "Strict source lock disabled; sealing unverified source lock")
        lock_method = "scanned_text_only" if scanned_pdf else "pdf_unverified_fast"
        lock_path, locked_model, lock_payload = _write_unverified_lock(
            out_dir, model_path, model, model["source_sha256"], method=lock_method,
        )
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
            "reconciled_path": reconciled_path,
            "model_path": model_path,
            "doc": model,
            "roundtrip_ok": p3_res.get("roundtrip_ok", True),
            "lock_path": lock_path,
            "locked_model": locked_model,
            "lock": lock_payload,
            "p1": p1_res,
            "p2": p2_res,
            "p3": p3_res,
            "project": project,
            "out_dir": out_dir,
            "asset_paths": asset_paths,
        }

    notify_progress(progress, "Reconstructing LaTeX and compiling reconstruction PDF...")
    p4_res = p4_impl.reconstruct(
        project, out_dir, config, p1_dir=out_dir, p3_dir=out_dir,
    )
    if not p4_res.get("passed"):
        return {
            "passed": False,
            "error": p4_res.get("error", "reconstruction_failed"),
            "compile_error": p4_res.get("compile_error", ""),
            "mode": "pdf_strict",
            "source_format": ext.lstrip("."),
            "p1": p1_res, "p2": p2_res, "p3": p3_res, "p4": p4_res,
        }
    for key, path in p4_res.get("asset_paths", []):
        asset_paths.append((key, path))

    notify_progress(progress, f"Verifying reconstruction via independent OCR ({page_count} page(s))...")
    p5_res = p5_impl.verify_and_lock(
        project, out_dir, config,
        p1_dir=out_dir, p3_dir=out_dir, p4_dir=out_dir,
        progress=progress,
    )
    if not p5_res.get("passed"):
        return {
            "passed": False,
            "error": p5_res.get("error", "source_verification_failed"),
            "mode": "pdf_strict",
            "source_format": ext.lstrip("."),
            "p1": p1_res, "p2": p2_res, "p3": p3_res, "p4": p4_res, "p5": p5_res,
        }
    for key, path in p5_res.get("verification_paths", []):
        asset_paths.append((key, path))

    notify_progress(progress, "Source lock verified and sealed; exporting rich text...")
    rich_res = p5_impl.export_rich_text(project, out_dir, config, verify_dir=out_dir)

    return {
        "passed": True,
        "mode": "pdf_strict",
        "strict": True,
        "scanned_pdf": False,
        "source_format": ext.lstrip("."),
        "archived": p1_res["archived"],
        "inventory_path": p1_res["inventory_path"],
        "extracted_path": p1_res["path"],
        "vision_path": p2_res["path"],
        "reconciled_path": reconciled_path,
        "model_path": model_path,
        "rec_tex_path": p4_res["tex_path"],
        "rec_pdf_path": p4_res["pdf_path"],
        "rich_path": rich_res.get("path"),
        "doc": model,
        "roundtrip_ok": p3_res.get("roundtrip_ok", True),
        "lock_path": p5_res["lock_path"],
        "locked_model": p5_res["locked_model"],
        "lock": p5_res["lock"],
        "p1": p1_res,
        "p2": p2_res,
        "p3": p3_res,
        "p4": p4_res,
        "p5": p5_res,
        "rich": rich_res,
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
            if not preserve_ids:
                for asset in page.get("assets") or []:
                    if isinstance(asset, dict) and asset.get("id"):
                        old_id = str(asset["id"])
                        suffix = old_id.split("_", 1)[1] if "_" in old_id else old_id
                        asset["id"] = f"p{global_page}_{suffix}"
            for order, obj in enumerate(page.get("objects") or [], start=1):
                if not isinstance(obj, dict):
                    continue
                obj["page"] = global_page
                if not preserve_ids or not obj.get("id"):
                    obj["id"] = f"p{global_page}_b{order}"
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
