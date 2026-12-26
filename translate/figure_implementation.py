"""Copy extracted figure assets and translate figure text labels."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.config import RuntimeConfig
from core.execution import invoke_tracked_callable, run_bounded
from core.geometry import bbox_area as _area, normalize_page_origin
from core.io_utils import read_json, sha256_bytes, sha256_file, write_bytes_atomic, write_json
from core.protocols import TranslationProvider
from core.schema import is_visual_object as _is_visual
from core.text_utils import safe_filename_stem
from pipeline.decisions import load_decisions
from pipeline.pre_translation import extract_protected_tokens, has_translatable_letters as _has_letters
from pipeline.state import committed_artifact_path, resolve_document_model_path

_BBOX_SIZE = 4


def _source_asset(assets: list[dict[str, Any]], bbox: list[float]) -> dict[str, Any] | None:
    best: tuple[float, dict[str, Any]] | None = None
    for asset in assets:
        abox = asset.get("bbox")
        if asset.get("source_phase") != "ingest" or not isinstance(abox, list) or len(abox) != _BBOX_SIZE:
            continue
        try:
            box = [float(v) for v in abox]
            inter = max(0.0, min(bbox[2], box[2]) - max(bbox[0], box[0])) * max(
                0.0, min(bbox[3], box[3]) - max(bbox[1], box[1]),
            )
            union = _area(bbox) + _area(box) - inter
            ratio = inter / union if union > 0 else 0.0
        except (TypeError, ValueError):
            continue
        if ratio > 0 and (best is None or ratio > best[0]):
            best = (ratio, asset)
    return best[1] if best else None


def _load_figure_context(
    project: Path, config: dict[str, Any],
    *, s1_dir: Path | None = None, context_path: Path | None = None,
) -> dict[str, Any]:
    s1_root = Path(s1_dir) if s1_dir is not None else committed_artifact_path(project, "ingest")
    model = read_json(resolve_document_model_path(project, ingest_dir=s1_root))
    assets_dir_by_page: dict[int, Path] = {}
    is_multi = isinstance(model, dict) and (model.get("source_format") == "multi" or bool(model.get("source_files")))
    if is_multi:
        for page in model.get("pages", []) or []:
            if isinstance(page, dict):
                pno = int(page.get("page") or 0)
                src_idx = int(page.get("source_index") or 0)
                assets_dir_by_page[pno] = s1_root / "sources" / f"source_{src_idx:03d}" / "assets"
    ctx_file = Path(context_path) if context_path is not None else committed_artifact_path(project, "translate", "context.json")
    context = read_json(ctx_file) if ctx_file.is_file() else {}
    rt = RuntimeConfig.from_mapping(config)
    return {
        "p1_assets_dir": s1_root / "assets",
        "assets_dir_by_page": assets_dir_by_page,
        "model": model,
        "lock_id": str(model.get("source_sha256") or ""),
        "glossary": dict(context.get("glossary") or config.get("glossary") or {}),
        "source_lang": str(context.get("source_lang") or rt.source_language),
        "target_lang": str(context.get("target_lang") or rt.target_language),
        "decisions": load_decisions(project, config),
    }


def _copy_source_asset(
    source_asset: dict[str, Any] | None, assets_dir: Path, figures_dir: Path, safe_id: str,
) -> tuple[str | None, str | None, Path | None]:
    if source_asset is None:
        return None, None, None
    source_file = str(source_asset.get("source_file") or "")
    candidate = assets_dir / source_file
    if not (candidate.is_file() and sha256_file(candidate) == source_asset.get("sha256")):
        return None, None, None
    raw_bytes = candidate.read_bytes()
    figures_dir.mkdir(parents=True, exist_ok=True)
    dest = figures_dir / f"{safe_id}{Path(source_file).suffix or '.bin'}"
    write_bytes_atomic(dest, raw_bytes)
    return f"figures/{dest.name}", sha256_bytes(raw_bytes), dest


def translate_images(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, s1_dir: Path | None = None, context_path: Path | None = None,
) -> dict[str, Any]:
    ctx = _load_figure_context(project, config, s1_dir=s1_dir, context_path=context_path)
    model, decisions = ctx["model"], ctx["decisions"]
    glossary, target_lang = ctx["glossary"], ctx["target_lang"]
    translator: TranslationProvider | None = config.get("figure_translator") or config.get("translator")
    figures_dir = out_dir / "figures"
    mock_mode = bool(config.get("mock_mode"))

    figure_items: list[dict[str, Any]] = []
    translation_jobs: list[tuple[int, int, dict[str, Any]]] = []

    for raw_page in model.get("pages", []):
        page = normalize_page_origin(raw_page)
        pno = int(page.get("page") or 0)
        assets = [a for a in page.get("assets") or [] if isinstance(a, dict)]
        page_assets_dir = ctx["assets_dir_by_page"].get(pno, ctx["p1_assets_dir"])
        for obj in page.get("objects", []):
            if not isinstance(obj, dict) or not _is_visual(obj):
                continue
            bbox = obj.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != _BBOX_SIZE:
                continue
            fig_box = [float(v) for v in bbox]
            oid = str(obj["id"])
            raw_labels = list(obj.get("labels")) if isinstance(obj.get("labels"), list) else []
            source_asset = _source_asset(assets, fig_box)
            if not raw_labels and source_asset is None:
                continue

            fig_idx = len(figure_items)
            label_specs: list[dict[str, Any]] = []
            translated_texts: list[str] = []
            for idx, raw in enumerate(raw_labels, 1):
                if not isinstance(raw, dict):
                    continue
                label_id = str(raw.get("label_id") or f"{oid}_l{idx}")
                source_text = str(raw.get("text") or raw.get("source_text") or "")
                target_text = source_text
                disposition = "protected"
                if label_id in decisions:
                    target_text, disposition = decisions[label_id], "translated"
                elif _has_letters(source_text):
                    if callable(translator):
                        hits = {k: v for k, v in glossary.items() if k and k.casefold() in source_text.casefold()}
                        payload = {
                            "label_id": label_id, "text": source_text, "source_text": source_text,
                            "object_id": oid, "page": pno, "kind": obj.get("kind", "figure"),
                            "protected_tokens": extract_protected_tokens(source_text),
                            "glossary_hits": hits,
                        }
                        translation_jobs.append((fig_idx, len(label_specs), payload))
                        target_text = ""
                    elif mock_mode:
                        target_text = f"[{target_lang.upper()}] {source_text}"
                    else:
                        return {
                            "passed": False, "error": "figure_translator_missing",
                            "doc": {"schema_version": 1, "lock_id": ctx["lock_id"],
                                    "source_language": ctx["source_lang"], "target_language": target_lang,
                                    "page_count": model.get("page_count", 0), "figures": {}},
                            "model": model, "out_dir": out_dir, "asset_paths": [], "decisions": decisions,
                        }
                    disposition = "translated"
                label_specs.append({"label_id": label_id, "source_text": source_text, "disposition": disposition, "raw": raw})
                translated_texts.append(target_text)

            figure_items.append({
                "oid": oid, "pno": pno, "kind": obj.get("kind", "figure"), "fig_box": fig_box,
                "source_asset": source_asset, "assets_dir": page_assets_dir,
                "label_specs": label_specs, "translated_texts": translated_texts,
            })

    if translation_jobs:
        def _translate_label(job: tuple[int, int, dict[str, Any]]) -> str:
            return str(invoke_tracked_callable(
                translator, job[2], glossary, project=project, phase="translate",
                config=config, default_provider="figure_translator", default_model="figure_translator",
            ))

        for (fig_idx, lbl_idx, _), text in zip(
            translation_jobs, run_bounded(_translate_label, translation_jobs, config.get("provider_max_workers")),
        ):
            figure_items[fig_idx]["translated_texts"][lbl_idx] = text

    figures: dict[str, Any] = {}
    asset_paths: list[tuple[str, Path]] = []
    for item in figure_items:
        oid = item["oid"]
        labels = [
            {
                "label_id": spec["label_id"],
                "source_text": spec["source_text"],
                "target_text": tgt,
                "bbox": [float(v) for v in spec["raw"]["bbox"]] if isinstance(spec["raw"].get("bbox"), list) and len(spec["raw"]["bbox"]) == _BBOX_SIZE else item["fig_box"],
                "disposition": spec["disposition"],
            }
            for spec, tgt in zip(item["label_specs"], item["translated_texts"])
        ]
        any_translated = any(lbl["target_text"] != lbl["source_text"] for lbl in labels)
        disposition = "translated" if any_translated else ("protected" if labels else "non_linguistic")
        safe_id = safe_filename_stem(oid)
        asset_file, asset_sha, dest_path = _copy_source_asset(item["source_asset"], item["assets_dir"], figures_dir, safe_id)
        if dest_path is not None:
            asset_paths.append((f"figure_asset_{safe_id}", dest_path))
        src_asset = item["source_asset"]
        figures[oid] = {
            "page": item["pno"],
            "kind": item["kind"],
            "bbox": item["fig_box"],
            "disposition": disposition,
            "source_asset": {"file": src_asset.get("source_file"), "sha256": src_asset.get("sha256")} if src_asset else None,
            "asset_file": asset_file,
            "asset_sha256": asset_sha,
            "labels": labels,
        }

    out_path = out_dir / "figures.json"
    doc = {
        "schema_version": 1,
        "lock_id": ctx["lock_id"],
        "source_language": ctx["source_lang"],
        "target_language": target_lang,
        "page_count": model.get("page_count", 0),
        "figures": figures,
    }
    write_json(out_path, doc)
    return {
        "passed": True,
        "path": out_path,
        "doc": doc,
        "model": model,
        "expected_lock_id": ctx["lock_id"],
        "out_dir": out_dir,
        "asset_paths": asset_paths,
        "decisions": decisions,
        "glossary": glossary,
    }
