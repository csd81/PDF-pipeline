from __future__ import annotations
from pathlib import Path
from typing import Any
from core.io_utils import read_json, write_json
from core.schema import copy_object_metadata


def build_model(project: Path, out_dir: Path, config: dict[str, Any],
                reconciled_path: Path | None = None,
                *, asset_path_prefix: str = "project/artifacts/ingest/assets") -> dict[str, Any]:
    source_path = Path(reconciled_path) if reconciled_path is not None else (out_dir / "reconciled.json")
    rec = read_json(source_path)
    pages = []
    for p in rec["pages"]:
        objs = []
        for order, obj in enumerate(p.get("objects", []), 1):
            bbox = obj.get("bbox")
            record: dict[str, Any] = {
                "id": str(obj.get("id") or f"p{p['page']}_obj_{order}"),
                "page": p["page"],
                "reading_order": order,
                "kind": str(obj.get("kind") or "paragraph"),
                "text": str(obj.get("text") or ""),
                "bbox": [float(v) for v in bbox] if isinstance(bbox, list) and len(bbox) == 4 else [36.0, 36.0, 550.0, 750.0],
                "section": str(obj.get("section") or ""),
            }
            if isinstance(obj.get("labels"), list):
                record["labels"] = obj["labels"]
            if isinstance(obj.get("asset_path"), str) and obj["asset_path"]:
                record["asset_path"] = obj["asset_path"]
            if obj.get("furniture"):
                record["furniture"] = True
            for key in ("font_names", "font_sizes", "primary_font_size", "primary_font_name", "labels"):
                if key in obj:
                    record[key] = obj[key]
            for key in ("decision_id", "source_native_ids", "source_vision_ids"):
                if key in obj:
                    record[key] = obj[key]
            copy_object_metadata(obj, record)
            objs.append(record)
        page_assets = []
        for asset in p.get("assets", []):
            if not isinstance(asset, dict):
                continue
            asset_record = dict(asset)
            source_file = asset_record.get("source_file")
            if isinstance(source_file, str) and source_file:
                asset_record["asset_path"] = f"{asset_path_prefix.rstrip('/')}/{source_file}"
            page_assets.append(asset_record)
        pages.append({
            "page": p["page"],
            "width": p["width"],
            "height": p["height"],
            "objects": objs,
            "decisions": p.get("decisions", []),
            "assets": page_assets,
        })
    out_path = out_dir / "document_model.json"
    model = {
        "schema_version": 1,
        "phase": "ingest",
        "source_sha256": rec["source_sha256"],
        "page_count": len(pages),
        "pages": pages,
    }
    write_json(out_path, model)
    roundtrip_ok = read_json(out_path) == model
    return {"path": out_path, "model": model, "reconciled": rec, "roundtrip_ok": roundtrip_ok, "project": project}
