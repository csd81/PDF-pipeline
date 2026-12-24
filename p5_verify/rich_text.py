from __future__ import annotations
from pathlib import Path
from typing import Any
from p0_core.io_utils import read_json, write_json
from p0_core.pre_translation import extract_protected_tokens
from p0_core.schema import copy_object_metadata


def export_rich_text(project: Path, out_dir: Path, config: dict[str, Any],
                     verify_dir: Path | None = None) -> dict[str, Any]:
    base_dir = Path(verify_dir) if verify_dir is not None else Path(out_dir)
    lock = read_json(base_dir / "source_lock.json")
    model = read_json(base_dir / "locked" / "document_model.json")
    segments = []
    for p in model["pages"]:
        for o in p["objects"]:
            seg = {
                "segment_id": o["id"],
                "page": p["page"],
                "kind": o["kind"],
                "section": str(o.get("section") or ""),
                "source_text": o["text"],
                "protected_tokens": extract_protected_tokens(o["text"]),
                **({"furniture": True} if o.get("furniture") else {}),
            }
            copy_object_metadata(o, seg)
            segments.append(seg)
    out_path = out_dir / "rich_text.json"
    doc = {"schema_version": 1, "lock_id": lock["lock_id"], "page_count": model.get("page_count", 0), "segments": segments}
    write_json(out_path, doc)
    return {"path": out_path, "doc": doc, "model": model, "lock": lock}
