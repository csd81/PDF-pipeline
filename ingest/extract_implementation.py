from __future__ import annotations
from pathlib import Path
from typing import Any
from . import extract_ingest as ingest, extract_native as native


def extract_document(project: Path, out_dir: Path, source_pdf: Path, config: dict[str, Any]) -> dict[str, Any]:
    ingest_res = ingest.ingest_pdf(project, out_dir, source_pdf, config)
    if not ingest_res.get("passed"):
        return {
            "passed": False, "error": ingest_res.get("error", "ingest_failed"),
            "ingest": ingest_res, "extract": {},
        }
    extract_res = native.extract_native(project, out_dir, config, p1_dir=out_dir)
    if not extract_res.get("passed"):
        return {
            "passed": False, "error": extract_res.get("error", "extract_failed"),
            "ingest": ingest_res, "extract": extract_res,
        }
    return {
        "passed": True,
        "ingest": ingest_res,
        "extract": extract_res,
        "archived": ingest_res["archived"],
        "inventory_path": ingest_res["inventory_path"],
        "inventory": ingest_res["inventory"],
        "path": extract_res["path"],
        "doc": extract_res["doc"],
        "out_dir": out_dir,
        "asset_paths": extract_res.get("asset_paths", []),
    }


extract_native = native.extract_native
