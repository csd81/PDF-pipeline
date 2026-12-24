"""Human override loading shared by translation, image and proofreading phases.

Approved overrides come from ``decisions.json`` and optionally a reviewed review
TSV whose ``proposed_target_text`` column is non-empty. Deterministic precedence:
a non-empty reviewed-TSV ``proposed_target_text`` overrides a same-ID entry in
``decisions.json``.
"""
from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from p0_core.io_utils import read_json


def decisions_file(project: Path | str, config: Mapping[str, Any]) -> Path:
    raw = config.get("decisions_path")
    if not raw:
        return Path(project) / "decisions.json"
    path = Path(str(raw))
    return path if path.is_absolute() else Path(project) / path


def review_tsv_file(project: Path | str, config: Mapping[str, Any]) -> Path | None:
    raw = config.get("review_tsv_path")
    if not raw:
        return None
    path = Path(str(raw))
    return path if path.is_absolute() else Path(project) / path


def load_decisions(project: Path | str, config: Mapping[str, Any]) -> dict[str, str]:
    decisions: dict[str, str] = {}
    path = decisions_file(project, config)
    if path.is_file():
        data = read_json(path)
        if isinstance(data, dict):
            decisions = {str(k): str(v) for k, v in data.items()}
    tsv_path = review_tsv_file(project, config)
    if tsv_path is not None and tsv_path.is_file():
        with tsv_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                proposed = str(row.get("proposed_target_text") or "").strip()
                if not proposed:
                    continue
                ids = [part.strip() for part in str(row.get("source_object_ids") or "").split(",") if part.strip()]
                if not ids and row.get("alignment_id"):
                    ids = [str(row["alignment_id"]).split(":")[0]]
                for sid in ids:
                    decisions[sid] = proposed
    return decisions


def optional_decision_inputs(project: Path | str, config: Mapping[str, Any]) -> dict[str, Path]:
    """Return optional human-override input paths for phase manifest tracking."""
    root = Path(project)
    inputs: dict[str, Path] = {"decisions": decisions_file(root, config)}
    tsv = review_tsv_file(root, config)
    if tsv is not None:
        inputs["reviewed_tsv"] = tsv
    return inputs


__all__ = ["decisions_file", "load_decisions", "optional_decision_inputs", "review_tsv_file"]
