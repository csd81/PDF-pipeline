"""Human override loading shared by translation, image and proofreading phases.

Approved overrides come from ``decisions.json`` and optionally a reviewed review
TSV whose ``proposed_target_text`` column is non-empty. Deterministic precedence:
a complete reviewed-TSV proposal overrides a same-ID entry in ``decisions.json``.
For sentence-aligned rows sharing a source segment, every row must have a
proposal; the proposals are then joined in sentence order (partial segments are
ignored fail-closed).
"""
from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.io_utils import read_json
from pipeline.review_tsv import row_segment_ids, sentence_order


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
        by_seg: dict[str, list[dict[str, str]]] = {}
        with tsv_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                for sid in row_segment_ids(row):
                    by_seg.setdefault(sid, []).append(row)
        for sid, seg_rows in by_seg.items():
            ordered = sorted(seg_rows, key=sentence_order)
            if not ordered:
                continue
            has_proposal = any(
                str(r.get("proposed_target_text") or "").strip() for r in ordered
            )
            if not has_proposal:
                continue
            # A clean sibling sentence (qa_status passed or empty) may reuse its
            # existing target_text; any unresolved failing sibling requires a
            # proposal before the whole segment override is accepted.
            if any(
                not str(r.get("proposed_target_text") or "").strip()
                and str(r.get("qa_status") or "").strip().casefold() not in {"", "passed"}
                for r in ordered
            ):
                continue
            parts = [
                str(r.get("proposed_target_text") or "").strip()
                or str(r.get("target_text") or "").strip()
                for r in ordered
            ]
            if all(parts):
                decisions[sid] = " ".join(parts)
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
