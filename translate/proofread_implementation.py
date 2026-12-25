from __future__ import annotations
from pathlib import Path
from typing import Any
from core.config import RuntimeConfig
from pipeline.decisions import decisions_file, load_decisions
from core.io_utils import read_json, write_json
from pipeline.phase_helpers import committed_artifact_path
from core.protocols import ProofreadingProvider
from core.schema import flatten_table_rows, table_rows
from core.execution import invoke_tracked_callable, run_bounded


def proofread(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, translation_path: Path | None = None,
) -> dict[str, Any]:
    trans_file = (
        Path(translation_path)
        if translation_path is not None
        else committed_artifact_path(project, "translate", "translation.json")
    )
    trans = read_json(trans_file)
    decisions = load_decisions(project, config)
    proofreader: ProofreadingProvider | None = config.get("proofreader")
    rt = RuntimeConfig.from_mapping(config)
    source_lang = str(trans.get("source_language") or rt.source_language)
    target_lang = str(trans.get("target_language") or rt.target_language)
    mock_mode = bool(config.get("mock_mode"))
    provider_missing = False
    targets: list[str | None] = []
    pending: list[tuple[int, dict[str, Any]]] = []
    for index, seg in enumerate(trans["segments"]):
        sid = seg["segment_id"]
        if sid in decisions:
            targets.append(decisions[sid])
        elif seg.get("furniture"):
            targets.append(str(seg.get("target_text") or seg.get("source_text") or ""))
        elif seg.get("classification") == "protected":
            targets.append(str(seg.get("target_text") or seg.get("source_text") or ""))
        elif isinstance(seg.get("target_table"), dict):
            # Preserve structured cell translations; they were generated and
            # checked cell-by-cell in translate.
            targets.append(str(seg.get("target_text") or ""))
        elif seg.get("bitext_reused"):
            # Exact project bitext match: reuse approved/existing pair verbatim.
            targets.append(str(seg.get("target_text") or ""))
        elif not str(seg.get("source_text") or "").strip() and not str(seg.get("target_text") or "").strip():
            targets.append("")
        elif callable(proofreader):
            targets.append(None)
            pending.append((index, seg))
        elif mock_mode:
            targets.append(seg["target_text"])
        else:
            provider_missing = True
            targets.append("")
    if provider_missing:
        return {
            "passed": False,
            "error": "proofreader_missing",
            "doc": {
                "schema_version": 1, "lock_id": trans["lock_id"],
                "page_count": trans.get("page_count") or 1,
                "source_language": source_lang, "target_language": target_lang, "segments": [],
            },
            "trans": trans, "decisions": decisions,
            "decisions_path": decisions_file(project, config),
        }
    if pending:
        def _call(pair: tuple[int, dict[str, Any]]) -> str:
            return invoke_tracked_callable(
                proofreader, pair[1], project=project, phase="translate", config=config,
                default_provider="proofreader", default_model="proofreader",
            )
        results = run_bounded(_call, pending, config.get("provider_max_workers"))
        for (index, _seg), tgt in zip(pending, results):
            targets[index] = tgt
    segments: list[dict[str, Any]] = []
    for seg, tgt in zip(trans["segments"], targets):
        updated = {**seg, "target_text": str(tgt or "")}
        sid = str(seg.get("segment_id") or "")
        if sid in decisions and isinstance(updated.get("target_table"), dict):
            if flatten_table_rows(table_rows(updated, "target_table")).strip() != str(
                decisions[sid]
            ).strip():
                updated.pop("target_table", None)
        segments.append(updated)
    out_path = out_dir / "proofread_final.json"
    doc = {
        "schema_version": 1,
        "lock_id": trans["lock_id"],
        "page_count": trans.get("page_count") or len({s.get("page") for s in trans["segments"]}) or 1,
        "source_language": source_lang,
        "target_language": target_lang,
        "segments": segments,
    }
    write_json(out_path, doc)
    return {
        "passed": True,
        "doc": doc,
        "trans": trans,
        "decisions": decisions,
        "decisions_path": decisions_file(project, config),
        "out_path": out_path,
        "project": project,
    }


__all__ = ["proofread"]
