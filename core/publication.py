"""Atomic publication, summaries and deliverable validation (formerly p14)."""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from core.artifact_contract import required_phase_outputs, validate_artifact_manifest
from core.gates import GateManifest
from core.io_utils import (
    read_json,
    sha256_file,
    write_bytes_atomic,
    write_json,
    write_text_atomic,
)
from core.phase_contract import CONTRACT_PHASES
from core.phase_helpers import committed_artifact_path
from core.review_tsv import REVIEW_TSV_COLUMNS
from core.tex_utils import UNSAFE_TEX_RE
from core.text_utils import (
    FORBIDDEN_MARKDOWN_MARKERS,
    HEADING_RE,
    TOC_LINK_RE,
    slugify,
)
from core.usage_tracker import aggregate_api_usage


def _phase_timings(project: Path, run_id: str | None) -> dict[str, float]:
    log_path = project / "project" / "logs" / "run.jsonl"
    timings: dict[str, float] = {}
    if not log_path.is_file():
        return timings
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") != "phase_end":
            continue
        if run_id and event.get("run_id") != run_id:
            continue
        phase = event.get("phase")
        if isinstance(phase, str):
            timings[phase] = round(float(event.get("duration_s") or 0.0), 4)
    return timings


def _render_summary_md(summary: dict[str, Any]) -> str:
    stats = summary.get("stats", {})
    lines = [
        "# Pipeline Summary", "", f"- Status: {summary.get('status')}",
        f"- Run ID: {summary.get('run_id', '')}", f"- PDF status: {summary.get('pdf_status')}",
        f"- Languages: {summary.get('source_language')} -> {summary.get('target_language')}",
        f"- Pages: {stats.get('page_count', 0)}", f"- Objects: {stats.get('object_count', 0)}",
        f"- Segments: {stats.get('segment_count', 0)}", "", "## Gates", "",
        f"- All upstream gates verified: {summary.get('gates', {}).get('verified')}",
    ]
    failed = summary.get("gates", {}).get("failed", [])
    if failed:
        lines.append(f"- Failed gates: {', '.join(failed)}")
    lines.extend(["", "## Phase Timings", ""])
    timings = summary.get("phase_timings", {})
    lines.extend([f"- {phase}: {seconds}s" for phase, seconds in timings.items()] or ["- (no timing records)"])
    api_usage = summary.get("api_usage", {})
    lines.extend([
        "", "## API Usage", "", f"- Provider calls: {api_usage.get('provider_calls', 0)}",
        f"- Cache hits: {api_usage.get('cache_hits', 0)}",
        f"- Total tokens: {api_usage.get('total_tokens', 0)}",
        f"- Total cost (USD): ${api_usage.get('total_cost_usd', 0.0):.6f}",
        "", "## Deliverables", "",
    ])
    for name, entry in summary.get("deliverables", {}).items():
        lines.append(f"- `{name}` — sha256 `{entry.get('sha256')}` ({entry.get('size', 0)} bytes) — `{entry.get('path')}`")
    lines.extend(["", "## Discrepancies", ""])
    discrepancies = summary.get("discrepancies", [])
    if not discrepancies:
        lines.append("- None")
    else:
        for item in discrepancies:
            lines.append(f"- Page {item.get('page')}: {item.get('code')} ({item.get('resolution')})")
    lines.append("")
    return "\n".join(lines)


def collect_gate_status(project: Path, gate_path: Path) -> tuple[dict[str, Any], bool, list[dict[str, Any]]]:
    gates = GateManifest.load(gate_path)
    failed = gates.failed_phases(CONTRACT_PHASES)
    manifest_errors: list[dict[str, Any]] = []
    for phase_name in CONTRACT_PHASES:
        mpath = project / "project" / "artifacts" / phase_name / "manifest.json"
        checked = validate_artifact_manifest(
            mpath, root=project,
            required_outputs=required_phase_outputs(phase_name),
            require_passed=True,
        )
        if not checked.get("passed"):
            manifest_errors.append({"phase": phase_name, "errors": checked.get("errors", [])})
    ok = not failed and not manifest_errors
    return {"verified": ok, "failed": failed, "manifest_errors": manifest_errors}, ok, manifest_errors


def _check_deliverable(name: str, path: Path) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not (path.stat().st_mode & 0o222):
        issues.append({"code": "deliverable_not_editable", "name": name})
    data = path.read_bytes()
    if name.endswith(".md"):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return issues + [{"code": "invalid_utf8", "name": name}]
        if not text.strip():
            issues.append({"code": "empty_deliverable", "name": name})
        for pattern in FORBIDDEN_MARKDOWN_MARKERS:
            if pattern.search(text):
                issues.append({"code": "internal_marker_in_deliverable", "name": name})
        anchors: set[str] = set()
        used_slugs: dict[str, int] = {}
        for line in text.splitlines():
            match = HEADING_RE.match(line)
            if match:
                anchors.add(slugify(match.group(2), used_slugs))
        for target in TOC_LINK_RE.findall(text):
            if target not in anchors:
                issues.append({"code": "broken_toc_anchor", "name": name, "anchor": target})
    elif name.endswith(".tex"):
        text = data.decode("utf-8", "replace")
        if "\\begin{document}" not in text or "\\end{document}" not in text:
            issues.append({"code": "invalid_tex_structure", "name": name})
        if UNSAFE_TEX_RE.search(text):
            issues.append({"code": "unsafe_tex_command", "name": name})
    elif name.endswith(".tsv"):
        try:
            rows = list(csv.reader(io.StringIO(data.decode("utf-8")), delimiter="\t"))
        except UnicodeDecodeError:
            return issues + [{"code": "invalid_utf8", "name": name}]
        if not rows or tuple(rows[0]) != REVIEW_TSV_COLUMNS:
            issues.append({"code": "invalid_tsv_header", "name": name})
        elif any(len(row) != len(REVIEW_TSV_COLUMNS) for row in rows[1:]):
            issues.append({"code": "invalid_tsv_row_width", "name": name})
    elif name.endswith(".pdf"):
        if not data.startswith(b"%PDF"):
            issues.append({"code": "invalid_pdf_header", "name": name})
        if b"%%EOF" not in data[-4096:]:
            issues.append({"code": "pdf_missing_eof", "name": name})
        if b"/Encrypt" in data:
            issues.append({"code": "pdf_encrypted_or_protected", "name": name})
    elif name.endswith(".docx"):
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                if "word/document.xml" not in zf.namelist():
                    issues.append({"code": "invalid_docx_structure", "name": name})
        except zipfile.BadZipFile:
            issues.append({"code": "invalid_docx_zip", "name": name})
    return issues


def _validate_summary(summary: dict[str, Any], results_dir: Path, summary_md: Path, tex_generated: bool) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    gates = summary.get("gates", {})
    if not gates.get("verified"):
        issues.append({"code": "upstream_gates_not_verified", "failed": gates.get("failed", []),
                       "manifest_errors": gates.get("manifest_errors", [])})
    if summary.get("status") != "complete":
        issues.append({"code": "summary_status_not_complete", "status": summary.get("status")})
    for key in ("pdf_status", "stats", "phase_timings", "deliverables", "discrepancies", "release", "api_usage"):
        if key not in summary:
            issues.append({"code": "summary_missing_field", "field": key})
    deliverables = summary.get("deliverables", {})
    for name, entry in deliverables.items():
        path = results_dir / name
        if not path.is_file():
            issues.append({"code": "missing_deliverable", "name": name})
            continue
        if sha256_file(path) != entry.get("sha256"):
            issues.append({"code": "deliverable_hash_mismatch", "name": name})
        issues.extend(_check_deliverable(name, path))
    if not summary_md.is_file() or not summary_md.read_text(encoding="utf-8").strip():
        issues.append({"code": "missing_summary_md"})
    if summary.get("pdf_status") == "published" and "target.pdf" not in deliverables:
        issues.append({"code": "published_pdf_missing_from_deliverables"})
    if summary.get("pdf_status") != "published" and "target.pdf" in deliverables:
        issues.append({"code": "unpublished_pdf_in_deliverables"})
    required = ["source.md", "target.md", "target.docx", "final_approved.tsv"]
    if tex_generated:
        required.append("target.tex")
    for name in required:
        if name not in deliverables:
            issues.append({"code": "required_deliverable_missing", "name": name})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def _summary_qa(summary: dict[str, Any], summary_md: Path) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    try:
        md = summary_md.read_text(encoding="utf-8")
    except OSError:
        return {"status": "failed", "passed": False, "issues": [{"code": "summary_md_unreadable"}]}
    if f"PDF status: {summary.get('pdf_status')}" not in md:
        issues.append({"code": "summary_md_pdf_status_missing"})
    for heading in ("## Gates", "## Phase Timings", "## API Usage", "## Deliverables", "## Discrepancies"):
        if heading not in md:
            issues.append({"code": "summary_md_section_missing", "section": heading})
    for name, entry in summary.get("deliverables", {}).items():
        if name not in md or str(entry.get("sha256")) not in md:
            issues.append({"code": "summary_md_deliverable_missing", "name": name})
    if len(summary.get("deliverables", {})) < 3:
        issues.append({"code": "too_few_deliverables", "count": len(summary.get("deliverables", {}))})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def discard_publication_staging(project: Path | str) -> None:
    """Remove abandoned publication staging/backup directories for a project."""
    root = Path(project)
    for pattern in (".results.staging-*", ".results.backup-*"):
        for candidate in root.glob(pattern):
            if candidate.is_dir():
                shutil.rmtree(candidate, ignore_errors=True)


def publish_project(project: Path, config: dict[str, Any], run_id: str | None = None) -> dict[str, Any]:
    gate_path = Path(config.get("gate_path") or (project / "project" / "logs" / "gate_manifest.json"))
    s2_dir = committed_artifact_path(project, "translate")
    s3_dir = committed_artifact_path(project, "export")
    gates_info, gates_ok, _ = collect_gate_status(project, gate_path)
    p9_dir = s3_dir
    target_doc = read_json(s3_dir / "target_document.json")
    proof_file = s2_dir / "proofread_final.json"
    if not proof_file.is_file():
        proof_file = s2_dir / "translation.json"
    proof = read_json(proof_file)
    final_tsv_dir = s2_dir
    deliverables_src: dict[str, Path] = {
        "source.md": p9_dir / "source.md",
        "target.md": p9_dir / "target.md",
        "target.docx": p9_dir / "target.docx",
        "final_approved.tsv": final_tsv_dir / "final_approved.tsv",
    }
    images_dir = p9_dir / "images"
    if images_dir.is_dir():
        for image in sorted(images_dir.iterdir()):
            if image.is_file():
                deliverables_src[f"images/{image.name}"] = image
    if (p9_dir / "target.tex").is_file():
        deliverables_src["target.tex"] = p9_dir / "target.tex"
    if target_doc.get("pdf_status") == "published" and (p9_dir / "target.pdf").is_file():
        deliverables_src["target.pdf"] = p9_dir / "target.pdf"
    staged_dir = project / f".results.staging-{uuid.uuid4().hex[:8]}"
    staged_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _publish_project_staged(
            project, config, run_id, gate_path, gates_info, gates_ok,
            p9_dir, target_doc, proof, deliverables_src, staged_dir,
        )
    except BaseException:
        shutil.rmtree(staged_dir, ignore_errors=True)
        raise


def _publish_project_staged(
    project: Path, config: dict[str, Any], run_id: str | None, gate_path: Path,
    gates_info: dict[str, Any], gates_ok: bool, p9_dir: Path, target_doc: dict[str, Any],
    proof: dict[str, Any], deliverables_src: dict[str, Path], staged_dir: Path,
) -> dict[str, Any]:
    published: dict[str, dict[str, Any]] = {}
    for name, src in deliverables_src.items():
        if not src.is_file():
            continue
        dest = staged_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(dest, src.read_bytes())
        published[name] = {"path": f"results/{name}", "sha256": sha256_file(dest), "size": dest.stat().st_size}
    discrepancies: list[dict[str, Any]] = []
    reconciled_path = committed_artifact_path(project, "ingest", "reconciled.json")
    if reconciled_path.is_file():
        reconciled = read_json(reconciled_path)
        discrepancies.extend(reconciled.get("discrepancies", []))
        discrepancies.extend({"page": r.get("page"), "code": r.get("code"), "resolution": "unresolved"}
                             for r in reconciled.get("unresolved", []))
    pages = target_doc.get("pages", [])
    summary = {
        "schema_version": 1,
        "status": "complete" if gates_ok else "incomplete",
        "run_id": str(run_id or config.get("run_id") or ""),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_language": proof.get("source_language") or config.get("source_language") or "en",
        "target_language": proof.get("target_language") or config.get("target_language") or "hu",
        "pdf_status": target_doc.get("pdf_status", "not_requested"),
        "stats": {"page_count": len(pages),
                  "object_count": sum(len(p.get("objects", [])) for p in pages),
                  "segment_count": len(proof.get("segments", []))},
        "phase_timings": _phase_timings(project, None),
        "api_usage": aggregate_api_usage(project),
        "gates": gates_info,
        "discrepancies": discrepancies,
        "release": {"schema_version": 1, "pdf_status": target_doc.get("pdf_status", "not_requested"),
                    "deliverables": sorted(published.keys()), "editable": True},
        "deliverables": published,
    }
    summary_json = staged_dir / "summary.json"
    summary_md = staged_dir / "summary.md"
    write_json(summary_json, summary)
    write_text_atomic(summary_md, _render_summary_md(summary))
    v = _validate_summary(summary, staged_dir, summary_md, "target.tex" in deliverables_src)
    q = _summary_qa(summary, summary_md)
    if not (v.get("passed") and q.get("passed")):
        shutil.rmtree(staged_dir, ignore_errors=True)
        return {"passed": False, "validator": v, "qa": q, "issues": v.get("issues", []) + q.get("issues", [])}
    dest_dir = project / "results"
    backup = publish_release(project, staged_dir)
    try:
        discard_release_backup(backup)
    except BaseException:
        rollback_release(project, backup)
        raise
    return {
        "passed": True, "summary": summary, "results_dir": dest_dir,
        "validator": v, "qa": q,
        "deliverables": {name: dest_dir / name for name in published},
        "summary_json": dest_dir / "summary.json", "summary_md": dest_dir / "summary.md",
    }


def publish_release(project: Path, staged_results_dir: Path) -> Path | None:
    """Swap a validated staged results directory into results as one release."""
    dest_dir = Path(project) / "results"
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if dest_dir.exists():
        backup = dest_dir.with_name(f".results.backup-{uuid.uuid4().hex[:8]}")
        os.rename(dest_dir, backup)
    try:
        os.rename(staged_results_dir, dest_dir)
    except BaseException:
        if backup is not None and backup.exists() and not dest_dir.exists():
            os.rename(backup, dest_dir)
        raise
    return backup


def rollback_release(project: Path, backup: Path | None) -> None:
    dest_dir = Path(project) / "results"
    if dest_dir.exists():
        shutil.rmtree(dest_dir, ignore_errors=True)
    if backup is not None and backup.exists():
        os.rename(backup, dest_dir)


def discard_release_backup(backup: Path | None) -> None:
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
