"""Background ingest & drafting job runner for drag-and-drop uploads in ui."""
from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from core.multiformat_ingest import SUPPORTED_EXTENSIONS
from pipeline.orchestrator import PhaseOrchestrator
from pipeline.phase_helpers import collect_issue_codes
from pipeline.review_tsv import review_tsv_path
from pipeline.workspaces import (
    add_workspace_files,
    create_upload_workspace_many,
    resolve_workspaces_dir,
)
from core.redaction import collect_secret_values, redact_text


def _orchestration_failure_detail(result: Any) -> str:
    failed_phase = getattr(result, "failed_phase", None)
    record = next(
        (r for r in (getattr(result, "records", None) or []) if getattr(r, "phase", None) == failed_phase),
        None,
    )
    codes = collect_issue_codes({"issues": getattr(record, "issues", None)} if record is not None else None, include_messages=True)
    phase_result = next(
        (r for r in (getattr(result, "results", None) or []) if getattr(r, "phase", None) == failed_phase),
        None,
    )
    if phase_result is not None:
        detail = getattr(phase_result, "detail", None)
        if isinstance(detail, Mapping) and detail.get("error"):
            err = str(detail["error"]).strip()
            if err and err not in codes:
                codes.append(err)
    return ", ".join(codes)


def _validate_upload_file(filename: str, content: bytes) -> tuple[str, str]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type {ext!r}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if not content:
        raise ValueError("Uploaded file is empty.")
    return Path(filename).name, ext


class UploadJobRunner:
    """Runs uploaded .md/.docx/.txt/.pdf files through ingest -> draft -> QA in a background thread."""

    def __init__(
        self,
        workspaces_dir: Path | str,
        *,
        base_config: Mapping[str, Any] | None = None,
        on_ready: Callable[[Path, Path | None], None] | None = None,
    ) -> None:
        self.workspaces_dir = resolve_workspaces_dir(workspaces_dir)
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)
        self._base_config = dict(base_config or {})
        self._on_ready = on_ready
        self._secret_values = collect_secret_values(self._base_config)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            snapshot = dict(job)
            snapshot["logs"] = list(job.get("logs") or [])
            return snapshot

    def _append_log(
        self,
        job_id: str,
        message: str,
        *,
        stage: str | None = None,
        **fields: Any,
    ) -> None:
        safe = redact_text(str(message), self._secret_values)
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            logs = list(record.get("logs") or [])
            logs.append(f"[{stamp}] {safe}")
            if len(logs) > 300:
                logs = logs[-300:]
            record["logs"] = logs
            record["detail"] = safe
            if stage is not None:
                record["stage"] = stage
            record.update(fields)

    def _progress(self, job_id: str, message: str) -> None:
        self._append_log(job_id, message, stage=str(message))

    def _start_job(
        self,
        job_id: str,
        workspace: Path,
        source_paths: Sequence[Path],
        *,
        new_files: Sequence[tuple[str, bytes]],
        preserve_review: bool,
    ) -> dict[str, Any]:
        filenames = [name for name, _content in new_files]
        exts = [Path(name).suffix.lower() for name in filenames]
        total_bytes = sum(len(content) for _name, content in new_files)
        created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if len(filenames) == 1:
            queued_log = (
                f"[{time.strftime('%H:%M:%S')}] Upload queued: {filenames[0]} "
                f"({total_bytes / 1024.0:.1f} KB)"
            )
            display_name = filenames[0]
            fmt = exts[0].lstrip(".")
        else:
            queued_log = (
                f"[{time.strftime('%H:%M:%S')}] Upload queued: {len(filenames)} files "
                f"({total_bytes / 1024.0:.1f} KB): {', '.join(filenames)}"
            )
            display_name = f"{len(filenames)} files: {', '.join(filenames)}"
            fmt = "multi"
        record: dict[str, Any] = {
            "job_id": job_id,
            "filename": display_name,
            "format": fmt,
            "status": "queued",
            "stage": "Queued",
            "detail": "Upload queued",
            "logs": [queued_log],
            "workspace": str(workspace),
            "tsv_path": "",
            "error": "",
            "mode": "add" if preserve_review else "new",
            "source_count": len(source_paths),
            "created_at": created_at,
            "started_at": "",
            "finished_at": "",
        }
        with self._lock:
            self._jobs[job_id] = record
        threading.Thread(
            target=self._run_job,
            args=(job_id, workspace, list(source_paths), preserve_review),
            daemon=True,
        ).start()
        return dict(record)

    def submit_uploads(self, files: Sequence[tuple[str, bytes]]) -> dict[str, Any]:
        if not files:
            raise ValueError("No files supplied.")
        validated = []
        for filename, content in files:
            name, ext = _validate_upload_file(filename, content)
            validated.append((name, ext, content))
        pairs = [(name, content) for name, _ext, content in validated]
        workspace, saved_paths, job_id = create_upload_workspace_many(
            self.workspaces_dir, pairs,
        )
        return self._start_job(
            job_id, workspace, saved_paths,
            new_files=[(name, content) for name, _ext, content in validated],
            preserve_review=False,
        )

    def submit_upload(self, filename: str, content: bytes) -> dict[str, Any]:
        return self.submit_uploads([(filename, content)])

    def submit_add_files(
        self, workspace: Path | str, files: Sequence[tuple[str, bytes]],
    ) -> dict[str, Any]:
        if not files:
            raise ValueError("No files supplied.")
        validated = []
        for filename, content in files:
            name, ext = _validate_upload_file(filename, content)
            validated.append((name, ext, content))
        root = Path(workspace).expanduser().resolve()
        pairs = [(name, content) for name, _ext, content in validated]
        all_sources = add_workspace_files(root, pairs)
        job_id = uuid.uuid4().hex[:10]
        return self._start_job(
            job_id, root, all_sources,
            new_files=[(name, content) for name, _ext, content in validated],
            preserve_review=True,
        )

    def _run_job(
        self, job_id: str, workspace: Path, source_paths: list[Path], preserve_review: bool,
    ) -> None:
        if not source_paths:
            self._append_log(
                job_id, "Upload failed: no source files", stage="Failed",
                status="failed", error="no_source_files",
                finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            return
        first = source_paths[0]
        exts = [path.suffix.lower() for path in source_paths]
        strict_default = any(ext in {".pdf", ".tex"} for ext in exts)
        strict_override = self._base_config.get("strict_source_lock")
        cfg = {
            "pdf_mode": "not_requested",
            **self._base_config,
            "run_id": f"upload-{job_id}",
            "source_document": str(first),
            "source_pdf": str(first),
            "source_format": exts[0].lstrip("."),
            "strict_source_lock": strict_default if strict_override is None else bool(strict_override),
        }
        if len(source_paths) > 1:
            cfg["source_documents"] = [str(path) for path in source_paths]
        if not cfg.get("translator") and not cfg.get("llm_model"):
            cfg["mock_mode"] = True

        human_tsv = review_tsv_path(workspace)
        clean_tsv = workspace / "project" / "artifacts" / "translate" / "review.tsv"
        if preserve_review:
            if human_tsv.is_file() and not cfg.get("review_tsv_path"):
                cfg["review_tsv_path"] = str(human_tsv)
        else:
            for stale in (human_tsv, clean_tsv):
                try:
                    stale.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    pass

        started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if cfg.get("mock_mode"):
            provider_label = "mock mode (offline)"
        else:
            provider_label = str(cfg.get("llm_model") or "unknown-model")
            provider = str(cfg.get("llm_provider") or "").strip()
            tier = str(cfg.get("llm_service_tier") or "").strip()
            if provider:
                provider_label += f" via {provider}"
            if tier:
                provider_label += f" [{tier}]"
        strict_label = "strict PDF source lock ON" if cfg.get("strict_source_lock") else "strict source lock OFF"
        size_kb = sum(path.stat().st_size for path in source_paths if path.is_file()) / 1024.0
        if len(source_paths) == 1:
            saved_message = f"Saved {first.name} ({size_kb:.1f} KB) into {workspace.name}"
            stage_label = f"Starting ingest → translate ({exts[0].lstrip('.').upper()})"
        else:
            names = ", ".join(path.name for path in source_paths)
            saved_message = (
                f"Saved {len(source_paths)} files ({size_kb:.1f} KB) into {workspace.name}: {names}"
            )
            stage_label = f"Starting ingest → translate ({len(source_paths)} files)"
        self._append_log(
            job_id,
            f"{saved_message}; model={provider_label}; {strict_label}",
            stage=stage_label,
            status="ingesting",
            started_at=started_at,
        )
        try:
            orch_res = PhaseOrchestrator(
                workspace,
                required_phases=("ingest", "translate"),
                config=cfg,
                resume=True,
                progress_callback=lambda message: self._progress(job_id, message),
            ).run()
            if not orch_res.passed and not human_tsv.is_file():
                detail = _orchestration_failure_detail(orch_res) or orch_res.status or "pipeline_failed"
                failed_phase = orch_res.failed_phase or "pipeline"
                self._append_log(
                    job_id,
                    f"Failed at {failed_phase}: {detail}",
                    stage=f"Failed at {failed_phase}",
                    status="failed",
                    error=detail,
                    finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )
                return

            chosen_tsv: Path | None = None
            if human_tsv.is_file():
                chosen_tsv = human_tsv
            elif clean_tsv.is_file():
                chosen_tsv = clean_tsv

            if chosen_tsv is None:
                error = "No review TSV was produced. Check provider/API configuration."
                self._append_log(
                    job_id,
                    f"Drafting failed: {error}",
                    stage="Drafting failed",
                    status="failed",
                    error=error,
                    finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )
                return

            if callable(self._on_ready):
                self._on_ready(workspace, chosen_tsv)

            self._append_log(
                job_id,
                f"Ready for review: {chosen_tsv}",
                stage="Ready for review",
                status="ready_for_review",
                tsv_path=str(chosen_tsv),
                finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            self._append_log(
                job_id,
                f"Upload failed: {error}",
                stage="Failed",
                status="failed",
                error=error,
                finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )


__all__ = ["UploadJobRunner"]
