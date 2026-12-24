"""Background ingest & drafting job runner for drag-and-drop uploads in review_ui."""
from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from p0_core.io_utils import write_bytes_atomic
from p0_core.multiformat_ingest import (
    DIGITAL_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    seed_digital_document_artifacts,
)
from p0_core.orchestrator import PhaseOrchestrator
from p0_core.phase_contract import CONTRACT_PHASES, PhaseRequest
from p0_core.text_utils import safe_filename_stem
from p6_translate.phase import phase as p6_translate_phase


def _issue_codes(issues: Any) -> list[str]:
    codes: list[str] = []
    if not isinstance(issues, (list, tuple)):
        return codes
    for issue in issues:
        if not isinstance(issue, Mapping):
            continue
        code = str(issue.get("code") or issue.get("message") or "").strip()
        if code and code not in codes:
            codes.append(code)
    return codes


def _phase_failure_detail(result: Any) -> str:
    gate = getattr(result, "gate", None)
    gate_dict = gate.to_dict() if hasattr(gate, "to_dict") else (gate if isinstance(gate, Mapping) else {})
    codes = _issue_codes((gate_dict.get("validator") or {}).get("issues"))
    codes.extend(c for c in _issue_codes((gate_dict.get("qa") or {}).get("issues")) if c not in codes)
    detail = getattr(result, "detail", None)
    if isinstance(detail, Mapping) and detail.get("error"):
        err = str(detail["error"]).strip()
        if err and err not in codes:
            codes.append(err)
    return ", ".join(codes)


def _orchestration_failure_detail(result: Any) -> str:
    failed_phase = getattr(result, "failed_phase", None)
    record = next(
        (r for r in (getattr(result, "records", None) or []) if getattr(r, "phase", None) == failed_phase),
        None,
    )
    codes = _issue_codes(getattr(record, "issues", None) if record is not None else None)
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


class UploadJobRunner:
    """Runs uploaded .md/.docx/.txt/.pdf files through ingest -> draft -> QA in a background thread."""

    def __init__(
        self,
        workspaces_dir: Path | str,
        *,
        base_config: Mapping[str, Any] | None = None,
        on_ready: Callable[[Path, Path | None], None] | None = None,
    ) -> None:
        self.workspaces_dir = Path(workspaces_dir).resolve()
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)
        self._base_config = dict(base_config or {})
        self._on_ready = on_ready
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def submit_upload(self, filename: str, content: bytes) -> dict[str, Any]:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type {ext!r}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        if not content:
            raise ValueError("Uploaded file is empty.")

        job_id = uuid.uuid4().hex[:10]
        stem = safe_filename_stem(Path(filename).stem, fallback="document")
        workspace = self.workspaces_dir / f"{stem}_{job_id}"
        uploads_dir = workspace / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        saved_path = uploads_dir / f"{stem}{ext}"
        write_bytes_atomic(saved_path, content)

        record: dict[str, Any] = {
            "job_id": job_id,
            "filename": Path(filename).name,
            "format": ext.lstrip("."),
            "status": "queued",
            "stage": "Queued",
            "workspace": str(workspace),
            "tsv_path": "",
            "error": "",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with self._lock:
            self._jobs[job_id] = record

        thread = threading.Thread(
            target=self._run_job,
            args=(job_id, workspace, saved_path, ext),
            daemon=True,
        )
        thread.start()
        return dict(record)

    def _run_job(self, job_id: str, workspace: Path, source_path: Path, ext: str) -> None:
        cfg = {
            **self._base_config,
            "run_id": f"upload-{job_id}",
            "source_pdf": str(source_path),
            "pdf_mode": "not_requested",
        }
        if not cfg.get("translator") and not cfg.get("llm_model"):
            cfg["mock_mode"] = True

        human_tsv = workspace / "project" / "review" / "p6_translate_human_review.tsv"
        clean_tsv = workspace / "project" / "artifacts" / "p6_translate" / "review.tsv"
        # Upload workspaces are unique, but remove any stale review outputs so a
        # failed rerun cannot accidentally present an old TSV as a fresh draft.
        for stale in (human_tsv, clean_tsv):
            try:
                stale.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass

        try:
            if ext in DIGITAL_EXTENSIONS:
                self._update(job_id, status="ingesting", stage=f"Parsing {ext.lstrip('.').upper()}...")
                seeded = seed_digital_document_artifacts(workspace, source_path, config=cfg)
                if not seeded.get("passed"):
                    self._update(job_id, status="failed", stage="Ingest failed", error="digital_ingest_failed")
                    return
                self._update(job_id, status="translating", stage="Drafting translation & running QA...")
                p6_res = p6_translate_phase.run(
                    PhaseRequest(phase="p6_translate", project=workspace, config=cfg)
                )
                if not p6_res.passed and not human_tsv.is_file():
                    detail = _phase_failure_detail(p6_res) or "p6_translate_failed"
                    self._update(
                        job_id,
                        status="failed",
                        stage="Translation failed",
                        error=detail,
                    )
                    return
            else:
                self._update(job_id, status="ingesting", stage="Extracting PDF & building draft...")
                orch_res = PhaseOrchestrator(
                    workspace,
                    required_phases=CONTRACT_PHASES[:6],
                    config=cfg,
                    resume=True,
                ).run()
                if not orch_res.passed and not human_tsv.is_file():
                    detail = _orchestration_failure_detail(orch_res) or orch_res.status or "pipeline_failed"
                    self._update(
                        job_id,
                        status="failed",
                        stage=f"Failed at {orch_res.failed_phase or 'pipeline'}",
                        error=detail,
                    )
                    return

            chosen_tsv: Path | None = None
            if human_tsv.is_file():
                chosen_tsv = human_tsv
            elif clean_tsv.is_file():
                chosen_tsv = clean_tsv

            if chosen_tsv is None:
                self._update(
                    job_id,
                    status="failed",
                    stage="Drafting failed",
                    error="No review TSV was produced. Check provider/API configuration.",
                )
                return

            if callable(self._on_ready):
                self._on_ready(workspace, chosen_tsv)

            self._update(
                job_id,
                status="ready_for_review",
                stage="Ready for review",
                tsv_path=str(chosen_tsv),
            )
        except Exception as exc:  # noqa: BLE001
            self._update(
                job_id,
                status="failed",
                stage="Failed",
                error=f"{type(exc).__name__}: {exc}",
            )


__all__ = ["UploadJobRunner"]
