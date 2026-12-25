"""Stage 1 phase: unified ingest, modeling, and strict PDF/TeX verification."""
from __future__ import annotations

from pathlib import Path

from pipeline.page_gate import PageReport, apply_page_gate
from pipeline.phase_contract import PhaseRequest, PhaseResult
from pipeline.phase_helpers import commit_phase_result, gate_path_for, staging_phase_dir

from . import contracts, implementation, validator


def _resolve_source_paths(request: PhaseRequest, cfg: dict) -> list[Path]:
    raw = cfg.get("source_documents")
    paths: list[Path] = []
    if isinstance(raw, (list, tuple)) and raw:
        for item in raw:
            candidate = Path(str(item))
            if not candidate.is_absolute():
                candidate = Path(request.project) / candidate
            paths.append(candidate.resolve())
    else:
        src = (
            request.input_path("source_document")
            or request.input_path("source_pdf")
            or request.input_path("source")
        )
        if src is not None:
            paths.append(Path(src))
    return paths


class IngestPhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        source_paths = _resolve_source_paths(request, cfg)
        if not source_paths or any(not path.is_file() for path in source_paths):
            v = {"status": "failed", "passed": False, "issues": [{"code": "missing_source_document"}]}
            q = {"status": "not_evaluated", "passed": False}
            return commit_phase_result(
                phase=self.phase, project=request.project, gate_path=gp,
                validator_report=v, qa_report=q, inputs={}, outputs={}, config=cfg,
            )

        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        progress = request.progress
        ingest_progress = (
            (lambda message: progress(f"ingest: {message}"))
            if callable(progress) else None
        )
        res = implementation.ingest_documents(
            request.project, staged, source_paths, cfg, progress=ingest_progress,
        )
        if callable(progress):
            progress("ingest: validating outputs and page gates")
        v = validator.validate(res)
        q = validator.evaluate(res, cfg)
        outputs: dict = {}
        detail: dict = {}

        if res.get("passed"):
            model = res["doc"]
            pages = model.get("pages", [])
            expected_pages = [p["page"] for p in pages]
            reports = [
                PageReport.evaluate(
                    self.phase, p["page"],
                    validator.validate_page(res, p),
                    validator.evaluate_page(res, p, cfg),
                )
                for p in pages
            ]
            v = apply_page_gate(staged, self.phase, reports, expected_pages, v, outputs)
            outputs["document_model"] = res["model_path"]
            if res.get("archived") is not None and getattr(res["archived"], "is_file", lambda: False)():
                outputs["source_document"] = res["archived"]
            if res.get("mode") != "digital":
                for key, res_key in (
                    ("source_pdf", "archived"),
                    ("inventory", "inventory_path"),
                    ("extracted", "extracted_path"),
                    ("vision", "vision_path"),
                    ("reconciled", "reconciled_path"),
                    ("document_tex", "rec_tex_path"),
                    ("document_pdf", "rec_pdf_path"),
                    ("source_lock", "lock_path"),
                    ("locked_model", "locked_model"),
                    ("rich_text", "rich_path"),
                ):
                    value = res.get(res_key)
                    if value is not None and getattr(value, "is_file", lambda: False)():
                        outputs[key] = value
                for key, asset_path in res.get("asset_paths", []):
                    outputs[key] = asset_path
            detail = {
                "mode": res.get("mode"),
                "strict": bool(res.get("strict")),
                "scanned_pdf": bool(res.get("scanned_pdf")),
                "source_format": res.get("source_format"),
                "source_count": len(source_paths),
                "source_files": [
                    item.get("filename") for item in (res.get("source_files") or [])
                ] if isinstance(res.get("source_files"), list) else [path.name for path in source_paths],
                "page_count": len(pages),
                "object_count": sum(len(p.get("objects", [])) for p in pages),
                "lock_id": (res.get("lock") or {}).get("lock_id", ""),
            }

        inputs: dict[str, Path] = {"source_document": source_paths[0]}
        for index, path in enumerate(source_paths[1:], start=2):
            inputs[f"source_document_{index}"] = path
        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            gate_path=gp,
            validator_report=v,
            qa_report=q,
            inputs=inputs,
            outputs=outputs,
            staged_dir=staged,
            config=cfg,
            detail=detail,
        )


phase = IngestPhase()
