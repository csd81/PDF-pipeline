"""Stage 1 phase: unified ingest, modeling, and strict PDF/TeX verification."""
from __future__ import annotations

from pipeline.page_gate import PageReport, apply_page_gate
from pipeline.phase_contract import PhaseRequest, PhaseResult
from pipeline.phase_helpers import commit_phase_result, gate_path_for, staging_phase_dir

from . import contracts, implementation, validator


class IngestPhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        src = (
            request.input_path("source_document")
            or request.input_path("source_pdf")
            or request.input_path("source")
        )
        if src is None or not src.is_file():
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
        res = implementation.ingest_document(request.project, staged, src, cfg, progress=ingest_progress)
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
                "page_count": len(pages),
                "object_count": sum(len(p.get("objects", [])) for p in pages),
                "lock_id": (res.get("lock") or {}).get("lock_id", ""),
            }

        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            gate_path=gp,
            validator_report=v,
            qa_report=q,
            inputs={"source_document": src},
            outputs=outputs,
            staged_dir=staged,
            config=cfg,
            detail=detail,
        )


phase = IngestPhase()
