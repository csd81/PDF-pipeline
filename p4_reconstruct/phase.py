from __future__ import annotations
from p0_core.page_gate import PageReport, apply_page_gate
from p0_core.phase_contract import PhaseRequest, PhaseResult
from p0_core.phase_helpers import (
    commit_phase_result,
    committed_artifact_path,
    gate_path_for,
    require_upstream,
    staging_phase_dir,
    upstream_failed_result,
)
from . import contracts, implementation, qa, validator

class ReconstructPhase:
    phase = contracts.PHASE
    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        _, up_err = require_upstream(request.project, gp, "p3_document")
        if up_err:
            return upstream_failed_result(phase=self.phase, project=request.project, gate_path=gp, issues=up_err, config=cfg)
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        res = implementation.reconstruct(request.project, staged, cfg)
        outputs: dict[str, object] = {}
        if res.get("tex_path") and res["tex_path"].is_file():
            outputs["document_tex"] = res["tex_path"]
        if res.get("passed") and res.get("pdf_path") and res["pdf_path"].is_file():
            outputs["document_pdf"] = res["pdf_path"]
        for key, asset_path in res.get("asset_paths", []):
            outputs[key] = asset_path
        v = validator.validate(res)
        q = qa.evaluate(res, cfg)
        if res.get("passed") and isinstance(res.get("model"), dict):
            model_pages = res["model"].get("pages", [])
            expected_pages = [p["page"] for p in model_pages]
            reports = [
                PageReport.evaluate(self.phase, p["page"], validator.validate_page(res, p), qa.evaluate_page(res, p, cfg))
                for p in model_pages
            ]
            v = apply_page_gate(staged, self.phase, reports, expected_pages, v, outputs)
        p5_dir = committed_artifact_path(request.project, "p3_document")
        p1_dir = committed_artifact_path(request.project, "p1_extract")
        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            gate_path=gp,
            validator_report=v,
            qa_report=q,
            inputs={"document_model": p5_dir / "document_model.json", "source_pdf": p1_dir / "source.pdf"},
            outputs=outputs,
            staged_dir=staged,
            config=cfg,
            detail={"compile_error": res.get("compile_error", "")} if not res.get("passed") else {},
        )

phase = ReconstructPhase()
