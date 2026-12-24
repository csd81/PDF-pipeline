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


class DocumentPhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        _, up_err = require_upstream(request.project, gp, "p2_vision")
        if up_err:
            return upstream_failed_result(phase=self.phase, project=request.project, gate_path=gp, issues=up_err, config=cfg)
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        res = implementation.build_document(request.project, staged, cfg)
        v, q = validator.validate(res), qa.evaluate(res)
        outputs = {}
        detail = {}
        if res.get("passed"):
            model_pages = res.get("doc", {}).get("pages", [])
            expected_pages = [p["page"] for p in model_pages]
            reports = [
                PageReport.evaluate(self.phase, p["page"], validator.validate_page(res, p), qa.evaluate_page(res, p))
                for p in model_pages
            ]
            outputs = {"document_model": res["path"]}
            v = apply_page_gate(staged, self.phase, reports, expected_pages, v, outputs)
            reconciled_path = res.get("reconcile", {}).get("path")
            if reconciled_path is not None and getattr(reconciled_path, "is_file", lambda: False)():
                outputs["reconciled"] = reconciled_path
            detail = {
                "page_count": len(model_pages),
                "object_count": sum(len(p.get("objects", [])) for p in model_pages),
                "discrepancy_count": len(res.get("reconciled_doc", {}).get("discrepancies", [])),
                "unresolved_count": len(res.get("reconciled_doc", {}).get("unresolved", [])),
            }
        p1_dir = committed_artifact_path(request.project, "p1_extract")
        p2_dir = committed_artifact_path(request.project, "p2_vision")
        return commit_phase_result(
            phase=self.phase, project=request.project, gate_path=gp,
            validator_report=v, qa_report=q,
            inputs={"extracted": p1_dir / "extracted.json", "vision": p2_dir / "vision.json"},
            outputs=outputs, staged_dir=staged, config=cfg, detail=detail,
        )


phase = DocumentPhase()
