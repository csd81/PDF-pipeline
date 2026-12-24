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

class VisionPhase:
    phase = contracts.PHASE
    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        _, up_err = require_upstream(request.project, gp, "p1_extract")
        if up_err:
            return upstream_failed_result(phase=self.phase, project=request.project, gate_path=gp, issues=up_err, config=cfg)
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        res = implementation.run_vision(request.project, staged, cfg)
        v, q = validator.validate(res), qa.evaluate(res)
        outputs = {}
        detail = {}
        if res.get("passed"):
            doc = res["doc"]
            extracted_by_page = {p["page"]: p for p in res["extracted"].get("pages", [])}
            expected_pages = sorted(extracted_by_page)
            reports = [
                PageReport.evaluate(
                    self.phase,
                    page["page"],
                    validator.validate_page(res, page, extracted_by_page[page["page"]]),
                    qa.evaluate_page(res, page),
                )
                for page in doc["pages"]
                if page["page"] in extracted_by_page
            ]
            outputs = {"vision": res["path"]}
            v = apply_page_gate(staged, self.phase, reports, expected_pages, v, outputs)
            for idx, snapshot in enumerate(res["snapshots"], 1):
                outputs[f"page_snapshot_{idx:03d}"] = snapshot
            detail = {"page_count": doc["page_count"]}
        p1_dir = committed_artifact_path(request.project, "p1_extract")
        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            gate_path=gp,
            validator_report=v,
            qa_report=q,
            inputs={"extracted": p1_dir / "extracted.json", "source_pdf": p1_dir / "source.pdf"},
            outputs=outputs,
            staged_dir=staged,
            config=cfg,
            detail=detail,
        )

phase = VisionPhase()
