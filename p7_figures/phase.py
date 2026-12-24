from __future__ import annotations
from p0_core.decisions import optional_decision_inputs
from p0_core.page_gate import PageReport, apply_page_gate
from p0_core.phase_contract import PhaseRequest, PhaseResult
from p0_core.quality_adapter import terminology_input_files
from p0_core.phase_helpers import (
    commit_phase_result,
    committed_artifact_path,
    gate_path_for,
    require_upstream,
    staging_phase_dir,
    upstream_failed_result,
)
from . import contracts, implementation, qa, validator

class TranslateImagesPhase:
    phase = contracts.PHASE
    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        for upstream in ("p5_verify", "p6_translate"):
            _, up_err = require_upstream(request.project, gp, upstream)
            if up_err:
                return upstream_failed_result(phase=self.phase, project=request.project, gate_path=gp, issues=up_err, config=cfg)
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        res = implementation.translate_images(request.project, staged, cfg)
        outputs: dict = {}
        v = validator.validate(res, cfg)
        q = qa.evaluate(res, cfg) if res.get("passed", True) else {"status": "not_evaluated", "passed": False, "issues": []}
        if res.get("passed", True):
            expected_pages = [p["page"] for p in res["model"].get("pages", [])]
            reports = [
                PageReport.evaluate(self.phase, p["page"], validator.validate_page(res, p), qa.evaluate_page(res, p))
                for p in res["model"].get("pages", [])
            ]
            outputs = {"figures": res["path"]}
            v = apply_page_gate(staged, self.phase, reports, expected_pages, v, outputs)
            for key, asset_path in res.get("asset_paths", []):
                outputs[key] = asset_path
        p1_dir = committed_artifact_path(request.project, "p1_extract")
        p5_dir = committed_artifact_path(request.project, "p5_verify")
        p6_dir = committed_artifact_path(request.project, "p6_translate")
        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            gate_path=gp,
            validator_report=v,
            qa_report=q,
            inputs={
                "source_pdf": p1_dir / "source.pdf",
                "extracted": p1_dir / "extracted.json",
                "translation": p6_dir / "translation.json",
                "context": p6_dir / "context.json",
                "locked_model": p5_dir / "locked" / "document_model.json",
                **{f"terminology_{p.name}": p for p in terminology_input_files(cfg)},
            },
            optional_inputs=optional_decision_inputs(request.project, cfg),
            outputs=outputs,
            staged_dir=staged,
            config=cfg,
            detail={"figure_count": len(res["doc"].get("figures", {}))},
        )

phase = TranslateImagesPhase()
