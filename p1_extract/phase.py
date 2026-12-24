from __future__ import annotations
from p0_core.page_gate import PageReport, apply_page_gate
from p0_core.phase_contract import PhaseRequest, PhaseResult
from p0_core.phase_helpers import commit_phase_result, gate_path_for, staging_phase_dir
from . import contracts, implementation, qa, validator


class ExtractPhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        src = request.input_path("source_pdf")
        if src is None or not src.is_file():
            v = {"status": "failed", "passed": False, "issues": [{"code": "missing_source_pdf"}]}
            q = {"status": "not_evaluated", "passed": False}
            return commit_phase_result(phase=self.phase, project=request.project, gate_path=gp,
                                       validator_report=v, qa_report=q, inputs={}, outputs={}, config=cfg)
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        res = implementation.extract_document(request.project, staged, src, cfg)
        v, q = validator.validate(res), qa.evaluate(res)
        outputs: dict = {}
        detail: dict = {}
        if res.get("passed"):
            inventory = res["inventory"]
            pages = inventory.get("pages", [])
            selected = set(inventory.get("selected_pages") or [p["page"] for p in pages])
            pages = [p for p in pages if p.get("page") in selected]
            expected_pages = [p["page"] for p in pages]
            reports = [
                PageReport.evaluate(self.phase, p["page"], validator.validate_page(res, p), qa.evaluate_page(res, p))
                for p in pages
            ]
            v = apply_page_gate(staged, self.phase, reports, expected_pages, v, outputs)
            outputs.update({
                "source_pdf": res["archived"],
                "inventory": res["inventory_path"],
                "extracted": res["path"],
            })
            for key, asset_path in res.get("asset_paths", []):
                outputs[key] = asset_path
            detail = {"page_count": res.get("doc", {}).get("page_count", 0)}
        return commit_phase_result(
            phase=self.phase, project=request.project, gate_path=gp,
            validator_report=v, qa_report=q, inputs={"source_pdf": src},
            outputs=outputs, staged_dir=staged, config=cfg, detail=detail,
        )


phase = ExtractPhase()
