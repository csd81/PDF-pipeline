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


class VerifyPhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        _, up_err = require_upstream(request.project, gp, "p4_reconstruct")
        if up_err:
            return upstream_failed_result(phase=self.phase, project=request.project, gate_path=gp, issues=up_err, config=cfg)
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        verify_res = implementation.verify_and_lock(request.project, staged, cfg)
        rich_res = {}
        if verify_res.get("passed"):
            rich_res = implementation.export_rich_text(request.project, staged, cfg, verify_dir=staged)
        res = {"passed": bool(verify_res.get("passed") and rich_res), "verify": verify_res, "rich": rich_res,
               "error": verify_res.get("error", "")}
        v, q = validator.validate(res), qa.evaluate(res)
        outputs = {}
        detail = {}
        if res.get("passed"):
            outputs = {"source_lock": verify_res["lock_path"], "locked_model": verify_res["locked_model"]}
            if rich_res.get("path") is not None and getattr(rich_res["path"], "is_file", lambda: False)():
                outputs["rich_text"] = rich_res["path"]
            for key, path in verify_res.get("verification_paths", []):
                outputs[key] = path
            detail = {"lock_id": verify_res["lock"].get("lock_id"),
                      "object_count": verify_res["lock"].get("object_count", 0),
                      "segment_count": len(rich_res.get("doc", {}).get("segments", []))}
            model_pages = verify_res.get("model", {}).get("pages", [])
            if model_pages:
                expected_pages = [p["page"] for p in model_pages]
                reports = [
                    PageReport.evaluate(self.phase, p["page"], validator.validate_page(res, p), qa.evaluate_page(res, p))
                    for p in model_pages
                ]
                v = apply_page_gate(staged, self.phase, reports, expected_pages, v, outputs)
        p3_dir = committed_artifact_path(request.project, "p3_document")
        p1_dir = committed_artifact_path(request.project, "p1_extract")
        p4_dir = committed_artifact_path(request.project, "p4_reconstruct")
        return commit_phase_result(
            phase=self.phase, project=request.project, gate_path=gp,
            validator_report=v, qa_report=q,
            inputs={
                "document_model": p3_dir / "document_model.json",
                "source_pdf": p1_dir / "source.pdf",
                "reconstruction_pdf": p4_dir / "document.pdf",
                "reconstruction_tex": p4_dir / "document.tex",
            },
            outputs=outputs, staged_dir=staged, config=cfg, detail=detail,
        )


phase = VerifyPhase()
