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

from . import contracts, implementation, markdown_export, qa, validator


class ExportPhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        for upstream in ("p5_verify", "p7_figures", "p8_proofread"):
            _, up_err = require_upstream(request.project, gp, upstream)
            if up_err:
                return upstream_failed_result(phase=self.phase, project=request.project, gate_path=gp, issues=up_err, config=cfg)
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        build_res = implementation.build_target(request.project, staged, cfg)
        md_res = {}
        if build_res.get("passed", True):
            md_res = markdown_export.export_markdown(request.project, staged, cfg, target_dir=staged)
        res = {"passed": bool(build_res.get("passed", True)), "build": build_res, "md": md_res}
        v, q = validator.validate(res), qa.evaluate(res)
        outputs: dict = {}
        detail: dict = {}
        if res.get("passed"):
            outputs["target_document"] = build_res["path"]
            if build_res.get("docx_path") is not None and build_res["docx_path"].is_file():
                outputs["target_docx"] = build_res["docx_path"]
            if build_res.get("tex_path") is not None and build_res["tex_path"].is_file():
                outputs["target_tex"] = build_res["tex_path"]
            if build_res.get("pdf_status") == "published" and build_res.get("pdf_path") is not None and build_res["pdf_path"].is_file():
                outputs["target_pdf"] = build_res["pdf_path"]
            for key, asset_path in build_res.get("asset_paths", []):
                outputs[key] = asset_path
            if md_res.get("source_md") is not None and md_res["source_md"].is_file():
                outputs["source_md"] = md_res["source_md"]
            if md_res.get("target_md") is not None and md_res["target_md"].is_file():
                outputs["target_md"] = md_res["target_md"]
            for key, asset_path in md_res.get("asset_paths", []):
                outputs[key] = asset_path
            target_pages = build_res.get("doc", {}).get("pages", [])
            expected_pages = [p["page"] for p in target_pages]
            reports = [
                PageReport.evaluate(self.phase, p["page"], validator.validate_page(res, p), qa.evaluate_page(res, p))
                for p in target_pages
            ]
            v = apply_page_gate(staged, self.phase, reports, expected_pages, v, outputs)
            detail = {
                "pdf_status": build_res.get("pdf_status"),
                "pdf_mode": build_res.get("pdf_mode"),
                "expansion_ratio": build_res.get("expansion", {}).get("document_ratio"),
                "object_count": sum(len(p.get("objects", [])) for p in target_pages),
            }
        p5_dir = committed_artifact_path(request.project, "p5_verify")
        p7_dir = committed_artifact_path(request.project, "p7_figures")
        p8_dir = committed_artifact_path(request.project, "p8_proofread")
        return commit_phase_result(
            phase=self.phase, project=request.project, gate_path=gp,
            validator_report=v, qa_report=q,
            inputs={
                "proofread_final": p8_dir / "proofread_final.json",
                "locked_model": p5_dir / "locked" / "document_model.json",
                "figures": p7_dir / "figures.json",
            },
            outputs=outputs, staged_dir=staged, config=cfg, detail=detail,
        )


phase = ExportPhase()
