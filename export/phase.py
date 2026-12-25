"""Stage 3 phase: multi-format export, QA validation, and atomic release."""
from __future__ import annotations

from core.page_gate import PageReport, apply_page_gate
from core.phase_contract import PhaseRequest, PhaseResult
from core.phase_helpers import (
    commit_phase_result,
    committed_artifact_path,
    gate_path_for,
    require_upstream,
    staging_phase_dir,
    upstream_failed_result,
)
from . import implementation, markdown_export, qa, validator

from . import contracts


class ExportPhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        for upstream in ("ingest", "translate"):
            _, up_err = require_upstream(request.project, gp, upstream)
            if up_err:
                return upstream_failed_result(
                    phase=self.phase, project=request.project, gate_path=gp,
                    issues=up_err, config=cfg,
                )

        s1_dir = committed_artifact_path(request.project, "ingest")
        s2_dir = committed_artifact_path(request.project, "translate")
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)

        build_res = implementation.build_target(
            request.project, staged, cfg, s1_dir=s1_dir, s2_dir=s2_dir,
        )
        md_res = {}
        if build_res.get("passed", True):
            md_res = markdown_export.export_markdown(
                request.project, staged, cfg, target_dir=staged,
            )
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
            if (
                build_res.get("pdf_status") == "published"
                and build_res.get("pdf_path") is not None
                and build_res["pdf_path"].is_file()
            ):
                outputs["target_pdf"] = build_res["pdf_path"]
            for key, asset_path in build_res.get("asset_paths", []):
                outputs[key] = asset_path
            for key in ("source_md", "target_md"):
                value = md_res.get(key)
                if value is not None and getattr(value, "is_file", lambda: False)():
                    outputs[key] = value
            for key, asset_path in md_res.get("asset_paths", []):
                outputs[key] = asset_path

            target_pages = build_res.get("doc", {}).get("pages", [])
            expected_pages = [p["page"] for p in target_pages]
            reports = [
                PageReport.evaluate(
                    self.phase, p["page"],
                    validator.validate_page(res, p),
                    qa.evaluate_page(res, p),
                )
                for p in target_pages
            ]
            v = apply_page_gate(staged, self.phase, reports, expected_pages, v, outputs)
            detail = {
                "pdf_status": build_res.get("pdf_status"),
                "pdf_mode": build_res.get("pdf_mode"),
                "expansion_ratio": build_res.get("expansion", {}).get("document_ratio"),
                "object_count": sum(len(p.get("objects", [])) for p in target_pages),
            }

        locked_model = s1_dir / "locked" / "document_model.json"
        model_input = locked_model if locked_model.is_file() else (s1_dir / "document_model.json")
        proof_input = s2_dir / "proofread_final.json"
        if not proof_input.is_file():
            proof_input = s2_dir / "translation.json"
        inputs = {
            "document_model": model_input,
            "translation": proof_input,
        }
        figures_path = s2_dir / "figures.json"
        if figures_path.is_file():
            inputs["figures"] = figures_path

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


phase = ExportPhase()
