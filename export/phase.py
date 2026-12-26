"""Stage 3 phase: multi-format export, QA validation, and atomic release."""
from __future__ import annotations

from pipeline.state import (
    PhaseRequest, PhaseResult, commit_phase_result, committed_artifact_path,
    require_upstream, resolve_document_model_path, resolve_translation_path, staging_phase_dir,
    upstream_failed_result,
)
from . import assembler, markdown_export, validator


def _upstream_failure(request: PhaseRequest, cfg: dict):
    for upstream in ("ingest", "translate"):
        _, up_err = require_upstream(request.project, upstream)
        if up_err:
            return upstream_failed_result(
                phase=ExportPhase.phase, project=request.project,
                issues=up_err, config=cfg,
            )
    return None


def _phase_inputs(request: PhaseRequest, s1_dir, s2_dir) -> dict:
    inputs = {
        "document_model": resolve_document_model_path(request.project, ingest_dir=s1_dir),
        "translation": resolve_translation_path(request.project, translate_dir=s2_dir),
    }
    figures_path = s2_dir / "figures.json"
    if figures_path.is_file():
        inputs["figures"] = figures_path
    return inputs


def _collect_outputs(build_res: dict, md_res: dict) -> dict:
    outputs = {"target_document": build_res["path"]}
    docx_path = build_res.get("docx_path")
    if docx_path is not None and docx_path.is_file():
        outputs["target_docx"] = docx_path
    for key, asset_path in build_res.get("asset_paths", []):
        outputs[key] = asset_path
    for key in ("source_md", "target_md"):
        value = md_res.get(key)
        if value is not None and getattr(value, "is_file", lambda: False)():
            outputs[key] = value
    for key, asset_path in md_res.get("asset_paths", []):
        outputs[key] = asset_path
    return outputs


class ExportPhase:
    phase = "export"

    def run(self, request: PhaseRequest) -> PhaseResult:
        cfg = dict(request.config)
        failure = _upstream_failure(request, cfg)
        if failure is not None:
            return failure

        s1_dir = committed_artifact_path(request.project, "ingest")
        s2_dir = committed_artifact_path(request.project, "translate")
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)

        build_res = assembler.build_target(
            request.project, staged, cfg, s1_dir=s1_dir, s2_dir=s2_dir,
        )
        md_res = {}
        if build_res.get("passed", True):
            md_res = markdown_export.export_markdown(
                request.project, staged, cfg, target_dir=staged,
            )
        res = {"passed": bool(build_res.get("passed", True)), "build": build_res, "md": md_res}
        v, q = validator.validate(res), validator.evaluate(res)

        outputs: dict = {}
        detail: dict = {}
        if res.get("passed"):
            outputs = _collect_outputs(build_res, md_res)
            target_pages = build_res.get("doc", {}).get("pages", [])
            detail = {
                "object_count": sum(len(p.get("objects", [])) for p in target_pages),
            }

        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            validator_report=v,
            qa_report=q,
            inputs=_phase_inputs(request, s1_dir, s2_dir),
            outputs=outputs,
            staged_dir=staged,
            config=cfg,
            detail=detail,
        )


phase = ExportPhase()
