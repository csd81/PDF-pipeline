"""Stage 2 phase: translation, proofreading QA, and figure translation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.decisions import optional_decision_inputs, review_tsv_file
from core.io_utils import read_json, sha256_file, write_json
from pipeline.state import (
    PhaseRequest, PhaseResult, commit_phase_result, require_upstream,
    resolve_document_model_path, staging_phase_dir, upstream_failed_result,
)
from pipeline.kb import terminology_input_files
from pipeline.review_tsv import (
    merge_review_proposals, segment_statuses, write_bitext_tsv, write_review_tsv,
)

from . import implementation, validator


class TranslatePhase:
    phase = "translate"

    def run(self, request: PhaseRequest) -> PhaseResult:
        cfg = dict(request.config)
        _, up_err = require_upstream(request.project, "ingest")
        if up_err:
            return upstream_failed_result(
                phase=self.phase, project=request.project,
                issues=up_err, config=cfg,
            )

        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        pre_term_hashes = {
            p.name: sha256_file(p)
            for p in terminology_input_files(cfg)
            if p.is_file()
        }
        progress = request.progress
        translate_progress = (
            (lambda message: progress(f"translate: {message}"))
            if callable(progress) else None
        )
        res = implementation.run_translation(request.project, staged, cfg, progress=translate_progress)
        if callable(progress):
            progress("translate: validating outputs and page gates")
        v = validator.validate(res, cfg)
        q = (
            validator.evaluate(res, cfg)
            if res.get("passed")
            else {"status": "not_evaluated", "passed": False, "issues": []}
        )
        # Fail closed: only a complete stage result may commit a passing gate.
        if res.get("passed") and str(res.get("stage") or "") not in {"", "complete"}:
            stage_code = f"translate_stage_{res.get('stage')}"
            if v.get("passed") and q.get("passed"):
                v = {
                    **v,
                    "status": "failed",
                    "passed": False,
                    "issues": [*list(v.get("issues") or []), {"code": stage_code}],
                }

        outputs: dict[str, Any] = {}
        segments = (res.get("doc") or {}).get("segments") or []
        if res.get("passed"):
            if res.get("translate") is not None:
                t = res["translate"]
                if isinstance(t.get("trans_path"), Path) and t["trans_path"].is_file():
                    outputs["translation"] = t["trans_path"]
                if isinstance(t.get("ctx_path"), Path) and t["ctx_path"].is_file():
                    outputs["context"] = t["ctx_path"]
                if isinstance(t.get("pre_path"), Path) and t["pre_path"].is_file():
                    outputs["pre_translation"] = t["pre_path"]
                staged_dec = t.get("staged_decisions_path")
                target_dec = t.get("decisions_path")
                if (
                    v.get("passed") and q.get("passed")
                    and isinstance(staged_dec, Path) and staged_dec.is_file()
                    and target_dec is not None
                ):
                    write_json(Path(target_dec), read_json(staged_dec))
                    try:
                        staged_dec.unlink()
                    except OSError:
                        pass
            if res.get("proofread") is not None:
                proof = res["proofread"]
                if isinstance(proof.get("out_path"), Path) and proof["out_path"].is_file():
                    outputs["proofread_final"] = proof["out_path"]
            if res.get("figures") is not None:
                fig = res["figures"]
                if isinstance(fig.get("path"), Path) and fig["path"].is_file():
                    outputs["figures"] = fig["path"]
                for key, path in fig.get("asset_paths", []):
                    outputs[key] = path
            if segments:
                outputs["translation_bitext"] = write_bitext_tsv(
                    staged / "bitext.tsv", segments,
                )
            if v.get("passed") and q.get("passed"):
                statuses = segment_statuses(segments, v, q)
                review_out = write_review_tsv(
                    staged / "review.tsv", segments, self.phase, statuses,
                )
                review_source = review_tsv_file(request.project, cfg)
                if review_source is not None:
                    merge_review_proposals(review_out, review_source)
                outputs["review_tsv"] = review_out
                outputs["final_tsv"] = write_review_tsv(
                    staged / "final_approved.tsv", segments, self.phase, statuses,
                )

        post_term_files = terminology_input_files(cfg)
        post_term_hashes = {
            p.name: sha256_file(p)
            for p in post_term_files
            if p.is_file()
        }
        terminology_mutated = pre_term_hashes != post_term_hashes
        if terminology_mutated and callable(progress):
            progress(
                "translate: KB rules updated mid-run; re-run translate cleanly "
                "to apply newly promoted rules to earlier segments"
            )

        inputs: dict[str, Path] = {
            "document_model": resolve_document_model_path(request.project),
            **{f"terminology_{p.name}": p for p in post_term_files},
        }
        effective_cfg = cfg
        translate_res = res.get("translate") if isinstance(res.get("translate"), dict) else {}
        fallback_decisions = translate_res.get("fallback_decisions") or res.get("fallback_decisions")
        if fallback_decisions and not cfg.get("review_tsv_path"):
            from pipeline.review_tsv import review_tsv_path
            if review_tsv_path(request.project).is_file():
                effective_cfg = {**cfg, "review_tsv_path": str(review_tsv_path(request.project))}
        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            validator_report=v,
            qa_report=q,
            inputs=inputs,
            optional_inputs=optional_decision_inputs(request.project, effective_cfg),
            outputs=outputs,
            staged_dir=staged,
            config=effective_cfg,
            detail={
                "segment_count": len(segments),
                "stage": res.get("stage", ""),
                "terminology_mutated_mid_run": terminology_mutated,
                "pre_terminology_sha256": pre_term_hashes,
                "post_terminology_sha256": post_term_hashes,
            },
        )


phase = TranslatePhase()
