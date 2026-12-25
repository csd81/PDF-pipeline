"""Stage 2 phase: translation, proofreading QA, and figure translation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.decisions import optional_decision_inputs
from core.io_utils import read_json, write_json
from core.page_gate import apply_segment_page_gate
from core.phase_contract import PhaseRequest, PhaseResult
from core.phase_helpers import (
    commit_phase_result,
    committed_artifact_path,
    gate_path_for,
    require_upstream,
    staging_phase_dir,
    upstream_failed_result,
)
from core.quality_adapter import terminology_input_files
from core.review_tsv import segment_statuses, write_review_tsv

from . import contracts, implementation, qa, validator


class TranslatePhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        _, up_err = require_upstream(request.project, gp, "ingest")
        if up_err:
            return upstream_failed_result(
                phase=self.phase, project=request.project, gate_path=gp,
                issues=up_err, config=cfg,
            )

        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "manual"), self.phase)
        res = implementation.run_translation(request.project, staged, cfg)
        v = validator.validate(res, cfg)
        q = (
            qa.evaluate(res, cfg)
            if res.get("passed")
            else {"status": "not_evaluated", "passed": False, "issues": []}
        )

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
            v = apply_segment_page_gate(staged, self.phase, segments, v, q, outputs)
            if v.get("passed") and q.get("passed"):
                statuses = segment_statuses(segments, v, q)
                outputs["review_tsv"] = write_review_tsv(
                    staged / "review.tsv", segments, self.phase, statuses,
                )
                outputs["final_tsv"] = write_review_tsv(
                    staged / "final_approved.tsv", segments, self.phase, statuses,
                )

        p1_dir = committed_artifact_path(request.project, "ingest")
        locked_model = p1_dir / "locked" / "document_model.json"
        model_input = locked_model if locked_model.is_file() else (p1_dir / "document_model.json")
        inputs: dict[str, Path] = {
            "document_model": model_input,
            **{f"terminology_{p.name}": p for p in terminology_input_files(cfg)},
        }
        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            gate_path=gp,
            validator_report=v,
            qa_report=q,
            inputs=inputs,
            optional_inputs=optional_decision_inputs(request.project, cfg),
            outputs=outputs,
            staged_dir=staged,
            config=cfg,
            detail={"segment_count": len(segments), "stage": res.get("stage", "")},
        )


phase = TranslatePhase()
