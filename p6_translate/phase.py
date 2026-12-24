from __future__ import annotations
from pathlib import Path
from typing import Any
from p0_core.io_utils import read_json, write_json
from p0_core.phase_contract import PhaseRequest, PhaseResult
from p0_core.phase_helpers import committed_artifact_path, run_segment_phase
from p0_core.quality_adapter import terminology_input_files
from . import contracts, implementation, qa, validator


def _p6_inputs(project: Path, cfg: dict[str, Any]) -> dict[str, Path]:
    p3_dir = committed_artifact_path(project, "p3_document")
    return {
        "document_model": p3_dir / "document_model.json",
        **{f"terminology_{p.name}": p for p in terminology_input_files(cfg)},
    }


def _p6_outputs(res: dict[str, Any], _staged: Path, _v: dict[str, Any], _q: dict[str, Any]) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    if res.get("trans_path") and res["trans_path"].is_file():
        outputs["translation"] = res["trans_path"]
        outputs["context"] = res["ctx_path"]
        if res.get("pre_path") and res["pre_path"].is_file():
            outputs["pre_translation"] = res["pre_path"]
    staged_decisions = res.get("staged_decisions_path")
    target_decisions = res.get("decisions_path")
    if (
        bool(_v.get("passed"))
        and bool(_q.get("passed"))
        and isinstance(staged_decisions, Path)
        and staged_decisions.is_file()
        and target_decisions is not None
    ):
        write_json(Path(target_decisions), read_json(staged_decisions))
        try:
            staged_decisions.unlink()
        except OSError:
            pass
    return outputs


class TranslatePhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        return run_segment_phase(
            phase=self.phase,
            request=request,
            upstream_phase="p3_document",
            execute_fn=implementation.translate,
            validate_fn=validator.validate,
            evaluate_fn=qa.evaluate,
            inputs_fn=_p6_inputs,
            collect_outputs_fn=_p6_outputs,
            tsv_stage="p6_translate",
            tsv_output_key="review_tsv",
            tsv_filename="review.tsv",
        )


phase = TranslatePhase()
