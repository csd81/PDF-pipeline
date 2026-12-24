from __future__ import annotations
from pathlib import Path
from typing import Any
from p0_core.phase_contract import PhaseRequest, PhaseResult
from p0_core.phase_helpers import committed_artifact_path, run_segment_phase
from p0_core.quality_adapter import terminology_input_files
from . import contracts, implementation, qa, validator


def _p8_inputs(project: Path, cfg: dict[str, Any]) -> dict[str, Path]:
    p6_dir = committed_artifact_path(project, "p6_translate")
    return {
        "translation": p6_dir / "translation.json",
        **{f"terminology_{p.name}": p for p in terminology_input_files(cfg)},
    }


def _p8_outputs(res: dict[str, Any], _staged: Path, _v: dict[str, Any], _q: dict[str, Any]) -> dict[str, Path]:
    if res.get("out_path") and res["out_path"].is_file():
        return {"proofread_final": res["out_path"]}
    return {}


class ProofreadPhase:
    phase = contracts.PHASE

    def run(self, request: PhaseRequest) -> PhaseResult:
        return run_segment_phase(
            phase=self.phase,
            request=request,
            upstream_phase="p6_translate",
            execute_fn=implementation.proofread,
            validate_fn=validator.validate,
            evaluate_fn=qa.evaluate,
            inputs_fn=_p8_inputs,
            collect_outputs_fn=_p8_outputs,
            tsv_stage="p8_proofread",
            tsv_output_key="final_tsv",
            tsv_filename="final_approved.tsv",
        )


phase = ProofreadPhase()
