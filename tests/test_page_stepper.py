"""Integration tests for strict page-by-page stepping with Knowledge DB lock-in."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from p0_core.io_utils import write_json
from p0_core.phase_contract import PhaseRequest, PhaseResult
from p0_core.phase_helpers import commit_phase_result, gate_path_for, staging_phase_dir
from p6_translate.phase import phase as p6_phase
from review_ui.knowledge_db import KnowledgeDB
from review_ui.page_stepper import step_pages
from review_ui.store import ReviewStore


class _StubExtractPhase:
    phase = "p1_extract"

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "test"), self.phase)
        src = staged / "source.pdf"
        src.write_bytes(b"%PDF-1.4\n%%EOF\n")
        inv = staged / "inventory.json"
        write_json(inv, {"page_count": 2})
        ext = staged / "extracted.json"
        write_json(ext, {"page_count": 2, "pages": []})
        pg = staged / "pages" / "page_gate.json"
        write_json(pg, {"status": "passed", "passed": True})
        ok = {"status": "passed", "passed": True, "issues": []}
        return commit_phase_result(
            phase=self.phase, project=request.project, gate_path=gp,
            validator_report=ok, qa_report=ok, inputs={},
            outputs={"source_pdf": src, "inventory": inv, "extracted": ext, "page_gate": pg},
            staged_dir=staged, config=cfg,
        )


class _StubVisionPhase:
    phase = "p2_vision"

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "test"), self.phase)
        vis = staged / "vision.json"
        write_json(vis, {"page_count": 2, "pages": []})
        pg = staged / "pages" / "page_gate.json"
        write_json(pg, {"status": "passed", "passed": True})
        ok = {"status": "passed", "passed": True, "issues": []}
        return commit_phase_result(
            phase=self.phase, project=request.project, gate_path=gp,
            validator_report=ok, qa_report=ok, inputs={},
            outputs={"vision": vis, "page_gate": pg},
            staged_dir=staged, config=cfg,
        )


class _StubDocumentPhase:
    """Minimal p3_document phase emitting a 2-page DocumentModel without PyMuPDF."""

    phase = "p3_document"

    def run(self, request: PhaseRequest) -> PhaseResult:
        gp = gate_path_for(request)
        cfg = dict(request.config)
        selected = [int(p) for p in (cfg.get("pages") or [1, 2])]
        staged = staging_phase_dir(request.project, str(cfg.get("run_id") or "test"), self.phase)
        all_pages = {
            1: {
                "page": 1,
                "width": 595.0,
                "height": 842.0,
                "objects": [{
                    "id": "p1_b1",
                    "kind": "paragraph",
                    "section": "Methods",
                    "text": "Regularization reduces variance with small bias.",
                    "bbox": [36.0, 36.0, 520.0, 100.0],
                    "reading_order": 1,
                }],
            },
            2: {
                "page": 2,
                "width": 595.0,
                "height": 842.0,
                "objects": [{
                    "id": "p2_b1",
                    "kind": "paragraph",
                    "section": "Methods",
                    "text": "L2 regularization reduces variance with small bias.",
                    "bbox": [36.0, 36.0, 520.0, 100.0],
                    "reading_order": 1,
                }],
            },
        }
        model_path = staged / "document_model.json"
        write_json(
            model_path,
            {
                "schema_version": 1,
                "source_sha256": "deadbeef",
                "page_count": len(selected),
                "pages": [all_pages[p] for p in selected],
            },
        )
        page_gate = staged / "pages" / "page_gate.json"
        write_json(page_gate, {"status": "passed", "passed": True, "pages": selected})
        ok = {"status": "passed", "passed": True, "issues": []}
        return commit_phase_result(
            phase=self.phase,
            project=request.project,
            gate_path=gp,
            validator_report=ok,
            qa_report=ok,
            inputs={},
            outputs={"document_model": model_path, "page_gate": page_gate},
            staged_dir=staged,
            config=cfg,
        )


class TestPageStepper(unittest.TestCase):
    def test_page1_review_locks_and_feeds_few_shot_into_page2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "proj"
            project.mkdir()
            learned = tmp_path / "learned_v1.jsonl"
            term_dir = tmp_path / "terminology"

            translator_calls: list[tuple[str, list[dict[str, str]]]] = []

            def translator(seg: dict[str, object], glossary=None) -> str:
                sid = str(seg.get("segment_id") or "")
                few_shot = list(seg.get("few_shot_examples") or [])
                translator_calls.append((sid, few_shot))
                if sid == "p1_b1":
                    # Deliberately bad draft on Page 1 to trigger human review barrier
                    return "A regularizáció növeli a varianciát."
                return "Az L2 regularizáció kis torzítással csökkenti a varianciát."

            def judge(seg: dict[str, object]) -> dict[str, object]:
                tgt = str(seg.get("target_text") or "")
                if "növeli" in tgt:
                    return {
                        "passed": False,
                        "score": 0.2,
                        "issues": [{"category": "polarity", "severity": "major", "message": "reduces -> növeli"}],
                    }
                return {"passed": True, "score": 0.96, "issues": []}

            reviewed_pages: list[int] = []

            def simulated_human_review(proj: Path, tsv_path: Path, page: int) -> bool:
                reviewed_pages.append(page)
                store = ReviewStore(
                    proj,
                    tsv_path=tsv_path,
                    knowledge_db=KnowledgeDB(
                        kb_dir=tmp_path / "kb",
                        terminology_dir=term_dir,
                        learned_jsonl=learned,
                    ),
                )
                store.save_proposal(
                    "p1_b1:s1",
                    "A regularizáció kis torzítással csökkenti a varianciát.",
                )
                return True

            cfg = {
                "mock_mode": True,
                "translator": translator,
                "semantic_evaluator": judge,
                "semantic_evaluate_all": True,
                "max_repair_attempts": 0,
                "kb_dir": str(tmp_path / "kb"),
                "learned_jsonl": str(learned),
                "terminology_dir": str(term_dir),
            }

            report = step_pages(
                project,
                pages=[1, 2],
                config=cfg,
                phases={
                    "p1_extract": _StubExtractPhase(),
                    "p2_vision": _StubVisionPhase(),
                    "p3_document": _StubDocumentPhase(),
                    "p6_translate": p6_phase,
                },
                required_translate_phases=("p1_extract", "p2_vision", "p3_document", "p6_translate"),
                review_handler=simulated_human_review,
                run_final_export=False,
            )

            self.assertTrue(report.passed, report.to_dict())
            self.assertEqual(report.completed_pages, (1, 2))
            self.assertEqual(reviewed_pages, [1])
            self.assertTrue(report.outcomes[0].review_triggered)
            self.assertFalse(report.outcomes[1].review_triggered)

            # Page 1 was locked into decisions.json and NOT re-translated when Page 2 ran
            p1_calls = [c for c in translator_calls if c[0] == "p1_b1"]
            p2_calls = [c for c in translator_calls if c[0] == "p2_b1"]
            self.assertEqual(len(p1_calls), 1)
            self.assertEqual(len(p2_calls), 1)

            # Page 2 received Page 1's human-approved translation as a few-shot example
            self.assertGreaterEqual(len(p2_calls[0][1]), 1)
            self.assertIn("torzítással", p2_calls[0][1][0]["approved_target"])

            # Both pages are locked in decisions.json
            decisions = json.loads((project / "decisions.json").read_text(encoding="utf-8"))
            self.assertEqual(
                decisions["p1_b1"],
                "A regularizáció kis torzítással csökkenti a varianciát.",
            )
            self.assertEqual(
                decisions["p2_b1"],
                "Az L2 regularizáció kis torzítással csökkenti a varianciát.",
            )


if __name__ == "__main__":
    unittest.main()
