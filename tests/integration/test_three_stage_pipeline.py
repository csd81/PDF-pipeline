"""Integration coverage for the canonical 3-stage pipeline (ingest -> translate -> export)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.io_utils import read_json
from core.orchestrator import CONTRACT_PHASES, PhaseOrchestrator
from core.phase_contract import PhaseRequest

from _fixtures import MINIMAL_PDF, fake_tex_compiler


class ThreeStagePipelineTests(unittest.TestCase):
    def test_digital_markdown_fast_path_runs_all_three_stages_and_skips_figures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "ws"
            source = tmp / "notes.md"
            source.write_text("# Notes\n\nRegularization reduces variance.\n", encoding="utf-8")
            cfg = {
                "source_document": str(source),
                "source_format": "md",
                "strict_source_lock": False,
                "mock_mode": True,
                "pdf_mode": "not_requested",
                "source_language": "en",
                "target_language": "hu",
                "provider_max_workers": 2,
            }
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            self.assertEqual([r.phase for r in res.records], list(CONTRACT_PHASES))

            p1_dir = project / "project/artifacts/ingest"
            self.assertTrue((p1_dir / "document_model.json").is_file())
            self.assertTrue((p1_dir / "pages/page_gate.json").is_file())
            self.assertFalse((p1_dir / "source_lock.json").exists())
            p1_manifest = read_json(p1_dir / "manifest.json")
            self.assertEqual(p1_manifest["detail"]["mode"], "digital")
            self.assertIn("document_model", p1_manifest["outputs"])

            p2_dir = project / "project/artifacts/translate"
            self.assertTrue((p2_dir / "translation.json").is_file())
            self.assertTrue((p2_dir / "context.json").is_file())
            self.assertTrue((p2_dir / "review.tsv").is_file())
            self.assertFalse((p2_dir / "figures.json").exists())
            p2_manifest = read_json(p2_dir / "manifest.json")
            for key in ("translation", "context", "review_tsv", "page_gate"):
                self.assertIn(key, p2_manifest["outputs"])

            p3_dir = project / "project/artifacts/export"
            self.assertTrue((p3_dir / "target_document.json").is_file())
            self.assertTrue((p3_dir / "target.docx").is_file())
            self.assertTrue((p3_dir / "source.md").is_file())
            self.assertTrue((p3_dir / "target.md").is_file())
            for name in ("source.md", "target.md", "target.docx", "final_approved.tsv", "summary.json"):
                self.assertTrue((project / "results" / name).is_file(), name)

            # Unchanged resume skips every stage.
            again = PhaseOrchestrator(project, config=cfg, resume=True).run()
            self.assertEqual(again.status, "complete", again.to_dict())
            self.assertTrue(all(r.skipped for r in again.records))

    def test_pdf_strict_ingest_locks_in_p1_and_fast_mode_skips_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            regions = [{
                "id": "p1_b1", "kind": "paragraph", "text": "Original value 42.",
                "bbox": [36, 36, 500, 100],
            }]
            base = {
                "source_document": str(pdf),
                "source_format": "pdf",
                "strict_source_lock": True,
                "mock_mode": True,
                "pdf_mode": "not_requested",
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
                "provider_max_workers": 2,
            }

            strict_project = tmp / "strict"
            strict = PhaseOrchestrator(strict_project, config=base).run()
            self.assertEqual(strict.status, "complete", strict.to_dict())
            p1_dir = strict_project / "project/artifacts/ingest"
            lock = read_json(p1_dir / "source_lock.json")
            self.assertEqual(lock["status"], "passed")
            self.assertTrue((p1_dir / "document.tex").is_file())
            self.assertTrue((p1_dir / "document.pdf").is_file())
            self.assertTrue((p1_dir / "locked/document_model.json").is_file())
            self.assertTrue((p1_dir / "rich_text.json").is_file())
            self.assertEqual(read_json(p1_dir / "manifest.json")["detail"]["strict"], True)

            fast_project = tmp / "fast"
            fast = PhaseOrchestrator(
                fast_project, config={**base, "strict_source_lock": False},
            ).run()
            self.assertEqual(fast.status, "complete", fast.to_dict())
            fast_p1 = fast_project / "project/artifacts/ingest"
            fast_lock = read_json(fast_p1 / "source_lock.json")
            self.assertEqual(fast_lock["verification_method"], "pdf_unverified_fast")
            self.assertFalse((fast_p1 / "document.tex").exists())
            self.assertEqual(read_json(fast_p1 / "manifest.json")["detail"]["strict"], False)

    def test_stage_resume_reuses_upstream_after_downstream_export_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            regions = [{
                "id": "p1_b1", "kind": "paragraph", "text": "Original value 42.",
                "bbox": [36, 36, 500, 100],
            }]
            base = {
                "source_pdf": str(pdf),
                "pdf_mode": "not_requested",
                "mock_mode": True,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
            }
            self.assertEqual(PhaseOrchestrator(project, config=base).run().status, "complete")
            rerun = PhaseOrchestrator(
                project, config={**base, "pdf_mode": "optional"}, resume=True,
            ).run()
            self.assertEqual(rerun.status, "complete", rerun.to_dict())
            by_phase = {r.phase: r.skipped for r in rerun.records}
            self.assertTrue(by_phase["ingest"])
            self.assertTrue(by_phase["translate"])
            self.assertFalse(by_phase["export"])
            self.assertTrue((project / "results/target.pdf").is_file())

    def test_cli_needs_review_then_resume_applies_edited_p2_review_tsv(self) -> None:
        from core.cli import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = tmp / "input.md"
            source.write_text("The model uses 16 GB of memory.\n", encoding="utf-8")
            project = tmp / "ws"
            wrong = {"translator": lambda seg, g=None: "A modell 32 GB memóriát használ."}
            with patch("core.cli.build_provider_callables", return_value=wrong):
                rc = cli_main([
                    "run", "--source", str(source), "--project", str(project),
                    "--kb-dir", str(tmp / "kb"), "--model", "fake-model", "--json",
                ])
            self.assertEqual(rc, 1)
            review_tsv = project / "project" / "review" / "translate_human_review.tsv"
            self.assertTrue(review_tsv.is_file())
            lines = review_tsv.read_text(encoding="utf-8").splitlines()
            header = lines[0].split("\t")
            row = lines[1].split("\t")
            row[header.index("proposed_target_text")] = "A modell 16 GB memóriát használ."
            review_tsv.write_text("\n".join(["\t".join(header), "\t".join(row)]) + "\n", encoding="utf-8")

            with patch("core.cli.build_provider_callables", return_value=wrong):
                rc2 = cli_main([
                    "run", "--source", str(source), "--project", str(project),
                    "--kb-dir", str(tmp / "kb"), "--model", "fake-model",
                    "--resume", "--json",
                ])
            self.assertEqual(rc2, 0)
            self.assertIn("A modell 16 GB memóriát használ.", (project / "results" / "target.md").read_text(encoding="utf-8"))
            self.assertTrue((project / "results" / "summary.json").is_file())

    def test_source_tex_ingest_and_source_document_alias(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tex = tmp / "paper.tex"
            tex.write_text(
                "\\documentclass{article}\n\\begin{document}\nOriginal value 42.\n\\end{document}\n",
                encoding="utf-8",
            )
            project = tmp / "proj"

            def fake_compile(tex_path, pdf_path, work_dir, **kwargs):
                Path(pdf_path).write_bytes(fake_tex_compiler(Path(tex_path)))
                return True, ""

            with patch("ingest.implementation.compile_tex_to_pdf", side_effect=fake_compile):
                res = PhaseOrchestrator(
                    project,
                    config={
                        "source_document": str(tex),
                        "source_format": "tex",
                        "strict_source_lock": False,
                        "mock_mode": True,
                        "pdf_mode": "not_requested",
                        "vision_caller": lambda p: {"regions": [{
                            "id": "p1_b1", "kind": "paragraph", "text": "Original value 42.",
                            "bbox": [36, 36, 500, 100],
                        }]},
                    },
                ).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            p1_manifest = read_json(project / "project/artifacts/ingest/manifest.json")
            self.assertEqual(p1_manifest["detail"]["source_format"], "tex")
            self.assertTrue((project / "project/artifacts/ingest/compiled_source.pdf").is_file())
            # Backwards-compatible alias resolution on PhaseRequest.
            req = PhaseRequest(
                phase="ingest", project=project,
                config={"source_pdf": str(tex)},
            )
            self.assertEqual(req.input_path("source_document"), tex.resolve())


if __name__ == "__main__":
    unittest.main()
