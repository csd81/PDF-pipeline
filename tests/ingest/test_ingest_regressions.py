import functools
import io
import json
import os
import threading
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from pipeline import publication as publication
from pipeline.artifact_contract import ArtifactManifest, validate_artifact_manifest
from core.io_utils import read_json
from pipeline.cli import build_config, build_parser
from core.errors import BudgetExceededError, ConfigurationError, InsufficientDiskSpaceError
from pipeline.llm import _cost_usd, build_provider_callables, chat, llm_semantic_evaluator_callable
from pipeline.phase_contract import CONTRACT_PHASES, PHASE_CONFIG_KEYS, phase_config_fingerprint, validate_phase_config
from pipeline.phase_helpers import commit_phase_result
from pipeline.orchestrator import PhaseOrchestrator
from pipeline.publication import _check_deliverable
from pipeline.quality_adapter import _GenericLinguisticValidator, quality_hard_issues, quality_qa_issues, run_custom_evaluators
from core.redaction import collect_secret_values, is_secret_key
from core.tex_utils import TEX_UNICODE_FALLBACK_PREAMBLE, UNSAFE_TEX_RE, is_equation_line
from pipeline.semantic_qa import evaluate_semantic_qa
from core import budget
from core.budget import aggregate_api_usage
from core.execution import invoke_tracked_callable, run_bounded
from core.budget import budget_ledger
from core.run_log import append_event
from export.validator import evaluate_build as build_qa_evaluate
from export.validator import validate_build as build_validate
from export.assembler import _compile_target_pdf
from ingest.reconstruct_implementation import render_latex
from export.reflow_latex import LayoutOverflowError, _layout_reflow_entries, render_target_latex
from export.reflow_latex import _collect_fixed_anchors
from export.pdf_verifier import _check_figure_refs
from export.validator import _validate_markdown
from export.pdf_verifier import _verify_pdf
from ingest.verify_implementation import _check_verification_text, _missing_numbers
from _fixtures import MINIMAL_PDF, fake_tex_compiler


class AuditRegressionTests(unittest.TestCase):
    def test_atomic_commit_manifest_failure_preserves_previous_result(self):
        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            project.mkdir()
            gate_path = project / "project/logs/gate_manifest.json"
            passed = {"status": "passed", "passed": True, "issues": []}
            staged1 = project / "_staging/r1/p1"
            staged1.mkdir(parents=True)
            out1 = staged1 / "result.txt"
            out1.write_text("old", encoding="utf-8")
            commit_phase_result(
                phase="p1_test", project=project, gate_path=gate_path,
                validator_report=passed, qa_report=passed, inputs={}, outputs={"result": out1},
                staged_dir=staged1,
            )
            committed = project / "project/artifacts/p1_test"
            before = (committed / "result.txt").read_text(encoding="utf-8")
            before_manifest = (committed / "manifest.json").read_bytes()
            staged2 = project / "_staging/r2/p1"
            staged2.mkdir(parents=True)
            out2 = staged2 / "result.txt"
            out2.write_text("new", encoding="utf-8")
            with self.assertRaises(OSError):
                with patch.object(ArtifactManifest, "write", side_effect=OSError("disk full")):
                    commit_phase_result(
                        phase="p1_test", project=project, gate_path=gate_path,
                        validator_report=passed, qa_report=passed, inputs={},
                        outputs={"result": out2}, staged_dir=staged2,
                    )
            self.assertEqual((committed / "result.txt").read_text(encoding="utf-8"), before)
            self.assertEqual((committed / "manifest.json").read_bytes(), before_manifest)

    def test_gate_reports_redact_known_secrets(self):
        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            project.mkdir()
            gate_path = project / "project/logs/gate_manifest.json"
            staged = project / "_staging/r1/p1"
            staged.mkdir(parents=True)
            out = staged / "result.txt"
            out.write_text("ok", encoding="utf-8")
            commit_phase_result(
                phase="p1_test", project=project, gate_path=gate_path,
                validator_report={"status": "passed", "passed": True, "issues": []},
                qa_report={"status": "passed", "passed": True,
                           "issues": [{"code": "leak", "message": "token TOPSECRET_123"}]},
                inputs={}, outputs={"result": out}, staged_dir=staged,
                config={"llm_api_key": "TOPSECRET_123"},
            )
            gate_text = gate_path.read_text(encoding="utf-8")
            self.assertNotIn("TOPSECRET_123", gate_text)
            self.assertIn("<redacted>", gate_text)

    def test_p2_verifier_runs_for_empty_primary_regions(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "s.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.draw_rect(pymupdf.Rect(36, 36, 500, 100), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
            pdf.write_bytes(doc.tobytes())
            doc.close()
            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "vision_caller": lambda p: {"regions": []},
                "verification_vision_caller": lambda p: {"regions": [
                    {"id": "p1_b1", "kind": "paragraph", "text": "hello", "bbox": [36, 36, 500, 100]}
                ]},
            }
            cfg["strict_source_lock"] = False
            result = PhaseOrchestrator(project, required_phases=["ingest"], config=cfg).run()
            self.assertEqual(result.status, "validation_failed")
            self.assertEqual(result.failed_phase, "ingest")
            self.assertIn("vision_primary_regions_missing",
                          {i.get("code") for i in result.records[-1].issues})

    def test_p5_number_check_is_language_aware(self):
        self.assertEqual(
            _missing_numbers(1, [{"id": "o1", "text": "Érték 1 425"}], "Érték 1425", lang="hu"),
            [],
        )
        missing = _missing_numbers(1, [{"id": "o1", "text": "Value 1 425"}], "Value 1425", lang="en")
        self.assertTrue(missing)

    def test_partial_run_rejects_stale_downstream_resume(self):
        from _fixtures import fake_tex_compiler
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [
                    {"id": "p1_b1", "kind": "paragraph", "text": "Original value 42",
                     "bbox": [36, 36, 500, 100]}
                ]},
            }
            self.assertEqual(PhaseOrchestrator(project, config=cfg).run().status, "complete")
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 72), "Original value 43")
            pdf.write_bytes(doc.tobytes())
            doc.close()
            p1 = PhaseOrchestrator(project, required_phases=["ingest"], config=cfg).run()
            self.assertEqual(p1.status, "partial_complete", p1.to_dict())
            resumed = PhaseOrchestrator(
                project, required_phases=["export"], config=cfg, resume=True,
            ).run()
            self.assertEqual(resumed.status, "validation_failed")
            self.assertEqual(resumed.failed_phase, "export")
            self.assertIn("stale_upstream_artifacts",
                          {i.get("code") for i in resumed.records[-1].issues})

    def test_stage_resume_skips_unaffected_upstream_stages(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            base = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [
                    {"id": "p1_b1", "kind": "paragraph", "text": "Original value 42",
                     "bbox": [36, 36, 500, 100]}
                ]},
            }
            self.assertEqual(PhaseOrchestrator(project, config=base).run().status, "complete")
            changed = {**base, "pdf_mode": "optional"}
            rerun = PhaseOrchestrator(project, config=changed, resume=True).run()
            self.assertEqual(rerun.status, "complete", rerun.to_dict())
            by_phase = {r.phase: r.skipped for r in rerun.records}
            self.assertTrue(by_phase["ingest"])
            self.assertTrue(by_phase["translate"])
            self.assertFalse(by_phase["export"])

    def test_bidirectional_mock_pipeline_runs(self):
        for key, source_lang, target_lang, text in (
            ("en_hu", "en", "hu", "Original value 42."),
            ("hu_en", "hu", "en", "Az érték 42."),
        ):
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                project = tmp / key
                project.mkdir()
                pdf = tmp / "golden.pdf"
                pdf.write_bytes(MINIMAL_PDF)
                cfg = {
                    "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                    "source_language": source_lang, "target_language": target_lang,
                    "tex_compiler": fake_tex_compiler,
                    "vision_caller": lambda page, t=text: {
                        "regions": [{"id": "p1_b1", "kind": "paragraph", "text": t,
                                     "bbox": [36, 36, 500, 100]}]
                    },
                }
                result = PhaseOrchestrator(project, config=cfg).run()
                self.assertEqual(result.status, "complete", (key, result.to_dict()))
                self.assertTrue((project / "results" / "target.md").is_file())

    def test_full_pipeline_human_override_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            (project / "decisions.json").write_text(
                json.dumps({"p1_b1": "Emberi felulbiralat 42"}), encoding="utf-8",
            )
            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [
                    {"id": "p1_b1", "kind": "paragraph", "text": "Original value 42",
                     "bbox": [36, 36, 500, 100]}
                ]},
            }
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            self.assertIn("Emberi felulbiralat 42",
                          (project / "results/target.md").read_text(encoding="utf-8"))
            again = PhaseOrchestrator(project, config=cfg, resume=True).run()
            self.assertEqual(again.status, "complete")
            self.assertTrue(all(r.skipped for r in again.records))

    def test_budget_and_verification_config_keys_affect_fingerprints(self):
        self.assertNotEqual(
            phase_config_fingerprint("translate", {"estimated_call_cost_usd": 0.01}),
            phase_config_fingerprint("translate", {"estimated_call_cost_usd": 0.02}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("ingest", {"verification_render_dpi": 144}),
            phase_config_fingerprint("ingest", {"verification_render_dpi": 150}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("translate", {"estimated_input_tokens": 1000}),
            phase_config_fingerprint("translate", {"estimated_input_tokens": 2000}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("translate", {"register": "academic"}),
            phase_config_fingerprint("translate", {"register": "informal_singular"}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("ingest", {"verification_vision_caller": "a"}),
            phase_config_fingerprint("ingest", {"verification_vision_caller": "b"}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("export", {"tex_engine": "tectonic"}),
            phase_config_fingerprint("export", {"tex_engine": "xelatex"}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("export", {"target_language": "hu"}),
            phase_config_fingerprint("export", {"target_language": "en"}),
        )

    def test_p5_mock_mode_checks_numbers(self):
        missing, missing_numbers, failure = _check_verification_text(
            [], [{"id": "o1", "page": 1, "text": "Value 42"}],
            "mock_native_extraction_text", "Value 4", [], "expected", {}, [],
            source_language="en",
        )
        self.assertEqual(failure.get("error"), "reconstruction_text_mismatch")
        self.assertTrue(failure.get("missing_numbers"))
        self.assertEqual(missing_numbers, [])

    def test_cpu_max_workers_parallelizes_page_extraction_and_vision_rendering(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "two_pages.pdf"
            doc = pymupdf.open()
            for idx in (1, 2):
                page = doc.new_page(width=595, height=842)
                page.insert_text((72, 72), f"Page {idx} value {idx * 10}.")
            pdf.write_bytes(doc.tobytes())
            doc.close()
            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "strict_source_lock": False,
                "cpu_max_workers": 2, "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda page: {"regions": [{
                    "id": f"p{page['page']}_b1", "kind": "paragraph",
                    "text": f"Page {page['page']} value {int(page['page']) * 10}.",
                    "bbox": [36, 36, 500, 100],
                }]},
            }
            res = PhaseOrchestrator(project, required_phases=["ingest"], config=cfg).run()
            self.assertEqual(res.status, "partial_complete", res.to_dict())
            ext = read_json(project / "project/artifacts/ingest/extracted.json")
            self.assertEqual([p["page"] for p in ext["pages"]], [1, 2])
            vis = read_json(project / "project/artifacts/ingest/vision.json")
            self.assertEqual([p["page"] for p in vis["pages"]], [1, 2])


    def test_born_digital_pages_skip_snapshot_rendering_unless_requested(self):
        def snapshot_files(project: Path) -> list[Path]:
            return sorted((project / "project/artifacts/ingest/snapshots").glob("*.png"))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pdf = tmp / "text.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 72), "Born digital text page 42.")
            pdf.write_bytes(doc.tobytes())
            doc.close()

            def configure(project: Path, **extra: object) -> dict[str, object]:
                cfg: dict[str, object] = {
                    "source_pdf": str(pdf),
                    "pdf_mode": "not_requested",
                    "mock_mode": True,
                    "strict_source_lock": False,
                    "tex_compiler": fake_tex_compiler,
                    "vision_caller": lambda page_payload: {"regions": []},
                }
                cfg.update(extra)
                return cfg

            fast_project = tmp / "fast"
            res = PhaseOrchestrator(
                fast_project, required_phases=["ingest"], config=configure(fast_project),
            ).run()
            self.assertEqual(res.status, "partial_complete", res.to_dict())
            vision = read_json(fast_project / "project/artifacts/ingest/vision.json")
            self.assertTrue(all(page.get("snapshot") is None for page in vision["pages"]))
            self.assertEqual(snapshot_files(fast_project), [])

            forced_project = tmp / "forced"
            res_forced = PhaseOrchestrator(
                forced_project, required_phases=["ingest"],
                config=configure(forced_project, always_render_snapshots=True),
            ).run()
            self.assertEqual(res_forced.status, "partial_complete", res_forced.to_dict())
            vision_forced = read_json(forced_project / "project/artifacts/ingest/vision.json")
            self.assertTrue(all(page.get("snapshot") for page in vision_forced["pages"]))
            self.assertTrue(snapshot_files(forced_project))


    def test_p4_uses_source_font_size_and_bold_metadata(self):
        model = {"pages": [{"page": 1, "width": 595, "height": 842, "objects": [{
            "id": "p1_b1", "kind": "paragraph", "text": "Abstract", "bbox": [285, 71, 341, 87],
            "font_names": ["TimesNewRomanPS-BoldMT"], "font_sizes": [14.04],
        }]}], "assets": []}
        with tempfile.TemporaryDirectory() as td:
            tex, _ = render_latex(model, out_dir=Path(td))
            self.assertIn("\\fontsize{14.04bp}", tex)
            self.assertIn("\\bfseries Abstract", tex)

    def test_p4_preserves_source_narrow_font_family(self):
        model = {"pages": [{"page": 1, "width": 595, "height": 842, "objects": [{
            "id": "p1_b1", "kind": "paragraph", "text": "Title", "bbox": [100, 100, 200, 115],
            "primary_font_name": "ArialNarrow-Bold", "primary_font_size": 14.04,
            "font_names": ["ArialNarrow-Bold"], "font_sizes": [14.04],
        }]}], "assets": []}
        with tempfile.TemporaryDirectory() as td:
            tex, _ = render_latex(model, out_dir=Path(td))
            self.assertIn("\\newfontfamily\\sourcenarrow{Liberation Sans Narrow}", tex)
            self.assertIn("\\ifdefined\\sourcenarrow", tex)
            self.assertIn("\\fontsize{14.04bp}", tex)

    def test_ingestion_ocr_qa_runs_in_parallel(self):
        from ingest.validator import evaluate_reconstruction as p4_qa_evaluate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            project = root / "proj"
            project.mkdir()
            tex_path = root / "document.tex"
            pdf_path = root / "document.pdf"
            doc = pymupdf.open()
            for idx in (1, 2):
                page = doc.new_page(width=595, height=842)
                page.insert_text((72, 72), f"Page {idx} value {idx * 10}")
            doc.save(pdf_path)
            doc.close()
            tex_path.write_text(
                "% PAGE 1\n% OBJ p1_b1\nPage 1 value 10\n\\clearpage\n% PAGE 2\n% OBJ p2_b1\nPage 2 value 20\n",
                encoding="utf-8",
            )
            barrier = threading.Barrier(2, timeout=5.0)

            def parallel_ocr(payload):
                barrier.wait()
                pno = int(payload["page"])
                return {"regions": [{"text": f"Page {pno} value {pno * 10}"}]}

            res = {
                "passed": True,
                "project": project,
                "tex_path": tex_path,
                "pdf_path": pdf_path,
                "model": {
                    "pages": [
                        {"page": 1, "width": 595, "height": 842,
                         "objects": [{"id": "p1_b1", "kind": "paragraph", "text": "Page 1 value 10", "bbox": [36, 36, 300, 100]}]},
                        {"page": 2, "width": 595, "height": 842,
                         "objects": [{"id": "p2_b1", "kind": "paragraph", "text": "Page 2 value 20", "bbox": [36, 36, 300, 100]}]},
                    ]
                },
            }
            report = p4_qa_evaluate(
                res,
                {
                    "run_id": "r-p4-ocr-parallel",
                    "provider_max_workers": 2,
                    "cpu_max_workers": 2,
                    "reconstruction_ocr_caller": parallel_ocr,
                },
            )
            self.assertTrue(report["passed"], report)

    def test_ingest_streams_verification_before_all_primary_calls_finish(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "two_pages.pdf"
            doc = pymupdf.open()
            for idx in (1, 2):
                page = doc.new_page(width=595, height=842)
                page.draw_rect(pymupdf.Rect(36, 36, 500, 100), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
            pdf.write_bytes(doc.tobytes())
            doc.close()

            p1_verify_started = threading.Event()
            p2_primary_entered = threading.Event()

            def primary_vision(page):
                pno = int(page["page"])
                if pno == 2:
                    p2_primary_entered.set()
                    assert p1_verify_started.wait(timeout=3.0), "page 1 verify did not overlap page 2 primary"
                return {
                    "regions": [
                        {"id": f"p{pno}_b1", "kind": "paragraph", "text": f"Scanned text {pno}", "bbox": [36, 36, 500, 100]}
                    ]
                }

            def verify_vision(page):
                pno = int(page["page"])
                if pno == 1:
                    assert p2_primary_entered.wait(timeout=3.0)
                    p1_verify_started.set()
                return {
                    "regions": [
                        {"id": f"p{pno}_b1", "kind": "paragraph", "text": f"Scanned text {pno}", "bbox": [36, 36, 500, 100]}
                    ]
                }

            cfg = {
                "source_pdf": str(pdf),
                "pdf_mode": "not_requested",
                "mock_mode": True,
                "strict_source_lock": False,
                "provider_max_workers": 4,
                "vision_caller": primary_vision,
                "vision_verifier": verify_vision,
            }
            res = PhaseOrchestrator(project, required_phases=["ingest"], config=cfg).run()
            self.assertEqual(res.status, "partial_complete", res.to_dict())
            vis = read_json(project / "project/artifacts/ingest/vision.json")
            self.assertEqual([p["page"] for p in vis["pages"]], [1, 2])

    def test_ingest_skips_raw_tex_math_for_vector_fallback_equations(self) -> None:
        from ingest.verify_implementation import _math_verification

        objects = [
            {"id": "p1_eq1", "kind": "equation", "text": "Fraction $\\frac{a}{b} = c$"},
        ]
        tex = "% PAGE 1\n% OBJ p1_eq1\n\\includegraphics{assets/p1_eq1_vector.pdf}\n"
        eq_ids, missing_math = _math_verification(tex, objects)
        self.assertEqual(eq_ids, {"p1_eq1"})
        self.assertEqual(missing_math, [])

    def test_rotated_and_cropped_pdf_coordinates_consistent_across_p1_p2_p3(self) -> None:
        from core.page_strategy import analyze_page
        from ingest.extract_ingest import ingest_pdf
        from ingest.extract_native import extract_native
        from ingest.vision_implementation import run_vision
        from ingest.document_implementation import build_document

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf = root / "rot_crop.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=600, height=800)
            page.set_cropbox(pymupdf.Rect(50, 80, 550, 720))
            page.set_rotation(90)
            page.insert_text((100, 150), "Rotated cropped text 42.")
            doc.save(str(pdf))
            doc.close()

            with pymupdf.open(str(pdf)) as opened:
                p = opened[0]
                strategy = analyze_page(p)
                self.assertTrue(strategy["has_text_layer"])
                expected_w = round(float(p.rect.width), 3)
                expected_h = round(float(p.rect.height), 3)

            project = root / "proj"
            p1_out = project / "project/artifacts/ingest"
            p2_out = p1_out
            p3_out = p1_out
            p1_out.mkdir(parents=True)

            ingest_res = ingest_pdf(project, p1_out, pdf, {})
            extract_res = extract_native(project, p1_out, {}, p1_dir=p1_out)
            r1 = {
                "passed": bool(ingest_res.get("passed") and extract_res.get("passed")),
                "ingest": ingest_res, "extract": extract_res, "doc": extract_res.get("doc", {}),
            }
            self.assertTrue(r1["passed"], r1)
            self.assertEqual(r1["doc"]["pages"][0]["width"], expected_w)
            self.assertEqual(r1["doc"]["pages"][0]["height"], expected_h)

            r2 = run_vision(project, p2_out, {"mock_mode": True})
            self.assertTrue(r2["passed"], r2)
            regions = r2["doc"]["pages"][0]["regions"]
            self.assertEqual(len(regions), 1)
            bx0, by0, bx1, by1 = regions[0]["bbox"]
            self.assertGreaterEqual(bx0, 0.0)
            self.assertGreaterEqual(by0, 0.0)
            self.assertLessEqual(bx1, expected_w)
            self.assertLessEqual(by1, expected_h)

            r3 = build_document(project, p3_out, {})
            self.assertTrue(r3["passed"], r3)
            self.assertEqual(r3["reconciled_doc"]["unresolved"], [])

    def test_scanned_pdf_skips_strict_source_lock_and_extracts_text_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf = root / "scanned.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.draw_rect(pymupdf.Rect(36, 36, 500, 100), color=(0, 0, 0), fill=(0.7, 0.7, 0.7))
            pdf.write_bytes(doc.tobytes())
            doc.close()

            def scanned_vision(_page):
                return {
                    "regions": [{
                        "id": "p1_b1", "kind": "paragraph",
                        "text": "Scanned text 1.", "bbox": [36, 36, 500, 100],
                    }]
                }

            project = root / "proj"
            cfg = {
                "source_document": str(pdf),
                "source_format": "pdf",
                "strict_source_lock": True,
                "pdf_mode": "not_requested",
                "mock_mode": True,
                "provider_max_workers": 2,
                "vision_caller": scanned_vision,
            }
            progress_events: list[str] = []
            res = PhaseOrchestrator(
                project, required_phases=("ingest",), config=cfg,
                progress_callback=progress_events.append,
            ).run()
            self.assertTrue(res.passed, res.to_dict())
            self.assertIsNone(res.failed_phase)
            progress_text = "\n".join(progress_events)
            self.assertIn("ingest: Inspecting source PDF", progress_text)
            self.assertIn("ingest: Scanned PDF detected", progress_text)
            self.assertIn("ingest: vision: page 1/1 processed", progress_text)
            self.assertIn("ingest: passed", progress_text)

            p1_dir = project / "project/artifacts/ingest"
            lock = read_json(p1_dir / "source_lock.json")
            self.assertEqual(lock["verification_method"], "scanned_text_only")
            manifest = read_json(p1_dir / "manifest.json")
            self.assertFalse(manifest["detail"]["strict"])
            self.assertTrue(manifest["detail"]["scanned_pdf"])
            self.assertFalse((p1_dir / "document.tex").exists())
            self.assertFalse((p1_dir / "document.pdf").exists())
            model = read_json(p1_dir / "document_model.json")
            self.assertEqual(model["pages"][0]["objects"][0]["text"], "Scanned text 1.")

    def test_math_fragment_classification_keeps_author_and_prose_paragraphs(self) -> None:
        from ingest.extract_native import _is_math_fragment_block

        self.assertTrue(_is_math_fragment_block({
            "kind": "paragraph", "text": "ezi/T\nP", "math_candidate": True,
            "math_span_ratio": 1.0, "primary_font_name": "CMMI7",
            "math_fonts": ["CMEX10", "CMMI7", "CMSY10"],
        }))
        self.assertFalse(_is_math_fragment_block({
            "kind": "paragraph", "text": "Geoffrey Hinton∗†", "math_candidate": True,
            "math_span_ratio": 0.5, "primary_font_name": "Times-Bold",
            "math_fonts": ["CMSY7"],
        }))
        self.assertFalse(_is_math_fragment_block({
            "kind": "paragraph", "text": "Neural networks typically produce class probabilities.",
            "math_candidate": True, "math_span_ratio": 0.55,
            "primary_font_name": "Times-Roman", "math_fonts": ["CMMI10", "CMSY10"],
        }))
