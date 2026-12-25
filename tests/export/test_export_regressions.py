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
    def test_swapped_numbers_fail_contextual_pdf_check(self):
        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "swapped.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=600, height=800)
            page.insert_text((50, 80), "Value 42")
            page.insert_text((50, 180), "Value 41")
            doc.save(pdf_path)
            doc.close()
            objects = [
                {"id": "o1", "kind": "paragraph", "bbox": [50, 50, 300, 100],
                 "text": "Value 41", "target_text": "Value 41"},
                {"id": "o2", "kind": "paragraph", "bbox": [50, 150, 300, 200],
                 "text": "Value 42", "target_text": "Value 42"},
            ]
            result = _verify_pdf(pdf_path, objects, {"pages": [{"objects": objects}]})
            self.assertFalse(result["verified"])
            self.assertEqual(result["error"], "target_pdf_number_mismatch")
            self.assertTrue(result["number_context_mismatches"])

    def test_semantic_evaluator_rejection_not_lost_with_minor_issue(self):
        segments = [{"segment_id": "s1", "source_text": "The sample contains copper.",
                     "target_text": "A minta vasat tartalmaz."}]
        result = evaluate_semantic_qa(
            segments, source_language="en", target_language="hu",
            config={
                "semantic_evaluator": lambda seg: {"passed": False,
                                                   "issues": [{"severity": "minor"}]},
                "semantic_evaluate_all": True,
            },
        )
        self.assertFalse(result["passed"])
        self.assertIn("semantic_evaluator_failed", {i["code"] for i in result["issues"]})

    def test_semantic_evaluator_rejects_nonpassing_status_and_nan_subscore(self):
        segments = [{"segment_id": "s1", "source_text": "The sample contains copper.",
                     "target_text": "A minta vasat tartalmaz."}]
        for evaluator in (
            lambda seg: {"status": "needs_review", "score": 1.0},
            lambda seg: {"adequacy": 1.0, "completeness": float("nan")},
        ):
            result = evaluate_semantic_qa(
                segments, source_language="en", target_language="hu",
                config={"semantic_evaluator": evaluator, "semantic_evaluate_all": True},
            )
            self.assertFalse(result["passed"])
            self.assertTrue({"semantic_evaluator_failed", "semantic_evaluator_invalid"}
                            & {i["code"] for i in result["issues"]})

    def test_partial_resume_rejects_stale_branch_even_after_ancestor_rerun(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "s.pdf"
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
            changed = {**base, "min_readable_font_size": 5.0,
                       "proofreader": lambda seg: seg["target_text"]}
            resumed = PhaseOrchestrator(
                project, required_phases=["export"],
                config=changed, resume=True,
            ).run()
            self.assertEqual(resumed.status, "validation_failed")
            self.assertEqual(resumed.failed_phase, "export")
            self.assertIn("stale_upstream_artifacts",
                          {i.get("code") for i in resumed.records[-1].issues})

    def test_document_register_mixing_is_reported_by_quality_qa(self):
        segments = [
            {"segment_id": "s1", "source_text": "Look at this.", "target_text": "Nézd meg ezt."},
            {"segment_id": "s2", "source_text": "Look at this.", "target_text": "Nézze meg ezt."},
        ]
        issues = quality_qa_issues(segments, {}, source_language="en", target_language="hu")
        self.assertIn("LING_REGISTER_DOC_MIXED", {i["code"] for i in issues})

    def test_table_cells_are_translated_in_one_bounded_batch(self):
        from unittest.mock import patch
        from translate.translation_implementation import _dispatch_unified_queue

        table_pending = [
            (0, {"segment_id": "t1", "source_text": "A B", "target_text": "A B"},
             [["A", "B"], ["C", "D"]]),
        ]
        targets = [None]
        translator = lambda seg, glossary: "HU:" + seg["source_text"]
        with patch("translate.translation_implementation.run_bounded", return_value=["HU:A", "HU:B", "HU:C", "HU:D"]) as bounded:
            result, _cell_jobs = _dispatch_unified_queue(
                [], table_pending, targets, translator, {}, Path("."),
                {"provider_max_workers": 4}, "hu",
            )
        self.assertEqual(bounded.call_count, 1)
        self.assertEqual(len(bounded.call_args.args[1]), 4)
        self.assertEqual(result[0]["rows"], [["HU:A", "HU:B"], ["HU:C", "HU:D"]])

    def test_markdown_validator_accepts_duplicate_heading_slugs(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "target.md"
            path.write_text(
                "# Title\n\n## Contents\n\n- [Results](#results)\n- [Results](#results-2)\n\n"
                "## Results\n\nx\n\n## Results\n\ny\n",
                encoding="utf-8",
            )
            issues = _validate_markdown(path, "target_text", [], None)
            self.assertEqual([i for i in issues if i.get("code") == "broken_toc_anchor"], [])

    def test_tex_fallback_keeps_multiply_symbol(self):
        self.assertIn("\\newunicodechar{×}", TEX_UNICODE_FALLBACK_PREAMBLE)

    def test_layout_overflow_is_explicit(self):
        page = {
            "page": 1, "width": 500, "height": 700,
            "objects": [
                {"id": "f1", "kind": "figure", "text": "", "target_text": "",
                 "bbox": [0, 0, 500, 700], "figure": {"asset_path": "a.png", "bbox": [0, 0, 500, 700]}},
                {"id": "o1", "kind": "paragraph", "text": "Hello", "target_text": "Hello",
                 "bbox": [20, 20, 480, 100]},
            ],
        }
        with self.assertRaises(LayoutOverflowError) as caught:
            _layout_reflow_entries(page, None, None)
        self.assertIn("o1", caught.exception.item_ids)
        doc = {"stats": {"page_count": 0, "object_count": 0}, "pages": []}
        report = build_validate({
            "doc": doc, "pdf_mode": "required", "pdf_status": "failed",
            "layout_overflows": [{"page": 1, "ids": ["o1"]}],
        })
        self.assertIn("layout_flow_overflow", {i["code"] for i in report["issues"]})

    def test_publication_toc_anchor_uses_heading_text_and_dedups(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "target.md"
            path.write_text(
                "# Title\n\n## Contents\n\n- [Results](#results)\n- [Results](#results-2)\n\n"
                "## Results\n\na\n\n## Results\n\nb\n",
                encoding="utf-8",
            )
            issues = _check_deliverable("target.md", path)
            self.assertNotIn("broken_toc_anchor", {i["code"] for i in issues})

    def test_build_qa_rejects_published_pdf_tofu(self):
        doc = {"stats": {"page_count": 1, "object_count": 0}, "pages": [{"page": 1, "objects": []}]}
        result = build_qa_evaluate({
            "doc": doc, "pdf_mode": "required", "pdf_status": "published",
            "pdf_verification": {"verified": True, "tofu": True},
        })
        self.assertFalse(result["passed"])
        self.assertIn("published_pdf_missing_glyph", {i["code"] for i in result["issues"]})

    def test_pdf_verification_rejects_math_symbol_and_repeat_loss(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_exp = root / "exponent.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=400, height=400)
            page.insert_text((30, 50), "Value 10³")
            doc.save(bad_exp)
            doc.close()
            objects = [{"id": "o1", "kind": "paragraph", "bbox": [20, 20, 380, 100],
                        "text": "Value 10⁻³", "target_text": "Value 10⁻³"}]
            result = _verify_pdf(bad_exp, objects, {
                "pages": [{"objects": objects}], "target_language": "hu",
            })
            self.assertFalse(result["verified"])
            self.assertTrue(result["symbol_mismatches"])

            repeated_pdf = root / "repeat.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=400, height=400)
            page.insert_text((30, 50), "Value 42")
            doc.save(repeated_pdf)
            doc.close()
            repeated = [
                {"id": "o1", "kind": "paragraph", "bbox": [20, 20, 380, 60],
                 "text": "Value 42", "target_text": "Value 42"},
                {"id": "o2", "kind": "paragraph", "bbox": [20, 100, 380, 140],
                 "text": "Value 42", "target_text": "Value 42"},
            ]
            repeat_result = _verify_pdf(repeated_pdf, repeated, {
                "pages": [{"objects": repeated}], "target_language": "hu",
            })
            self.assertFalse(repeat_result["verified"])
            self.assertIn("o2", repeat_result["missing_text_ids"])

    def test_hungarian_decimal_corruption_fails_pdf_verification(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=400, height=400)
            page.insert_text((30, 50), "Value 1234")
            doc.save(bad)
            doc.close()
            objects = [{"id": "o1", "kind": "paragraph", "bbox": [20, 20, 380, 100],
                        "text": "Value 1,234", "target_text": "Value 1,234"}]
            result = _verify_pdf(bad, objects, {"pages": [{"objects": objects}], "target_language": "hu"})
            self.assertFalse(result["verified"])
            self.assertEqual(result["error"], "target_pdf_number_mismatch")
            good = Path(td) / "good.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=400, height=400)
            page.insert_text((30, 50), "Value 1,234")
            doc.save(good)
            doc.close()
            result_ok = _verify_pdf(good, objects, {"pages": [{"objects": objects}], "target_language": "hu"})
            self.assertTrue(result_ok["verified"], result_ok)

    def test_semantic_llm_adapter_preserves_explicit_rejection(self):
        def transport(payload):
            return {
                "choices": [{"message": {"content": '{"passed": false, "score": 0.99, "issues": []}'},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }
        evaluator = llm_semantic_evaluator_callable({
            "llm_provider": "openai", "llm_api": "chat", "llm_model": "m",
            "llm_transport": transport,
        })
        evaluated = evaluator({"source_text": "A", "target_text": "B"})
        self.assertIs(evaluated["passed"], False)
        result = evaluate_semantic_qa(
            [{"segment_id": "s1", "source_text": "The sample contains copper.",
              "target_text": "The sample contains copper."}],
            source_language="en", target_language="hu",
            config={"semantic_evaluator": evaluator, "semantic_evaluate_all": True},
        )
        self.assertFalse(result["passed"])
        self.assertIn("semantic_evaluator_failed", {i["code"] for i in result["issues"]})

    def test_hu_to_en_structural_validation_runs_and_checks_numbers(self):
        ok = quality_hard_issues(
            [{"segment_id": "s1", "source_text": "Az érték 42.", "target_text": "The value 42."}],
            {"source_language": "hu", "target_language": "en"},
        )
        self.assertEqual(ok, [])
        bad = quality_hard_issues(
            [{"segment_id": "s1", "source_text": "Az érték 42.", "target_text": "The value 43."}],
            {"source_language": "hu", "target_language": "en"},
        )
        self.assertIn("STRUCT_NUMBER_UNIT_MISMATCH", {i["code"] for i in bad})

    def test_evaluator_verdict_requires_boolean_and_passing_status(self):
        segments = [{"segment_id": "s1", "source_text": "The sample contains copper.",
                     "target_text": "A minta vasat tartalmaz."}]
        result = evaluate_semantic_qa(
            segments, source_language="en", target_language="hu",
            config={"semantic_evaluator": lambda seg: {"passed": "false", "score": 1.0},
                    "semantic_evaluate_all": True},
        )
        self.assertFalse(result["passed"])
        self.assertTrue({"semantic_evaluator_invalid", "semantic_evaluator_failed"}
                        & {i["code"] for i in result["issues"]})
        issues, passed = run_custom_evaluators(
            {"segments": segments},
            {"translation_qa": lambda doc: {"passed": True, "status": "needs_review"}},
            ("translation_qa",),
        )
        self.assertFalse(passed)
        self.assertTrue(issues)

    def test_parallel_wave_runs_p7_p8_concurrently_with_global_cap(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            lock = threading.Lock()
            active = 0
            max_seen = 0
            both_waves_entered = threading.Barrier(2, timeout=5.0)
            phases_seen: set[str] = set()

            def track(phase_tag: str, reply: str) -> str:
                nonlocal active, max_seen
                with lock:
                    active += 1
                    max_seen = max(max_seen, active)
                    first = phase_tag not in phases_seen
                    phases_seen.add(phase_tag)
                try:
                    if first:
                        both_waves_entered.wait()
                    time.sleep(0.05)
                    return reply
                finally:
                    with lock:
                        active -= 1

            regions = [
                {"id": "p1_b1", "kind": "paragraph", "text": "First value 11.", "bbox": [36, 36, 500, 80]},
                {"id": "p1_b2", "kind": "paragraph", "text": "Second value 22.", "bbox": [36, 90, 500, 130]},
                {
                    "id": "p1_f1", "kind": "figure", "text": "Figure 1", "bbox": [36, 150, 400, 400],
                    "labels": [
                        {"label_id": "p1_f1_l1", "text": "Label A 1", "bbox": [50, 170, 150, 200]},
                        {"label_id": "p1_f1_l2", "text": "Label B 2", "bbox": [50, 210, 150, 240]},
                    ],
                },
            ]
            translations = {
                "First value 11.": "Első érték 11.",
                "Second value 22.": "Második érték 22.",
                "Figure 1": "1. ábra",
            }
            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "provider_max_workers": 2, "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
                "translator": lambda seg, g: translations[seg["source_text"]],
                "figure_translator": lambda lbl, g: track("p7", f"HU {lbl['source_text']}"),
                "proofreader": lambda seg: track("p8", seg["target_text"]),
            }
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            self.assertEqual([r.phase for r in res.records], list(CONTRACT_PHASES))
            self.assertLessEqual(max_seen, 2)
            self.assertEqual(phases_seen, {"p7", "p8"})

    def test_p2_figure_failure_preserves_p1_commit_and_resumes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            regions = [
                {"id": "p1_b1", "kind": "paragraph", "text": "First value 11.", "bbox": [36, 36, 500, 80]},
                {
                    "id": "p1_f1", "kind": "figure", "text": "Figure 1", "bbox": [36, 150, 400, 400],
                    "labels": [{"label_id": "p1_f1_l1", "text": "Label A 1", "bbox": [50, 170, 150, 200]}],
                },
            ]
            fail_p7 = {"enabled": True}

            def figure_translator(lbl, g):
                if fail_p7["enabled"]:
                    raise RuntimeError("figure failure")
                return f"HU {lbl['source_text']}"

            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "provider_max_workers": 2, "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
                "translator": lambda seg, g: (
                    "1. ábra" if seg["source_text"] == "Figure 1"
                    else "Fordítás " + str(seg["source_text"])
                ),
                "figure_translator": figure_translator,
                "proofreader": lambda seg: seg["target_text"],
            }
            first = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(first.status, "validation_failed")
            self.assertEqual(first.failed_phase, "translate")
            self.assertTrue((project / "project/artifacts/ingest/manifest.json").is_file())
            self.assertFalse((project / "project/artifacts/translate/manifest.json").exists())
            fail_p7["enabled"] = False
            second = PhaseOrchestrator(project, config=cfg, resume=True).run()
            self.assertEqual(second.status, "complete", second.to_dict())
            records = {r.phase: r for r in second.records}
            self.assertTrue(records["ingest"].skipped)
            self.assertFalse(records["translate"].skipped)
            self.assertFalse(records["export"].skipped)

    def test_caption_anchor_collection_ignores_missing_or_malformed_bbox(self):
        for bad_bbox in (None, [1, 2], "bad", [1, 2, 3, "x"]):
            objects = [{
                "id": "o1", "kind": "paragraph", "text": "Figure 1 caption",
                "target_text": "1. ábra felirat", "bbox": bad_bbox,
            }]
            anchors, caption_objects = _collect_fixed_anchors(
                objects, {"page": 1}, 600.0, 800.0,
                {"1": [[10.0, 20.0, 100.0, 40.0]]}, {"1": "Figure 1 caption"},
            )
            self.assertEqual(anchors, [])
            self.assertEqual(caption_objects, set())

    def test_render_target_latex_sets_page_size_per_page(self):
        doc = {"pages": [
            {"page": 1, "width": 600.0, "height": 800.0, "objects": []},
            {"page": 2, "width": 800.0, "height": 600.0, "objects": []},
        ]}
        tex = render_target_latex(doc)
        self.assertIn("\\pdfpagewidth=800.00bp\\pdfpageheight=600.00bp", tex)

    def test_figure_refs_count_non_png_raster_formats(self):
        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "target.pdf"
            asset = Path(td) / "figure.webp"
            asset.write_bytes(b"img")
            pages = [{"objects": [{"id": "f1", "figure": {"asset_path": "figure.webp"}}]}]
            self.assertEqual(_check_figure_refs(pdf_path, pages, [1]), [])
            self.assertIn("page:1", _check_figure_refs(pdf_path, pages, [0]))

    def test_p9_compiler_falls_back_to_tex_compiler(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            regions = [{"id": "p1_b1", "kind": "paragraph", "text": "Original value 42",
                        "bbox": [36, 36, 500, 100]}]
            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "required", "mock_mode": True,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda page: {"regions": [dict(r) for r in regions]},
            }
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            self.assertTrue((project / "project/artifacts/export/target.pdf").is_file())
            self.assertIn("tex_compiler", PHASE_CONFIG_KEYS["export"])

    def test_p9_disk_preflight_failure_leaves_tex_path_unset(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with patch("export.assembler.ensure_disk_capacity", side_effect=InsufficientDiskSpaceError("disk full")):
                result = _compile_target_pdf(tmp, tmp / "out", {"pdf_mode": "required"}, [], [], {"lock_id": "x"}, [])
            self.assertIsNone(result["tex_path"])
            self.assertEqual(result["pdf_status"], "failed")
            self.assertFalse((tmp / "out" / "target.tex").exists())

    def test_quality_qa_reports_minor_linguistic_style_issues(self):
        issues = quality_qa_issues(
            [{"segment_id": "s1", "source_text": "This is really good.", "target_text": "Ez tényleg jó."}],
            {"source_language": "en", "target_language": "hu"},
        )
        self.assertIn("LING_STYLE_COLLOQUIAL", {i["code"] for i in issues})

    def test_p6_unified_queue_batches_prose_and_table_cells_together(self):
        from translate.translation_implementation import _translate_unified_and_repair

        pending = [(0, {"segment_id": "s1", "source_text": "Intro text", "target_text": ""})]
        table_pending = [
            (1, {"segment_id": "t1", "source_text": "A B", "target_text": ""}, [["A", "B"], ["C", "D"]]),
        ]
        targets: list[str | None] = [None, None]
        translator = lambda seg, glossary: "HU:" + seg["source_text"]
        with patch(
            "translate.translation_implementation.run_bounded",
            return_value=["HU:Intro text", "HU:A", "HU:B", "HU:C", "HU:D"],
        ) as bounded:
            table_targets = _translate_unified_and_repair(
                pending, table_pending, targets, translator, {}, Path("."),
                {"provider_max_workers": 4, "max_repair_attempts": 0}, "en", "hu", {},
            )
        self.assertEqual(bounded.call_count, 1)
        self.assertEqual(len(bounded.call_args.args[1]), 5)
        self.assertEqual(targets[0], "HU:Intro text")
        self.assertEqual(table_targets[1]["rows"], [["HU:A", "HU:B"], ["HU:C", "HU:D"]])

    def test_semantic_qa_parallelizes_judge_and_backtranslation(self):
        segments = [
            {
                "segment_id": f"s{idx}",
                "source_text": f"The neural network trains on cluster {idx} efficiently.",
                "target_text": f"A neurális hálózat hatékonyan tanul a {idx}. fürtön.",
            }
            for idx in (1, 2)
        ]
        # 2 judge calls + 2 reverse-translation calls must enter concurrently
        concurrent_barrier = threading.Barrier(4, timeout=5.0)

        def parallel_judge(seg):
            concurrent_barrier.wait()
            return {"score": 0.95, "issues": []}

        def parallel_reverse(tgt, src_l, tgt_l):
            concurrent_barrier.wait()
            idx = "1" if "1." in tgt else "2"
            return f"The neural network trains on cluster {idx} efficiently."

        with tempfile.TemporaryDirectory() as td:
            result = evaluate_semantic_qa(
                segments,
                source_language="en",
                target_language="hu",
                config={
                    "run_id": "r-sem-parallel",
                    "provider_max_workers": 4,
                    "semantic_evaluate_all": True,
                    "reverse_translate_all": True,
                    "semantic_evaluator": parallel_judge,
                    "reverse_translator": parallel_reverse,
                },
                project=td,
                phase="translate",
            )
        self.assertTrue(result["passed"], result)
        self.assertEqual([item["id"] for item in result["semantic_checked"]], ["s1", "s2"])
        self.assertEqual([item["id"] for item in result["reverse_checked"]], ["s1", "s2"])

    def test_cpu_max_workers_parallelizes_p7_figure_rendering_and_p9_reflow_verify(self):
        from translate.figure_implementation import translate_images

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            project = root / "proj"
            p5_dir = project / "project/artifacts/ingest"
            p6_dir = project / "project/artifacts/translate"
            p1_dir = p5_dir
            (p5_dir / "locked").mkdir(parents=True)
            p6_dir.mkdir(parents=True)
            (p5_dir / "source_lock.json").write_text(json.dumps({"lock_id": "L1"}), encoding="utf-8")
            (p5_dir / "locked/document_model.json").write_text(json.dumps({
                "page_count": 2,
                "pages": [
                    {"page": 1, "width": 500, "height": 700, "assets": [], "objects": [{
                        "id": "p1_f1", "kind": "figure", "text": "Fig 1", "bbox": [30, 30, 300, 300],
                        "labels": [{"label_id": "p1_f1_l1", "text": "Alpha", "bbox": [40, 40, 150, 80]}],
                    }]},
                    {"page": 2, "width": 500, "height": 700, "assets": [], "objects": [{
                        "id": "p2_f1", "kind": "figure", "text": "Fig 2", "bbox": [30, 30, 300, 300],
                        "labels": [{"label_id": "p2_f1_l1", "text": "Beta", "bbox": [40, 40, 150, 80]}],
                    }]},
                ],
            }), encoding="utf-8")
            (p6_dir / "context.json").write_text(json.dumps({"glossary": {}}), encoding="utf-8")
            out_dir = project / "staging"
            out_dir.mkdir()
            res = translate_images(
                project, out_dir,
                {"mock_mode": True, "cpu_max_workers": 2},
            )
            self.assertTrue(res["passed"])
            self.assertEqual([k for k, _ in res["asset_paths"]], ["figure_asset_p1_f1", "figure_asset_p2_f1"])

            doc = {
                "pages": [
                    {"page": 1, "width": 595, "height": 842, "objects": [
                        {"id": "p1_b1", "kind": "paragraph", "text": "One 1", "target_text": "Egy 1", "bbox": [36, 36, 500, 100]},
                    ]},
                    {"page": 2, "width": 595, "height": 842, "objects": [
                        {"id": "p2_b1", "kind": "paragraph", "text": "Two 2", "target_text": "Kettő 2", "bbox": [36, 36, 500, 100]},
                    ]},
                ],
                "target_language": "hu",
            }
            tex = render_target_latex(doc, cpu_workers=2)
            self.assertLess(tex.index("% PAGE 1"), tex.index("% PAGE 2"))

            pdf_path = root / "two_pages.pdf"
            pdf = pymupdf.open()
            for idx, txt in ((1, "Egy 1"), (2, "Kettő 2")):
                page = pdf.new_page(width=595, height=842)
                page.insert_text((72, 72), txt, fontname="dejavu",
                                 fontfile="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
            pdf.save(pdf_path)
            pdf.close()
            verified = _verify_pdf(pdf_path, [o for p in doc["pages"] for o in p["objects"]], doc, cpu_workers=2)
            self.assertTrue(verified["verified"], verified)

    def test_quality_adapter_parallel_chunks_match_serial_results(self):
        segments = [
            {"segment_id": f"s{i}", "source_text": f"The learning rate is {i}.", "target_text": f"A tanulási sebesség {i}."}
            if i == 3
            else {"segment_id": f"s{i}", "source_text": f"Value {i} is shown.", "target_text": f"Az érték {i} látható."}
            for i in range(1, 13)
        ]
        segments[0] = {"segment_id": "s1", "source_text": "Look at this.", "target_text": "Nézd meg ezt."}
        segments[9] = {"segment_id": "s10", "source_text": "Look at this.", "target_text": "Nézze meg ezt."}

        serial_hard = quality_hard_issues(segments, {"cpu_max_workers": 1})
        parallel_hard = quality_hard_issues(segments, {"cpu_max_workers": 4})
        self.assertEqual(parallel_hard, serial_hard)

        serial_qa = quality_qa_issues(segments, {"cpu_max_workers": 1})
        parallel_qa = quality_qa_issues(segments, {"cpu_max_workers": 4})
        self.assertEqual(parallel_qa, serial_qa)

    def test_p9_markdown_export_parallelizes_assets_and_renders(self):
        from export.markdown_export import export_markdown

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target_dir = root / "target"
            assets_src = target_dir / "assets"
            assets_src.mkdir(parents=True)
            (assets_src / "001_fig1.png").write_bytes(b"\x89PNG\r\n\x1a\nfig1")
            (assets_src / "002_fig2.png").write_bytes(b"\x89PNG\r\n\x1a\nfig2")
            (target_dir / "target_document.json").write_text(json.dumps({
                "pages": [
                    {
                        "page": 1,
                        "objects": [
                            {"id": "p1_h1", "kind": "heading", "text": "Intro", "target_text": "Bevezetés"},
                            {"id": "p1_f1", "kind": "figure", "text": "Fig 1", "target_text": "1. ábra",
                             "figure": {"asset_path": "assets/001_fig1.png"}},
                        ],
                    },
                    {
                        "page": 2,
                        "objects": [
                            {"id": "p2_f1", "kind": "figure", "text": "Fig 2", "target_text": "2. ábra",
                             "figure": {"asset_path": "assets/002_fig2.png"}},
                        ],
                    },
                ],
            }), encoding="utf-8")

            out_dir = root / "out"
            res = export_markdown(root, out_dir, {"cpu_max_workers": 2}, target_dir=target_dir)
            self.assertEqual(res["figure_refs"], ["images/001_fig1.png", "images/002_fig2.png"])
            self.assertEqual([k for k, _ in res["asset_paths"]], ["image_001_fig1", "image_002_fig2"])
            self.assertTrue((out_dir / "images/001_fig1.png").is_file())
            self.assertTrue((out_dir / "images/002_fig2.png").is_file())
            self.assertIn("![1. ábra](images/001_fig1.png)", res["target_md"].read_text(encoding="utf-8"))
            self.assertIn("![Fig 2](images/002_fig2.png)", res["source_md"].read_text(encoding="utf-8"))

    def test_p6_selectively_escalates_only_flagged_sentences_to_strong_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            project = root / "proj"
            project.mkdir()
            pdf = root / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            regions = [
                {"id": "p1_b1", "kind": "paragraph",
                 "text": "The error increases as the temperature rises.", "bbox": [36, 36, 500, 80]},
                {"id": "p1_b2", "kind": "paragraph",
                 "text": "Models are trained on data.", "bbox": [36, 90, 500, 130]},
            ]
            strong_calls = []

            def weak(seg, glossary=None):
                if "error" in seg["source_text"]:
                    return {"text": "A hiba csökken, ahogy a hőmérséklet emelkedik.", "usage": {}}
                return {"text": "A modelleket adatokon tanítják.", "usage": {}}

            def strong(seg, glossary=None):
                strong_calls.append(seg)
                return {"text": "A hiba növekszik, ahogy a hőmérséklet emelkedik.", "usage": {}}

            def judge(seg):
                target = str(seg.get("target_text") or "")
                if "error" in str(seg.get("source_text") or ""):
                    if "növekszik" not in target:
                        return {"passed": True, "score": 0.2, "issues": [
                            {"category": "polarity", "severity": "major", "message": "wrong direction"},
                        ]}
                    return {"passed": True, "score": 0.95, "issues": []}
                return {"passed": True, "score": 0.95, "issues": []}

            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": regions},
                "verification_vision_caller": lambda p: {"regions": regions},
                "translator": weak, "escalation_translator": strong,
                "semantic_evaluator": judge, "semantic_evaluate_all": True,
                "max_repair_attempts": 0,
            }
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            self.assertEqual(len(strong_calls), 1)
            self.assertEqual(strong_calls[0]["source_text"], "The error increases as the temperature rises.")
            self.assertIn("semantic_evaluator_issue",
                          {i.get("code") for i in strong_calls[0].get("validation_issues", [])})
            doc = read_json(project / "project/artifacts/translate/translation.json")
            by_id = {s["segment_id"]: s["target_text"] for s in doc["segments"]}
            self.assertEqual(by_id["p1_b1"], "A hiba növekszik, ahogy a hőmérséklet emelkedik.")
            self.assertEqual(by_id["p1_b2"], "A modelleket adatokon tanítják.")
            self.assertFalse((project / "project/review/translate_human_review.tsv").exists())

    def test_p6_writes_per_sentence_human_review_queue_and_accepts_review_tsv(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            project = root / "proj"
            project.mkdir()
            pdf = root / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            regions = [{"id": "p1_b1", "kind": "paragraph",
                        "text": "The error increases as the temperature rises.", "bbox": [36, 36, 500, 100]}]

            def weak(seg, glossary=None):
                return {"text": "A hiba csökken, ahogy a hőmérséklet emelkedik.", "usage": {}}

            def judge(seg):
                target = str(seg.get("target_text") or "")
                if "növekszik" in target:
                    return {"passed": True, "score": 0.95, "issues": []}
                return {"passed": True, "score": 0.2, "issues": [
                    {"category": "polarity", "severity": "major", "message": "wrong direction"},
                ]}

            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": regions},
                "verification_vision_caller": lambda p: {"regions": regions},
                "translator": weak, "semantic_evaluator": judge, "semantic_evaluate_all": True,
                "max_repair_attempts": 0,
            }
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.failed_phase, "translate")
            review_path = project / "project/review/translate_human_review.tsv"
            self.assertTrue(review_path.is_file())
            rows = [line.split("\t") for line in review_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0][0], "alignment_id")
            self.assertEqual(rows[1][0], "p1_b1:s1")
            self.assertEqual(rows[1][7], "needs_review")
            self.assertIn("semantic_evaluator_issue", rows[1][8])
            self.assertEqual(rows[1][9], "")

            # Human fills the proposed sentence and feeds the reviewed TSV back in.
            rows[1][9] = "A hiba növekszik, ahogy a hőmérséklet emelkedik."
            review_path.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
            res2 = PhaseOrchestrator(
                project,
                config={**cfg, "review_tsv_path": str(review_path)}, resume=True,
            ).run()
            self.assertEqual(res2.status, "complete", res2.to_dict())
            doc = read_json(project / "project/artifacts/translate/translation.json")
            self.assertEqual(doc["segments"][0]["target_text"],
                             "A hiba növekszik, ahogy a hőmérséklet emelkedik.")

    def test_p2_figures_and_proofread_run_concurrently(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)

            overlap_barrier = threading.Barrier(2, timeout=5.0)
            regions = [
                {"id": "p1_b1", "kind": "paragraph", "text": "Original value 42.", "bbox": [36, 36, 500, 80]},
                {
                    "id": "p1_f1", "kind": "figure", "text": "Figure 1", "bbox": [36, 120, 400, 360],
                    "labels": [{"label_id": "p1_f1_l1", "text": "Input 10", "bbox": [50, 140, 160, 170]}],
                },
            ]

            first_call = {"proof": True, "figure": True}
            first_lock = threading.Lock()

            def crossed(kind, value):
                with first_lock:
                    should_wait = first_call[kind]
                    first_call[kind] = False
                if should_wait:
                    overlap_barrier.wait()
                return value

            cfg = {
                "source_pdf": str(pdf),
                "pdf_mode": "not_requested",
                "mock_mode": True,
                "provider_max_workers": 2,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
                "translator": lambda seg, g: (
                    "1. ábra" if seg["source_text"] == "Figure 1" else "Eredeti érték 42."
                ),
                "proofreader": lambda seg: crossed("proof", seg["target_text"]),
                "figure_translator": lambda lbl, g: crossed("figure", f"HU {lbl['source_text']}"),
                "figure_verification_caller": lambda payload: {
                    "regions": [{"text": " ".join(payload.get("labels") or [])}]
                },
            }
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            self.assertEqual([r.phase for r in res.records], list(CONTRACT_PHASES))

    def test_full_3stage_concurrency_and_global_semaphore_cap(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)

            lock = threading.Lock()
            active = 0
            max_seen = 0
            # Figure translation and proofreading are concurrent branches inside translate.
            cross_branch_barrier = threading.Barrier(2, timeout=5.0)
            phases_entered: set[str] = set()

            def guarded_call(tag: str, fn):
                nonlocal active, max_seen
                with lock:
                    active += 1
                    max_seen = max(max_seen, active)
                    first = tag not in phases_entered
                    phases_entered.add(tag)
                try:
                    if tag in {"p7", "p8"} and first:
                        cross_branch_barrier.wait()
                    time.sleep(0.03)
                    return fn()
                finally:
                    with lock:
                        active -= 1

            regions = [
                {"id": "p1_b1", "kind": "paragraph", "text": "Original value 42.", "bbox": [36, 36, 500, 80]},
                {
                    "id": "p1_f1", "kind": "figure", "text": "Figure 1", "bbox": [36, 120, 400, 360],
                    "labels": [{"label_id": "p1_f1_l1", "text": "Input 10", "bbox": [50, 140, 160, 170]}],
                },
            ]

            cfg = {
                "source_pdf": str(pdf),
                "pdf_mode": "not_requested",
                "mock_mode": True,
                "provider_max_workers": 2,
                "cpu_max_workers": 2,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
                "translator": lambda seg, g: guarded_call(
                    "p6",
                    lambda: "1. ábra" if seg["source_text"] == "Figure 1" else "Eredeti érték 42.",
                ),
                "figure_translator": lambda lbl, g: guarded_call("p7", lambda: f"HU {lbl['source_text']}"),
                "figure_verification_caller": lambda payload: {
                    "regions": [{"text": " ".join(payload.get("labels") or [])}]
                },
                "proofreader": lambda seg: guarded_call("p8", lambda: seg["target_text"]),
            }

            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            self.assertEqual([r.phase for r in res.records], list(CONTRACT_PHASES))
            self.assertLessEqual(max_seen, 2)
            self.assertEqual(phases_entered, {"p6", "p7", "p8"})
            self.assertTrue((project / "results/target.md").is_file())
            self.assertTrue((project / "results/final_approved.tsv").is_file())

    def test_stage_failure_preserves_upstream_commits_and_resumes_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)

            regions = [
                {"id": "p1_b1", "kind": "paragraph", "text": "Original value 42.", "bbox": [36, 36, 500, 80]},
            ]
            fail_target = {"enabled": True}

            def target_compiler(tex_path):
                if fail_target["enabled"]:
                    return b"not a pdf"
                return fake_tex_compiler(tex_path)

            cfg = {
                "source_pdf": str(pdf),
                "pdf_mode": "required",
                "mock_mode": True,
                "provider_max_workers": 3,
                "tex_compiler": fake_tex_compiler,
                "target_pdf_compiler": target_compiler,
                "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
                "translator": lambda seg, g: "Eredeti érték 42.",
                "proofreader": lambda seg: seg["target_text"],
            }

            # Run 1: export fails closed while ingest and translate commit atomically.
            first = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(first.status, "validation_failed", first.to_dict())
            self.assertEqual(first.failed_phase, "export")
            self.assertFalse((project / "results").exists())
            self.assertFalse((project / "_staging").exists())

            self.assertTrue((project / "project/artifacts/ingest/manifest.json").is_file())
            self.assertTrue((project / "project/artifacts/translate/manifest.json").is_file())
            self.assertFalse((project / "project/artifacts/export/manifest.json").exists())

            # Run 2: fix target compilation and resume; p1 and p2 must be reused.
            fail_target["enabled"] = False
            second = PhaseOrchestrator(project, config=cfg, resume=True).run()
            self.assertEqual(second.status, "complete", second.to_dict())
            self.assertEqual([r.phase for r in second.records], list(CONTRACT_PHASES))
            by_phase = {r.phase: r for r in second.records}
            for skipped_phase in ("ingest", "translate"):
                self.assertTrue(by_phase[skipped_phase].skipped, f"{skipped_phase} should be reused on resume")
            self.assertFalse(by_phase["export"].skipped)

            self.assertTrue((project / "results/target.md").is_file())
            self.assertIn("Eredeti érték 42.", (project / "results/target.md").read_text(encoding="utf-8"))

    def test_p6_human_fallback_strong_model_records_override(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            project = root / "proj"
            project.mkdir()
            pdf = root / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            regions = [{"id": "p1_b1", "kind": "paragraph",
                        "text": "The error increases as the temperature rises.", "bbox": [36, 36, 500, 100]}]
            strong_calls = []

            def weak(seg, glossary=None):
                return {"text": "A hiba csökken, ahogy a hőmérséklet emelkedik.", "usage": {}}

            def strong(seg, glossary=None):
                strong_calls.append(seg)
                return {"text": "A hiba növekszik, ahogy a hőmérséklet emelkedik.", "usage": {}}

            def judge(seg):
                if "növekszik" in str(seg.get("target_text") or ""):
                    return {"passed": True, "score": 0.95, "issues": []}
                return {"passed": True, "score": 0.2, "issues": [
                    {"category": "polarity", "severity": "major", "message": "wrong direction"},
                ]}

            cfg = {
                "source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": regions},
                "verification_vision_caller": lambda p: {"regions": regions},
                "translator": weak, "escalation_translator": strong,
                "semantic_evaluator": judge, "semantic_evaluate_all": True,
                "human_review_fallback": "strong", "max_repair_attempts": 0,
            }
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            self.assertEqual(len(strong_calls), 1)
            decisions = read_json(project / "decisions.json")
            self.assertEqual(decisions["p1_b1"], "A hiba növekszik, ahogy a hőmérséklet emelkedik.")
            doc = read_json(project / "project/artifacts/translate/translation.json")
            self.assertEqual(doc["segments"][0]["target_text"],
                             "A hiba növekszik, ahogy a hőmérséklet emelkedik.")
            self.assertFalse((project / "project/review/translate_human_review.tsv").exists())

    def test_strong_model_is_used_for_semantic_judge_and_translator_worker_stays_fast(self):
        from pipeline.llm import build_provider_callables

        models: list[str] = []

        def transport(payload):
            models.append(str(payload.get("model") or ""))
            content = json.dumps({"score": 0.9, "issues": []}) if "independent bilingual" in str(
                payload["messages"][0]["content"]
            ) else "fordítás"
            return {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2,
                          "prompt_tokens_details": {"cached_tokens": 0}},
            }

        cfg = {
            "llm_model": "worker-model", "llm_strong_model": "strong-model",
            "llm_provider": "fake", "llm_transport": transport,
            "llm_pricing_usd_per_million": {"input": 1.0, "output": 1.0, "cached_input": 0.0},
            "enable_reverse_translation": True,
        }
        providers = build_provider_callables(cfg)
        providers["translator"]({"source_text": "Hello"}, {})
        providers["semantic_evaluator"]({"source_text": "Hello", "target_text": "Szia"})
        providers["reverse_translator"]("Szia", "hu", "en")
        self.assertEqual(models, ["worker-model", "strong-model", "strong-model"])

    def test_publication_exception_is_structured_and_cleans_staging(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            regions = [{"id": "p1_b1", "kind": "paragraph", "text": "Original value 42",
                        "bbox": [36, 36, 500, 100]}]
            cfg = {"source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                   "tex_compiler": fake_tex_compiler,
                   "vision_caller": lambda page: {"regions": [dict(r) for r in regions]}}
            with patch("pipeline.publication.publish_project", side_effect=OSError("disk full")):
                result = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(result.status, "validation_failed")
            self.assertEqual(result.failed_phase, "publication")
            self.assertIn("publication_exception",
                          {i.get("code") for i in result.records[-1].issues})
            self.assertEqual(list(project.glob(".results.staging-*")), [])

    def test_hungarian_ordinal_cross_refs_and_non_prefix_negation_do_not_false_flag(self):
        from quality.structural import StructuralValidator
        from pipeline.semantic_qa import evaluate_semantic_qa, negation_mismatch

        validator = StructuralValidator(source_locale="EN", target_locale="HU")
        issues = validator.validate_segment(
            "p1_b17",
            "See Fig. 1 and equation (9) with 1,425 sweeps.",
            "Lásd az 1. ábrát és a (9)-es egyenletet 1 425 futtatással.",
        )
        self.assertEqual(issues, ())
        self.assertEqual(
            validator.validate_segment(
                "p1_b20",
                "Using equations (1) and (2).",
                "Az (1)-es és (2)-es egyenletet használva.",
            ),
            (),
        )
        self.assertEqual(
            validator.validate_segment(
                "p1_b21",
                "Using equations (1) and (2).",
                "Az 1. és a 2. egyenletet használva.",
            ),
            (),
        )
        self.assertEqual(
            validator.validate_segment(
                "p1_b35",
                "We trained for 1,500 sweeps.",
                "1.500 végigfutásra tanítottunk.",
            ),
            (),
        )
        self.assertFalse(
            negation_mismatch(
                "Non-linear units receive non-zero activations.",
                "A nem lineáris egységek nem nulla aktivációkat kapnak.",
            )
        )
        sem = evaluate_semantic_qa(
            [{
                "segment_id": "s1",
                "source_text": "The error increases with non-zero inputs.",
                "target_text": "A hiba növekszik nem nulla bemenetek esetén.",
            }],
            source_language="en",
            target_language="hu",
            config={"mock_mode": True},
        )
        self.assertTrue(sem["passed"], sem)

    def test_export_and_publication_produce_valid_target_docx(self):
        from core.multiformat_ingest import ingest_to_document_model
        from export.validator import validate_build as build_validate

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            source_pdf = tmp_path / "sample.pdf"
            source_pdf.write_bytes(MINIMAL_PDF)
            project = tmp_path / "workspace"
            regions = [{
                "id": "p1_b1", "kind": "paragraph",
                "text": "Original value 42.", "bbox": [36, 36, 500, 100],
            }]
            result = PhaseOrchestrator(
                project,
                config={
                    "source_pdf": str(source_pdf),
                    "source_language": "en",
                    "target_language": "hu",
                    "pdf_mode": "not_requested",
                    "mock_mode": True,
                    "tex_compiler": fake_tex_compiler,
                    "vision_caller": lambda page: {"regions": [dict(r) for r in regions]},
                    "verification_vision_caller": lambda page: {"regions": [dict(r) for r in regions]},
                },
            ).run()
            self.assertEqual(result.status, "complete", result.to_dict())
            p9_dir = project / "project" / "artifacts" / "export"
            staged_docx = p9_dir / "target.docx"
            published_docx = project / "results" / "target.docx"
            self.assertTrue(staged_docx.is_file())
            self.assertTrue(published_docx.is_file())

            p9_manifest = json.loads((p9_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertIn("target_docx", p9_manifest["outputs"])
            summary = json.loads((project / "results" / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("target.docx", summary["deliverables"])
            self.assertEqual(
                summary["deliverables"]["target.docx"]["sha256"],
                p9_manifest["outputs"]["target_docx"]["sha256"],
            )
            parsed = ingest_to_document_model(published_docx)
            self.assertEqual(parsed["source_format"], "docx")
            self.assertGreater(len(parsed["pages"][0]["objects"]), 0)

            bad_docx = tmp_path / "corrupt.docx"
            bad_docx.write_bytes(b"not-a-zip")
            invalid_rep = build_validate({
                "doc": {"pages": [{"page": 1, "width": 595.0, "height": 842.0, "objects": []}]},
                "docx_path": bad_docx,
                "pdf_mode": "not_requested",
                "pdf_status": "not_requested",
            })
            self.assertFalse(invalid_rep["passed"])
            self.assertIn("invalid_target_docx", {i["code"] for i in invalid_rep["issues"]})

    def test_translate_repairs_defective_table_cell(self):
        from core.io_utils import write_json
        from pipeline.phase_contract import PhaseRequest
        from pipeline.phase_helpers import commit_phase_result, staging_phase_dir
        from translate.phase import phase as p6_phase

        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            gate_path = project / "project" / "logs" / "gate_manifest.json"
            staged_p3 = staging_phase_dir(project, "r1", "ingest")
            model_path = staged_p3 / "document_model.json"
            write_json(model_path, {
                "schema_version": 1,
                "phase": "ingest",
                "source_sha256": "a" * 64,
                "page_count": 1,
                "pages": [{
                    "page": 1,
                    "width": 595.0,
                    "height": 842.0,
                    "objects": [{
                        "id": "p1_t1",
                        "page": 1,
                        "reading_order": 1,
                        "kind": "table",
                        "text": "accuracy 95.5%",
                        "bbox": [36.0, 36.0, 400.0, 120.0],
                        "table": {"rows": [["accuracy 95.5%"]]},
                    }],
                }],
            })
            page_gate = staged_p3 / "pages" / "page_gate.json"
            write_json(page_gate, {"status": "passed", "passed": True, "pages": [1]})
            ok = {"status": "passed", "passed": True, "issues": []}
            commit_phase_result(
                phase="ingest",
                project=project,
                gate_path=gate_path,
                validator_report=ok,
                qa_report=ok,
                inputs={},
                outputs={"document_model": model_path, "page_gate": page_gate},
                staged_dir=staged_p3,
            )

            calls: list[dict] = []

            def fake_translator(seg, glossary=None):
                calls.append(dict(seg))
                if int(seg.get("repair_attempt") or 0) == 0:
                    return "hibás"
                return "pontosság 95,5%"

            res = p6_phase.run(PhaseRequest(
                phase="translate",
                project=project,
                config={
                    "run_id": "r1",
                    "gate_path": str(gate_path),
                    "source_language": "en",
                    "target_language": "hu",
                    "translator": fake_translator,
                    "max_repair_attempts": 2,
                },
            ))
            self.assertTrue(res.passed)
            self.assertTrue(any(int(c.get("repair_attempt") or 0) == 1 for c in calls))
            trans = json.loads(
                (project / "project" / "artifacts" / "translate" / "translation.json")
                .read_text(encoding="utf-8")
            )
            seg = trans["segments"][0]
            self.assertEqual(seg["target_table"]["rows"][0][0], "pontosság 95,5%")
            self.assertIn("95,5%", seg["target_text"])

    def test_markdown_validator_accepts_escaped_table_pipes_and_newlines(self) -> None:
        from export.markdown_export import render_markdown
        from export.validator import _validate_markdown

        pages = [{
            "page": 1,
            "objects": [{
                "id": "p1_t1",
                "kind": "table",
                "text": "A | B",
                "target_text": "A | B",
                "target_table": {"rows": [["Expr", "Notes"], ["|x| + 1", "line1\nline2"]]},
            }],
        }]
        with tempfile.TemporaryDirectory() as td:
            md_path = Path(td) / "target.md"
            md_path.write_text(render_markdown(pages, "target_text", "Doc"), encoding="utf-8")
            issues = _validate_markdown(md_path, "target_text", pages[0]["objects"], None)
            self.assertEqual(issues, [])

    def test_p6_qa_skips_llm_semantic_eval_for_human_overridden_segments(self) -> None:
        from translate.validator import evaluate_translation as p6_qa_evaluate

        called_ids: list[str] = []

        def judge(seg: dict[str, object]) -> dict[str, object]:
            called_ids.append(str(seg.get("segment_id") or ""))
            return {"passed": True, "score": 0.99, "issues": []}

        res = {
            "decisions": {"s1": "Emberi fordítás."},
            "doc": {
                "source_language": "en",
                "target_language": "hu",
                "segments": [
                    {"segment_id": "s1", "source_text": "Hello.", "target_text": "Emberi fordítás."},
                    {"segment_id": "s2", "source_text": "World.", "target_text": "Világ."},
                ],
            },
        }
        report = p6_qa_evaluate(
            res,
            {"semantic_evaluator": judge, "semantic_evaluate_all": True, "reverse_translate_all": False},
        )
        self.assertTrue(report["passed"])
        self.assertEqual(called_ids, ["s2"])

    def test_p6_table_segment_routes_to_human_review_and_override_clears_stale_target_table(self) -> None:
        from core.io_utils import write_json
        from translate.translation_implementation import translate
        from translate.proofread_implementation import proofread
        from export.markdown_export import render_markdown

        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            p3_dir = project / "project/artifacts/ingest"
            p3_dir.mkdir(parents=True)
            write_json(p3_dir / "document_model.json", {
                "schema_version": 1,
                "source_sha256": "deadbeef",
                "page_count": 1,
                "pages": [{
                    "page": 1,
                    "width": 595.0,
                    "height": 842.0,
                    "objects": [{
                        "id": "p1_t1",
                        "page": 1,
                        "reading_order": 1,
                        "kind": "table",
                        "text": "Regularization decreases variance.",
                        "bbox": [36.0, 36.0, 500.0, 120.0],
                        "table": {"rows": [["Regularization decreases variance."]]},
                    }],
                }],
            })
            out_p6 = project / "project/artifacts/translate"
            out_p6.mkdir(parents=True)

            res1 = translate(
                project,
                out_p6,
                {
                    "mock_mode": True,
                    "max_repair_attempts": 0,
                    "translator": lambda seg, g=None: "A regularizáció növeli a varianciát.",
                    "semantic_evaluator": lambda seg: {
                        "passed": False,
                        "score": 0.2,
                        "issues": [{"category": "polarity", "severity": "major", "message": "decreases -> növeli"}],
                    },
                    "semantic_evaluate_all": True,
                },
            )
            self.assertTrue(res1["passed"])
            review_tsv = project / "project/review/translate_human_review.tsv"
            self.assertTrue(review_tsv.is_file())
            self.assertIn("p1_t1:s1", review_tsv.read_text(encoding="utf-8"))

            write_json(project / "decisions.json", {"p1_t1": "A regularizáció csökkenti a varianciát."})
            res2 = translate(
                project,
                out_p6,
                {
                    "mock_mode": True,
                    "max_repair_attempts": 0,
                    "translator": lambda seg, g=None: "A regularizáció növeli a varianciát.",
                },
            )
            seg_p6 = res2["doc"]["segments"][0]
            self.assertEqual(seg_p6["target_text"], "A regularizáció csökkenti a varianciát.")
            self.assertNotIn("target_table", seg_p6)

            out_p8 = project / "project/artifacts/translate"
            out_p8.mkdir(parents=True, exist_ok=True)
            res3 = proofread(project, out_p8, {"mock_mode": True})
            seg_p8 = res3["doc"]["segments"][0]
            self.assertEqual(seg_p8["target_text"], "A regularizáció csökkenti a varianciát.")
            self.assertNotIn("target_table", seg_p8)

            md = render_markdown(
                [{"page": 1, "objects": [{**seg_p8, "id": "p1_t1", "kind": "table", "text": "Regularization decreases variance."}]}],
                "target_text",
                "Doc",
            )
            self.assertIn("A regularizáció csökkenti a varianciát.", md)
            self.assertNotIn("növeli", md)

    def test_layout_adapter_catches_clipped_short_equation(self) -> None:
        from pipeline.layout_adapter import validate_pdf_layout

        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "eq_clip.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=200, height=200)
            page.insert_text((185, 80), "x = 1")
            doc.save(str(pdf))
            doc.close()

            target_doc = {
                "lock_id": "l1",
                "pages": [{
                    "page": 1,
                    "objects": [{
                        "id": "p1_eq1",
                        "kind": "equation",
                        "text": "x = 1",
                        "target_text": "x = 1",
                        "bbox": [185, 65, 215, 85],
                    }],
                }],
            }
            res = validate_pdf_layout(pdf, target_doc)
            self.assertIn("LAYOUT_CLIPPED_EQUATION", {i["code"] for i in res["issues"]})

    def test_markdown_and_docx_preserve_two_column_reading_order_and_equations(self) -> None:
        import zipfile
        from core.docx_export import render_docx_bytes
        from export.markdown_export import render_markdown
        from export.validator import _validate_markdown

        pages = [{
            "page": 1,
            "width": 595.0,
            "height": 842.0,
            "objects": [
                {"id": "p1_title", "kind": "title", "text": "Title", "target_text": "Cím", "bbox": [36, 36, 559, 60]},
                {"id": "p1_l1", "kind": "paragraph", "text": "Left 1", "target_text": "Bal első", "bbox": [36, 80, 285, 110]},
                {"id": "p1_r1", "kind": "paragraph", "text": "Right 1", "target_text": "Jobb első", "bbox": [310, 85, 559, 115]},
                {"id": "p1_l2", "kind": "paragraph", "text": "Left 2", "target_text": "Bal második", "bbox": [36, 130, 285, 160]},
                {"id": "p1_eq1", "kind": "equation", "text": "x_t = W x_{t-1} + b", "target_text": "x_t = W x_{t-1} + b", "bbox": [36, 170, 285, 195]},
                {"id": "p1_tbl", "kind": "table", "text": "Fallback row", "target_text": "Tartalék sor", "table": {"rows": [[""]]}, "target_table": {"rows": [[""]]}},
            ],
        }]
        md = render_markdown(pages, "target_text", "Doc")
        self.assertLess(md.index("Cím"), md.index("Bal első"))
        self.assertLess(md.index("Bal első"), md.index("Bal második"))
        self.assertLess(md.index("Bal második"), md.index("Jobb első"))
        self.assertIn("$$\nx_{t} = W x_{t-1} + b\n$$", md)
        self.assertIn("Tartalék sor", md)

        with tempfile.TemporaryDirectory() as td:
            md_path = Path(td) / "target.md"
            md_path.write_text(md, encoding="utf-8")
            self.assertEqual(_validate_markdown(md_path, "target_text", pages[0]["objects"], None), [])

        docx_bytes = render_docx_bytes({"pages": pages}, text_key="target_text")
        with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
            xml = zf.read("word/document.xml").decode("utf-8")
        self.assertLess(xml.index("Bal első"), xml.index("Bal második"))
        self.assertLess(xml.index("Bal második"), xml.index("Jobb első"))
        self.assertIn("Tartalék sor", xml)

    def test_reflow_two_column_page_with_full_width_title_does_not_overlap_columns(self) -> None:
        from pipeline.layout_adapter import validate_pdf_layout
        from core.tex_utils import compile_tex_to_pdf
        from export.reflow_latex import render_target_latex

        doc = {
            "lock_id": "two-col-title",
            "pages": [{
                "page": 1,
                "width": 595.0,
                "height": 842.0,
                "objects": [
                    {
                        "id": "p1_title",
                        "kind": "title",
                        "text": "Full Width Paper Title",
                        "target_text": "Teljes szélességű cikkcím",
                        "bbox": [36.0, 36.0, 559.0, 72.0],
                    },
                    {
                        "id": "p1_col1",
                        "kind": "paragraph",
                        "text": "Left column paragraph text.",
                        "target_text": "Bal hasáb bekezdés szövege.",
                        "bbox": [36.0, 90.0, 285.0, 140.0],
                    },
                    {
                        "id": "p1_col2",
                        "kind": "paragraph",
                        "text": "Right column paragraph text.",
                        "target_text": "Jobb hasáb bekezdés szövege.",
                        "bbox": [310.0, 90.0, 559.0, 140.0],
                    },
                ],
            }],
        }
        tex = render_target_latex(doc)
        self.assertNotIn("\\begin{textblock*}{523.00bp}(36.00bp,90.00bp)", tex)
        self.assertIn("\\begin{textblock*}{249.00bp}(36.00bp,90.00bp)", tex)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            tex_path = out_dir / "target.tex"
            pdf_path = out_dir / "target.pdf"
            tex_path.write_text(tex, encoding="utf-8")
            ok, err = compile_tex_to_pdf(tex_path, pdf_path, out_dir, compiler=fake_tex_compiler)
            self.assertTrue(ok, err)
            layout = validate_pdf_layout(pdf_path, doc)
            self.assertEqual(layout["issues"], [])

    def test_pdf_verifier_symbol_counts_accepts_ascii_minus_for_unicode_minus(self) -> None:
        from export.pdf_verifier import _symbol_counts

        self.assertEqual(_symbol_counts("a − b = c"), _symbol_counts("a - b = c"))
        self.assertNotEqual(_symbol_counts("10⁻³"), _symbol_counts("10³"))

    def test_mock_mode_proofread_skips_placeholder_glossary_fidelity(self) -> None:
        from translate.validator import evaluate_proofread as p8_qa_evaluate
        from translate.validator import validate_proofread as p8_validate

        seg = {
            "segment_id": "p1_b1",
            "section": "Intro",
            "furniture": False,
            "source_text": "Dropout reduces overfitting in neural networks.",
            "target_text": "[HU] Dropout reduces overfitting in neural networks.",
            "classification": "translatable",
        }
        res = {
            "passed": True,
            "doc": {
                "lock_id": "L1", "source_language": "en", "target_language": "hu",
                "segments": [seg],
            },
            "trans": {
                "lock_id": "L1", "glossary": {"neural network": "neurális hálózat"},
                "segments": [seg],
            },
            "decisions": {},
        }
        cfg = {"mock_mode": True}
        self.assertTrue(p8_validate(res, cfg)["passed"])
        self.assertTrue(p8_qa_evaluate(res, cfg)["passed"])
