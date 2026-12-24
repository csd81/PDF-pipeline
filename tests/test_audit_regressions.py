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

from p0_core import publication as publication
from p0_core.artifact_contract import ArtifactManifest, validate_artifact_manifest
from p0_core.io_utils import read_json
from p0_core.cli import build_config, build_parser
from p0_core.errors import BudgetExceededError, ConfigurationError, InsufficientDiskSpaceError
from p0_core.llm import _cost_usd, build_provider_callables, chat, llm_semantic_evaluator_callable
from p0_core.phase_contract import CONTRACT_PHASES, PHASE_CONFIG_KEYS, phase_config_fingerprint, validate_phase_config
from p0_core.phase_helpers import commit_phase_result
from p0_core.orchestrator import PhaseOrchestrator
from p0_core.publication import _check_deliverable
from p0_core.quality_adapter import _GenericLinguisticValidator, quality_hard_issues, quality_qa_issues, run_custom_evaluators
from p0_core.redaction import collect_secret_values, is_secret_key
from p0_core.tex_utils import TEX_UNICODE_FALLBACK_PREAMBLE, UNSAFE_TEX_RE, is_equation_line
from p0_core.semantic_qa import evaluate_semantic_qa
from p0_core import usage_tracker
from p0_core.usage_tracker import aggregate_api_usage, invoke_tracked_callable, run_bounded
from p0_core.budget import budget_ledger
from p0_core.run_log import append_event
from p9_export.build_qa import evaluate as build_qa_evaluate
from p9_export.build_validator import validate as build_validate
from p9_export.assembler import _compile_target_pdf
from p4_reconstruct.implementation import render_latex
from p9_export.implementation import LayoutOverflowError, _layout_reflow_entries, render_target_latex
from p9_export.reflow_latex import _collect_fixed_anchors
from p9_export.pdf_verifier import _check_figure_refs
from p9_export.md_validator import _validate_markdown
from p9_export.implementation import _verify_pdf
from p5_verify.implementation import _check_verification_text, _missing_numbers
from _fixtures import fake_tex_compiler

_CROSS_BRANCH_FAIL_P5 = {"enabled": False}

MINIMAL_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]>>endobj\n"
    b"trailer<</Root 1 0 R>>\n%%EOF\n"
)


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

    def test_semantic_config_keys_invalidate_resume_fingerprint(self):
        base = {"semantic_min_length_ratio": 0.6, "semantic_max_length_ratio": 2.0,
                "flag_untranslated_copy": False, "reverse_translate_all": True}
        self.assertNotEqual(
            phase_config_fingerprint("p6_translate", {**base, "semantic_min_length_ratio": 0.8}),
            phase_config_fingerprint("p6_translate", base),
        )
        self.assertNotEqual(
            phase_config_fingerprint("p8_proofread", {**base, "flag_untranslated_copy": True}),
            phase_config_fingerprint("p8_proofread", base),
        )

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

    def test_fingerprints_distinguish_paths_and_partials(self):
        self.assertNotEqual(
            phase_config_fingerprint("p1_extract", {"source_pdf": Path("a.pdf")}),
            phase_config_fingerprint("p1_extract", {"source_pdf": Path("b.pdf")}),
        )
        def translator(seg, glossary, a=None):
            return a
        self.assertNotEqual(
            phase_config_fingerprint("p6_translate", {"translator": functools.partial(translator, a="old")}),
            phase_config_fingerprint("p6_translate", {"translator": functools.partial(translator, a="new")}),
        )

    def test_budget_exhausted_blocks_unestimated_probe(self):
        from p0_core.usage_tracker import record_api_call
        with tempfile.TemporaryDirectory() as td:
            record_api_call(
                td, phase="p6_translate", run_id="r-exhausted",
                input_tokens=1, output_tokens=1, cost_usd=1.0, budget_usd=1.0,
            )
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {}},
                    project=td, phase="p6_translate",
                    config={"run_id": "r-exhausted", "budget_usd": 1.0},
                )

    def test_cli_exposes_budget_pricing_and_strict_options(self):
        parser = build_parser()
        args = parser.parse_args([
            "run", "--source-pdf", "x.pdf", "--model", "m",
            "--budget-usd", "2.5", "--estimated-call-cost-usd", "0.01",
            "--strict-budget-admission", "--input-price-per-million", "1.0",
            "--output-price-per-million", "2.0", "--max-output-tokens", "512",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["budget_usd"], 2.5)
        self.assertEqual(cfg["estimated_call_cost_usd"], 0.01)
        self.assertTrue(cfg["strict_budget_admission"])
        self.assertEqual(cfg["llm_pricing_usd_per_million"], {"input": 1.0, "output": 2.0})
        self.assertEqual(cfg["llm_max_output_tokens"], 512)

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
                project, required_phases=["p7_figures", "p9_export"],
                config=changed, resume=True,
            ).run()
            self.assertEqual(resumed.status, "validation_failed")
            self.assertEqual(resumed.failed_phase, "p9_export")
            self.assertIn("stale_upstream_artifacts",
                          {i.get("code") for i in resumed.records[-1].issues})

    def test_run_bounded_early_abort_does_not_wait_for_slow_workers(self):
        def worker(item):
            if item == "fail":
                raise RuntimeError("boom")
            time.sleep(0.6)
            return item

        started = time.monotonic()
        with self.assertRaises(RuntimeError):
            run_bounded(worker, ["fail", "slow1", "slow2"], max_workers=2)
        self.assertLess(time.monotonic() - started, 0.25)

    def test_generic_linguistic_ignores_protected_only_copy(self):
        validator = _GenericLinguisticValidator("academic", "en")
        text = "See NVIDIA Quadro at https://example.com [1]."
        self.assertEqual(validator.validate_segment("s1", text, text), ())
        normal = "This is a normal sentence with several words."
        codes = {issue.rule_id for issue in validator.validate_segment("s2", normal, normal)}
        self.assertIn("LING_UNTRANSLATED_COPY", codes)

    def test_document_register_mixing_is_reported_by_quality_qa(self):
        segments = [
            {"segment_id": "s1", "source_text": "Look at this.", "target_text": "Nézd meg ezt."},
            {"segment_id": "s2", "source_text": "Look at this.", "target_text": "Nézze meg ezt."},
        ]
        issues = quality_qa_issues(segments, {}, source_language="en", target_language="hu")
        self.assertIn("LING_REGISTER_DOC_MIXED", {i["code"] for i in issues})

    def test_table_cells_are_translated_in_one_bounded_batch(self):
        from unittest.mock import patch
        from p6_translate.implementation import _translate_tables

        pending = [
            (0, {"segment_id": "t1", "source_text": "A B", "target_text": "A B"},
             [["A", "B"], ["C", "D"]]),
        ]
        targets = [None]
        translator = lambda seg, glossary: "HU:" + seg["source_text"]
        with patch("p6_translate.implementation.run_bounded", return_value=["HU:A", "HU:B", "HU:C", "HU:D"]) as bounded:
            result = _translate_tables(pending, targets, translator, {}, Path("."), {"provider_max_workers": 4}, "hu")
        self.assertEqual(bounded.call_count, 1)
        self.assertEqual(len(bounded.call_args.args[1]), 4)
        self.assertEqual(result[0]["rows"], [["HU:A", "HU:B"], ["HU:C", "HU:D"]])

    def test_token_limit_config_keys_are_not_secrets(self):
        for key in ("llm_max_output_tokens", "estimated_input_tokens"):
            self.assertFalse(is_secret_key(key))
        self.assertEqual(
            collect_secret_values({"llm_max_output_tokens": 4096, "estimated_input_tokens": 1000}),
            [],
        )
        self.assertTrue(is_secret_key("api_key"))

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

    def test_shared_security_and_equation_helpers(self):
        self.assertIsNotNone(UNSAFE_TEX_RE.search(r"\lstinputlisting{secret}"))
        self.assertTrue(is_equation_line("E = mc^2"))
        self.assertFalse(is_equation_line("This is a prose sentence with E = mc^2 inside."))

    def test_release_script_excludes_generated_archive(self):
        script = (Path(__file__).resolve().parents[1] / "release.sh").read_text(encoding="utf-8")
        self.assertIn('! -path "./$ARCHIVE_PATH"', script)
        self.assertIn("! -iname '*.zip'", script)
        self.assertIn("! -iname '*.txt'", script)
        self.assertIn("'./workspaces'", script)
        self.assertIn("'./kb'", script)

    def test_cli_chat_api_omits_default_service_tier_and_keeps_base_url(self):
        parser = build_parser()
        self.assertIn("9-phase", parser.description)
        args = parser.parse_args([
            "run", "--source-pdf", "x.pdf", "--model", "m", "--provider", "openai",
            "--api", "chat", "--base-url", "http://localhost:8000/v1",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["llm_api"], "chat")
        self.assertNotIn("llm_service_tier", cfg)
        self.assertEqual(cfg["llm_base_url"], "http://localhost:8000/v1")
        args_responses = parser.parse_args(["run", "--source-pdf", "x.pdf", "--model", "m", "--provider", "openai"])
        self.assertEqual(build_config(args_responses).get("llm_service_tier"), "flex")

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
            result = PhaseOrchestrator(project, required_phases=["p1_extract", "p2_vision"], config=cfg).run()
            self.assertEqual(result.status, "validation_failed")
            self.assertEqual(result.failed_phase, "p2_vision")
            self.assertIn("vision_primary_regions_missing",
                          {i.get("code") for i in result.records[-1].issues})

    def test_p5_number_check_is_language_aware(self):
        self.assertEqual(
            _missing_numbers(1, [{"id": "o1", "text": "Érték 1 425"}], "Érték 1425", lang="hu"),
            [],
        )
        missing = _missing_numbers(1, [{"id": "o1", "text": "Value 1 425"}], "Value 1425", lang="en")
        self.assertTrue(missing)

    def test_build_qa_rejects_published_pdf_tofu(self):
        doc = {"stats": {"page_count": 1, "object_count": 0}, "pages": [{"page": 1, "objects": []}]}
        result = build_qa_evaluate({
            "doc": doc, "pdf_mode": "required", "pdf_status": "published",
            "pdf_verification": {"verified": True, "tofu": True},
        })
        self.assertFalse(result["passed"])
        self.assertIn("published_pdf_missing_glyph", {i["code"] for i in result["issues"]})

    def test_llm_missing_token_usage_is_unknown_cost(self):
        def transport(payload):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {},
            }
        result = chat(
            [{"role": "user", "content": "hi"}],
            config={
                "llm_provider": "openai", "llm_api": "chat", "llm_model": "m",
                "llm_pricing_usd_per_million": {"input": 1.0, "output": 2.0},
                "llm_transport": transport,
            },
        )
        self.assertIsNone(result["usage"]["cost_usd"])

    def test_budget_reservations_survive_process_restart(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "run_id": "r-restart-reserve", "budget_usd": 0.015,
                "strict_budget_admission": True, "estimated_call_cost_usd": 0.01,
            }
            invoke_tracked_callable(
                lambda: {"text": "ok", "usage": {}},
                project=td, phase="p6_translate", config=cfg,
            )
            # Simulate a fresh process by clearing in-memory budget state.
            usage_tracker._BUDGET_INFLIGHT.clear()
            usage_tracker._BUDGET_BLOCKED.clear()
            usage_tracker._BUDGET_PROBE.clear()
            usage_tracker._BUDGET_ESTIMATE.clear()
            usage_tracker._BUDGET_SPENT.clear()
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {}},
                    project=td, phase="p6_translate", config=cfg,
                )
        with tempfile.TemporaryDirectory() as td:
            cfg = {"run_id": "r-restart-blocked", "budget_usd": 1.0}
            invoke_tracked_callable(
                lambda: {"text": "ok", "usage": {}},
                project=td, phase="p6_translate", config=cfg,
            )
            usage_tracker._BUDGET_INFLIGHT.clear()
            usage_tracker._BUDGET_BLOCKED.clear()
            usage_tracker._BUDGET_PROBE.clear()
            usage_tracker._BUDGET_ESTIMATE.clear()
            usage_tracker._BUDGET_SPENT.clear()
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {}},
                    project=td, phase="p6_translate", config=cfg,
                )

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
            p1 = PhaseOrchestrator(project, required_phases=["p1_extract"], config=cfg).run()
            self.assertEqual(p1.status, "partial_complete", p1.to_dict())
            resumed = PhaseOrchestrator(
                project, required_phases=["p9_export"], config=cfg, resume=True,
            ).run()
            self.assertEqual(resumed.status, "validation_failed")
            self.assertEqual(resumed.failed_phase, "p9_export")
            self.assertIn("stale_upstream_artifacts",
                          {i.get("code") for i in resumed.records[-1].issues})

    def test_llm_unknown_cost_and_provider_cost_priority(self):
        self.assertIsNone(_cost_usd(100, 50, 0, {}, "unknown-model"))

        def transport_with_cost(payload):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.03},
            }

        base = {"llm_provider": "openrouter", "llm_api": "chat", "llm_model": "m",
                "llm_pricing_usd_per_million": {"input": 1.0, "output": 2.0}}
        result = chat([{"role": "user", "content": "hi"}],
                      config={**base, "llm_transport": transport_with_cost})
        self.assertEqual(result["usage"]["cost_usd"], 0.03)

        def transport_without_cost(payload):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

        result_priced = chat([{"role": "user", "content": "hi"}],
                             config={**base, "llm_transport": transport_without_cost})
        self.assertGreater(result_priced["usage"]["cost_usd"], 0)
        result_unknown = chat(
            [{"role": "user", "content": "hi"}],
            config={**base, "llm_provider": "openai", "llm_api": "chat", "llm_model": "unknown-model",
                    "llm_pricing_usd_per_million": None, "llm_transport": transport_without_cost},
        )
        self.assertIsNone(result_unknown["usage"]["cost_usd"])

    def test_microtransaction_budget_and_blocked_probe(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(BudgetExceededError):
                for _ in range(5):
                    invoke_tracked_callable(
                        lambda: {"text": "ok", "usage": {"cost_usd": 4e-7}},
                        project=td, phase="p6_translate",
                        config={"run_id": "r-micro", "budget_usd": 1e-6},
                    )
        with tempfile.TemporaryDirectory() as td:
            invoke_tracked_callable(
                lambda: {"text": "ok", "usage": {}},
                project=td, phase="p6_translate",
                config={"run_id": "r-blocked-probe", "budget_usd": 1.0},
            )
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {}},
                    project=td, phase="p6_translate",
                    config={"run_id": "r-blocked-probe", "budget_usd": 1.0},
                )

    def test_unknown_provider_cost_preserves_reservation(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "run_id": "r-unknown-cost", "budget_usd": 0.015, "strict_budget_admission": True,
                "estimated_call_cost_usd": 0.01,
            }
            out = invoke_tracked_callable(
                lambda: {"text": "ok", "usage": {"input_tokens": 1, "output_tokens": 1}},
                project=td, phase="p6_translate", config=cfg,
            )
            self.assertEqual(out, "ok")
            # The first request has unknown cost, so its estimate remains reserved.
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {"input_tokens": 1, "output_tokens": 1}},
                    project=td, phase="p6_translate", config=cfg,
                )

    def test_invalid_provider_cost_rejected(self):
        for bad_cost in (float("nan"), float("inf"), -0.01):
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ConfigurationError):
                    invoke_tracked_callable(
                        lambda c=bad_cost: {"text": "ok", "usage": {"cost_usd": c}},
                        project=td, phase="p6_translate", config={"run_id": "r-invalid-cost"},
                    )

    def test_strict_budget_rejects_incomplete_pricing_and_zero_budget(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {"cost_usd": 0.0}},
                    project=td, phase="p6_translate",
                    config={
                        "run_id": "r-empty-pricing", "budget_usd": 1.0,
                        "strict_budget_admission": True, "llm_max_output_tokens": 100,
                        "llm_pricing_usd_per_million": {},
                    },
                )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {"cost_usd": 0.0}},
                    project=td, phase="p6_translate",
                    config={"run_id": "r-zero-budget", "budget_usd": 0.0},
                )

    def test_strict_budget_uses_request_size_estimate(self):
        with tempfile.TemporaryDirectory() as td:
            out = invoke_tracked_callable(
                lambda payload: {"text": "ok", "usage": {"cost_usd": 0.001}},
                {"source_text": "x" * 4000},
                project=td, phase="p6_translate",
                config={
                    "run_id": "r-request-size", "budget_usd": 1.0,
                    "strict_budget_admission": True, "llm_max_output_tokens": 100,
                    "llm_pricing_usd_per_million": {"input": 1.0, "output": 2.0},
                },
            )
            self.assertEqual(out, "ok")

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

    def test_dependency_aware_resume_skips_independent_proofread(self):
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
            changed = {**base, "min_readable_font_size": 5.0}
            rerun = PhaseOrchestrator(project, config=changed, resume=True).run()
            self.assertEqual(rerun.status, "complete", rerun.to_dict())
            by_phase = {r.phase: r.skipped for r in rerun.records}
            self.assertTrue(by_phase["p6_translate"])
            self.assertFalse(by_phase["p7_figures"])
            self.assertTrue(by_phase["p8_proofread"])
            self.assertFalse(by_phase["p9_export"])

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

    def test_translator_closure_change_invalidates_resume(self):
        regions = [{"id": "p1_b1", "kind": "paragraph",
                    "text": "Original value 42", "bbox": [36, 36, 500, 100]}]

        def make_translator(text):
            def translator(seg, glossary):
                return text
            return translator

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            base = {"source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                    "tex_compiler": fake_tex_compiler,
                    "vision_caller": lambda p: {"regions": regions}}
            cfg1 = {**base, "translator": make_translator("Eredeti érték 42")}
            self.assertEqual(PhaseOrchestrator(project, config=cfg1).run().status, "complete")
            cfg2 = {**base, "translator": make_translator("Új érték 42")}
            rerun = PhaseOrchestrator(project, config=cfg2, resume=True).run()
            self.assertEqual(rerun.status, "complete", rerun.to_dict())
            by_phase = {r.phase: r.skipped for r in rerun.records}
            self.assertFalse(by_phase["p6_translate"])
            self.assertIn("Új érték 42", (project / "results/target.md").read_text(encoding="utf-8"))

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

    def test_nan_budget_is_rejected_by_validation_and_guard(self):
        issues = validate_phase_config("p6_translate", {"budget_usd": float("nan")})
        self.assertIn("invalid_numeric_config", {i["code"] for i in issues})
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ConfigurationError):
                invoke_tracked_callable(
                    lambda: "ok", project=td, phase="p6_translate",
                    config={"run_id": "r-nan", "budget_usd": float("nan")},
                )

    def test_budget_and_verification_config_keys_affect_fingerprints(self):
        self.assertNotEqual(
            phase_config_fingerprint("p6_translate", {"estimated_call_cost_usd": 0.01}),
            phase_config_fingerprint("p6_translate", {"estimated_call_cost_usd": 0.02}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("p5_verify", {"verification_render_dpi": 144}),
            phase_config_fingerprint("p5_verify", {"verification_render_dpi": 150}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("p8_proofread", {"estimated_input_tokens": 1000}),
            phase_config_fingerprint("p8_proofread", {"estimated_input_tokens": 2000}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("p6_translate", {"register": "academic"}),
            phase_config_fingerprint("p6_translate", {"register": "informal_singular"}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("p2_vision", {"verification_vision_caller": "a"}),
            phase_config_fingerprint("p2_vision", {"verification_vision_caller": "b"}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("p9_export", {"tex_engine": "tectonic"}),
            phase_config_fingerprint("p9_export", {"tex_engine": "xelatex"}),
        )
        self.assertNotEqual(
            phase_config_fingerprint("p9_export", {"target_language": "hu"}),
            phase_config_fingerprint("p9_export", {"target_language": "en"}),
        )

    def test_manifest_missing_required_output_fails_validation_and_commit(self):
        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            project.mkdir()
            gate_path = project / "project/logs/gate_manifest.json"
            staged = project / "_staging/r1/p9_export"
            staged.mkdir(parents=True)
            out = staged / "target_document.json"
            out.write_text("{}", encoding="utf-8")
            passed = {"status": "passed", "passed": True, "issues": []}
            with self.assertRaises(FileNotFoundError):
                commit_phase_result(
                    phase="p9_export", project=project, gate_path=gate_path,
                    validator_report=passed, qa_report=passed, inputs={},
                    outputs={"target_document": out}, staged_dir=staged,
                )
            manifest = project / "manifest.json"
            manifest.write_text(json.dumps({
                "contract_version": 1, "version": 1, "artifact_id": "p9_export-x",
                "schema_version": 1, "phase": "p9_export", "status": "passed",
                "inputs": {}, "outputs": {"target_document": {
                    "path": str(out.resolve()), "exists": True,
                    "sha256": "0" * 64, "size": 2,
                }},
            }), encoding="utf-8")
            checked = validate_artifact_manifest(manifest, root=project, require_passed=False)
            self.assertFalse(checked["passed"])
            self.assertTrue(any("target_md" in err for err in checked["errors"]))

    def test_mock_mode_never_builds_provider_callables(self):
        with patch.dict(os.environ, {"LLM_MODEL": "env-model"}, clear=False):
            self.assertEqual(build_provider_callables({"mock_mode": True}), {})
        parser = build_parser()
        args = parser.parse_args(["run", "--source-pdf", "x.pdf", "--mock-mode", "--model", "m"])
        self.assertNotIn("llm_model", build_config(args))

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

    def test_unknown_cost_counter_and_incremental_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            from p0_core.usage_tracker import record_api_call
            record_api_call(td, phase="p6_translate", run_id="r-unknown",
                            cost_usd=None, provider="openai", model="m")
            usage = aggregate_api_usage(td, run_id="r-unknown")
            self.assertEqual(usage["cost_unknown_calls"], 1)
            self.assertEqual(usage["unknown_cost_calls"], 1)
            append_event(Path(td) / "project/logs", {
                "event": "budget_reservation", "run_id": "r-unknown", "reservation_usd": 0.25,
            })
            self.assertEqual(budget_ledger(td, "r-unknown"), (0.25, False))
            self.assertEqual(budget_ledger(td, "r-unknown"), (0.25, False))
            append_event(Path(td) / "project/logs", {
                "event": "budget_blocked", "run_id": "r-unknown",
            })
            self.assertEqual(budget_ledger(td, "r-unknown"), (0.25, True))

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

    def test_parallel_wave_failure_keeps_other_branch_and_resumes(self):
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
            self.assertEqual(first.failed_phase, "p7_figures")
            self.assertTrue((project / "project/artifacts/p8_proofread/manifest.json").is_file())
            fail_p7["enabled"] = False
            second = PhaseOrchestrator(project, config=cfg, resume=True).run()
            self.assertEqual(second.status, "complete", second.to_dict())
            records = {r.phase: r for r in second.records}
            self.assertTrue(records["p8_proofread"].skipped)
            self.assertFalse(records["p7_figures"].skipped)
            self.assertFalse(records["p9_export"].skipped)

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

    def test_cli_explicit_service_tier_and_effort_without_model(self):
        parser = build_parser()
        args = parser.parse_args([
            "run", "--source-pdf", "x.pdf", "--service-tier", "flex", "--effort", "low",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg.get("llm_service_tier"), "flex")
        self.assertEqual(cfg.get("llm_effort"), "low")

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
            self.assertTrue((project / "project/artifacts/p9_export/target.pdf").is_file())
            self.assertIn("tex_compiler", PHASE_CONFIG_KEYS["p9_export"])

    def test_p9_disk_preflight_failure_leaves_tex_path_unset(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with patch("p9_export.assembler.ensure_disk_capacity", side_effect=InsufficientDiskSpaceError("disk full")):
                result = _compile_target_pdf(tmp, tmp / "out", {"pdf_mode": "required"}, [], [], {"lock_id": "x"}, [])
            self.assertIsNone(result["tex_path"])
            self.assertEqual(result["pdf_status"], "failed")
            self.assertFalse((tmp / "out" / "target.tex").exists())

    def test_cli_custom_base_url_defaults_to_openai_compatible_chat(self):
        parser = build_parser()
        args = parser.parse_args([
            "run", "--source-pdf", "x.pdf", "--model", "m",
            "--base-url", "http://localhost:8000/v1",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["llm_provider"], "openai-compatible")
        self.assertEqual(cfg["llm_api"], "chat")
        self.assertNotIn("llm_service_tier", cfg)

    def test_quality_qa_reports_minor_linguistic_style_issues(self):
        issues = quality_qa_issues(
            [{"segment_id": "s1", "source_text": "This is really good.", "target_text": "Ez tényleg jó."}],
            {"source_language": "en", "target_language": "hu"},
        )
        self.assertIn("LING_STYLE_COLLOQUIAL", {i["code"] for i in issues})

    def test_p5_mock_mode_checks_numbers(self):
        missing, missing_numbers, failure = _check_verification_text(
            [], [{"id": "o1", "page": 1, "text": "Value 42"}],
            "mock_native_extraction_text", "Value 4", [], "expected", {}, [],
            source_language="en",
        )
        self.assertEqual(failure.get("error"), "reconstruction_text_mismatch")
        self.assertTrue(failure.get("missing_numbers"))
        self.assertEqual(missing_numbers, [])

    def test_p6_unified_queue_batches_prose_and_table_cells_together(self):
        from p6_translate.implementation import _translate_unified_and_repair

        pending = [(0, {"segment_id": "s1", "source_text": "Intro text", "target_text": ""})]
        table_pending = [
            (1, {"segment_id": "t1", "source_text": "A B", "target_text": ""}, [["A", "B"], ["C", "D"]]),
        ]
        targets: list[str | None] = [None, None]
        translator = lambda seg, glossary: "HU:" + seg["source_text"]
        with patch(
            "p6_translate.implementation.run_bounded",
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

    def test_p7_figures_batches_label_translations_and_verifications(self):
        from p7_figures.implementation import translate_images

        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            p5_dir = project / "project/artifacts/p5_verify"
            p6_dir = project / "project/artifacts/p6_translate"
            p1_dir = project / "project/artifacts/p1_extract"
            (p5_dir / "locked").mkdir(parents=True)
            p6_dir.mkdir(parents=True)
            p1_dir.mkdir(parents=True)
            (p5_dir / "source_lock.json").write_text(json.dumps({"lock_id": "L1"}), encoding="utf-8")
            (p5_dir / "locked/document_model.json").write_text(json.dumps({
                "page_count": 2,
                "pages": [
                    {"page": 1, "width": 500, "height": 700, "assets": [], "objects": [{
                        "id": "p1_f1", "kind": "figure", "text": "Fig 1", "bbox": [30, 30, 300, 300],
                        "labels": [
                            {"label_id": "p1_f1_l1", "text": "Input", "bbox": [40, 40, 120, 70]},
                            {"label_id": "p1_f1_l2", "text": "Output", "bbox": [140, 40, 220, 70]},
                        ],
                    }]},
                    {"page": 2, "width": 500, "height": 700, "assets": [], "objects": [{
                        "id": "p2_f1", "kind": "figure", "text": "Fig 2", "bbox": [30, 30, 300, 300],
                        "labels": [{"label_id": "p2_f1_l1", "text": "Loss", "bbox": [40, 40, 120, 70]}],
                    }]},
                ],
            }), encoding="utf-8")
            (p6_dir / "context.json").write_text(json.dumps({"glossary": {}}), encoding="utf-8")
            out_dir = project / "staging"
            out_dir.mkdir()
            cfg = {
                "provider_max_workers": 4,
                "figure_translator": lambda lbl, g: "HU " + lbl["source_text"],
                "figure_verification_caller": lambda payload: {"regions": [{"text": " ".join(payload["labels"])}]},
            }
            batch_sizes: list[int] = []
            real_run_bounded = run_bounded

            def spy_run_bounded(func, items, max_workers=None):
                batch_sizes.append(len(items))
                return real_run_bounded(func, items, max_workers)

            with patch(
                "p7_figures.implementation.run_bounded",
                side_effect=spy_run_bounded,
            ) as bounded:
                res = translate_images(project, out_dir, cfg)
            self.assertTrue(res["passed"])
            self.assertEqual(bounded.call_count, 3)
            self.assertEqual(batch_sizes, [3, 2, 2])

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
                "cpu_max_workers": 2, "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda page: {"regions": [{
                    "id": f"p{page['page']}_b1", "kind": "paragraph",
                    "text": f"Page {page['page']} value {int(page['page']) * 10}.",
                    "bbox": [36, 36, 500, 100],
                }]},
            }
            res = PhaseOrchestrator(project, required_phases=["p1_extract", "p2_vision"], config=cfg).run()
            self.assertEqual(res.status, "partial_complete", res.to_dict())
            ext = read_json(project / "project/artifacts/p1_extract/extracted.json")
            self.assertEqual([p["page"] for p in ext["pages"]], [1, 2])
            vis = read_json(project / "project/artifacts/p2_vision/vision.json")
            self.assertEqual([p["page"] for p in vis["pages"]], [1, 2])

    def test_image_layer_ocr_text_is_attached_once_and_removed_from_text_objects(self):
        from p3_document.implementation import _absorb_image_layer_text

        objects = [
            {"id": "p1_f1", "kind": "figure", "text": "", "bbox": [50, 50, 250, 250]},
            {"id": "p1_t1", "kind": "text", "text": "Deep neural network", "bbox": [70, 40, 180, 55]},
            {"id": "p1_t2", "kind": "text", "text": "Body text", "bbox": [300, 80, 500, 120]},
        ]
        assets = [{"id": "p1_img1", "kind": "image", "bbox": [40, 30, 260, 260]}]
        result = _absorb_image_layer_text(objects, assets)
        self.assertEqual([o["id"] for o in result], ["p1_f1", "p1_t2"])
        fig = result[0]
        self.assertEqual([l["text"] for l in fig["labels"]], ["Deep neural network"])
        self.assertLessEqual(fig["bbox"][0], 40.0)
        self.assertLessEqual(fig["bbox"][1], 30.0)

    def test_image_layer_ocr_text_attaches_to_visual_figure_with_asset(self):
        from p3_document.implementation import _absorb_image_layer_text

        objects = [
            {"id": "p9_r5", "kind": "text", "text": "Deep neural network", "bbox": [274, 152, 382, 162]},
            {"id": "p9_r6", "kind": "text", "text": "Input layer", "bbox": [156, 168, 193, 177]},
            {"id": "p9_r9", "kind": "visual", "text": "", "bbox": [157, 180, 500, 396]},
            {"id": "p9_r10", "kind": "text", "text": "Caption", "bbox": [183, 418, 468, 430]},
        ]
        assets = [{"id": "p9_img1", "kind": "image", "bbox": [137.38, 140.69, 514.6, 408.69]}]
        result = _absorb_image_layer_text(objects, assets)
        self.assertEqual([o["id"] for o in result], ["p9_r9", "p9_r10"])
        fig = result[0]
        self.assertEqual([l["text"] for l in fig["labels"]], ["Deep neural network", "Input layer"])
        self.assertEqual(fig["bbox"][1], 140.69)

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
                phase="p6_translate",
            )
        self.assertTrue(result["passed"], result)
        self.assertEqual([item["id"] for item in result["semantic_checked"]], ["s1", "s2"])
        self.assertEqual([item["id"] for item in result["reverse_checked"]], ["s1", "s2"])

    def test_p4_reconstruction_ocr_qa_runs_in_parallel(self):
        from p4_reconstruct.qa import evaluate as p4_qa_evaluate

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

    def test_cpu_max_workers_parallelizes_p7_figure_rendering_and_p9_reflow_verify(self):
        from p7_figures.implementation import translate_images

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            project = root / "proj"
            p5_dir = project / "project/artifacts/p5_verify"
            p6_dir = project / "project/artifacts/p6_translate"
            p1_dir = project / "project/artifacts/p1_extract"
            (p5_dir / "locked").mkdir(parents=True)
            p6_dir.mkdir(parents=True)
            p1_dir.mkdir(parents=True)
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
        from p9_export.markdown_export import export_markdown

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
            res = PhaseOrchestrator(project, required_phases=CONTRACT_PHASES[:6], config=cfg).run()
            self.assertEqual(res.status, "partial_complete", res.to_dict())
            self.assertEqual(len(strong_calls), 1)
            self.assertEqual(strong_calls[0]["source_text"], "The error increases as the temperature rises.")
            self.assertIn("semantic_evaluator_issue",
                          {i.get("code") for i in strong_calls[0].get("validation_issues", [])})
            doc = read_json(project / "project/artifacts/p6_translate/translation.json")
            by_id = {s["segment_id"]: s["target_text"] for s in doc["segments"]}
            self.assertEqual(by_id["p1_b1"], "A hiba növekszik, ahogy a hőmérséklet emelkedik.")
            self.assertEqual(by_id["p1_b2"], "A modelleket adatokon tanítják.")
            self.assertFalse((project / "project/review/p6_translate_human_review.tsv").exists())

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
            res = PhaseOrchestrator(project, required_phases=CONTRACT_PHASES[:6], config=cfg).run()
            self.assertEqual(res.failed_phase, "p6_translate")
            review_path = project / "project/review/p6_translate_human_review.tsv"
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
                project, required_phases=CONTRACT_PHASES[:6],
                config={**cfg, "review_tsv_path": str(review_path)}, resume=True,
            ).run()
            self.assertEqual(res2.status, "partial_complete", res2.to_dict())
            doc = read_json(project / "project/artifacts/p6_translate/translation.json")
            self.assertEqual(doc["segments"][0]["target_text"],
                             "A hiba növekszik, ahogy a hőmérséklet emelkedik.")

    def test_cli_strong_model_and_review_tsv_flags(self):
        args = build_parser().parse_args([
            "run", "--source-pdf", "x.pdf", "--model", "weak-model",
            "--strong-model", "strong-model", "--review-tsv", "review.tsv",
            "--strong-provider", "openrouter", "--strong-api-key-env", "OTHER_KEY",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["llm_strong_model"], "strong-model")
        self.assertEqual(cfg["llm_strong_provider"], "openrouter")
        self.assertEqual(cfg["llm_strong_base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(cfg["llm_strong_api_key_env"], "OTHER_KEY")
        self.assertEqual(cfg["review_tsv_path"], "review.tsv")
        providers = build_provider_callables(cfg)
        self.assertIn("escalation_translator", providers)
        self.assertTrue(callable(providers["escalation_translator"]))

    def test_p2_vision_streams_verification_before_all_primary_calls_finish(self):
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
                "provider_max_workers": 4,
                "vision_caller": primary_vision,
                "vision_verifier": verify_vision,
            }
            res = PhaseOrchestrator(project, required_phases=["p1_extract", "p2_vision"], config=cfg).run()
            self.assertEqual(res.status, "partial_complete", res.to_dict())
            vis = read_json(project / "project/artifacts/p2_vision/vision.json")
            self.assertEqual([p["page"] for p in vis["pages"]], [1, 2])

    def test_cross_branch_p5_verify_and_p6_translate_run_concurrently(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)

            overlap_barrier = threading.Barrier(2, timeout=5.0)
            regions = [{"id": "p1_b1", "kind": "paragraph", "text": "Original value 42.", "bbox": [36, 36, 500, 100]}]

            def verify_vision(payload):
                if payload.get("reconstruction"):
                    overlap_barrier.wait()
                return {"regions": [dict(r) for r in regions]}

            def translate_text(seg, glossary):
                overlap_barrier.wait()
                return "Eredeti érték 42."

            cfg = {
                "source_pdf": str(pdf),
                "pdf_mode": "not_requested",
                "mock_mode": True,
                "provider_max_workers": 2,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
                "verification_vision_caller": verify_vision,
                "translator": translate_text,
                "proofreader": lambda seg: seg["target_text"],
            }
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "complete", res.to_dict())
            self.assertEqual([r.phase for r in res.records], list(CONTRACT_PHASES))

    def test_full_9phase_cross_branch_concurrency_and_global_semaphore_cap(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)

            lock = threading.Lock()
            active = 0
            max_seen = 0
            # p5_verify (reconstruction OCR) and p6_translate (prose translation) overlap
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
                    if tag in {"p5", "p6"} and first:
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
                "verification_vision_caller": lambda p: (
                    guarded_call("p5", lambda: {"regions": [dict(r) for r in regions]})
                    if p.get("reconstruction")
                    else {"regions": [dict(r) for r in regions]}
                ),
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
            self.assertEqual(phases_entered, {"p5", "p6", "p7", "p8"})
            self.assertTrue((project / "results/target.md").is_file())
            self.assertTrue((project / "results/final_approved.tsv").is_file())

    def test_cross_branch_failure_preserves_sibling_commit_and_resumes_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)

            regions = [
                {"id": "p1_b1", "kind": "paragraph", "text": "Original value 42.", "bbox": [36, 36, 500, 80]},
                {
                    "id": "p1_f1", "kind": "figure", "text": "Figure 1", "bbox": [36, 120, 400, 360],
                    "labels": [{"label_id": "p1_f1_l1", "text": "Input 10", "bbox": [50, 140, 160, 170]}],
                },
            ]
            p6_finished = threading.Event()
            _CROSS_BRANCH_FAIL_P5["enabled"] = True

            def verify_vision(payload):
                if payload.get("reconstruction"):
                    # Wait until p6_translate has already started/completed so both branches overlap
                    p6_finished.wait(timeout=3.0)
                    if _CROSS_BRANCH_FAIL_P5["enabled"]:
                        raise RuntimeError("transient reconstruction vision failure")
                return {"regions": [dict(r) for r in regions]}

            def translate_text(seg, glossary):
                p6_finished.set()
                return "1. ábra" if seg["source_text"] == "Figure 1" else "Eredeti érték 42."

            cfg = {
                "source_pdf": str(pdf),
                "pdf_mode": "not_requested",
                "mock_mode": True,
                "provider_max_workers": 3,
                "tex_compiler": fake_tex_compiler,
                "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
                "verification_vision_caller": verify_vision,
                "translator": translate_text,
                "figure_translator": lambda lbl, g: f"HU {lbl['source_text']}",
                "figure_verification_caller": lambda payload: {
                    "regions": [{"text": " ".join(payload.get("labels") or [])}]
                },
                "proofreader": lambda seg: seg["target_text"],
            }

            # Run 1: p5_verify fails while sibling branch (p6_translate -> p8_proofread) succeeds
            first = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(first.status, "validation_failed", first.to_dict())
            self.assertEqual(first.failed_phase, "p5_verify")
            self.assertFalse((project / "results").exists())
            self.assertFalse((project / "_staging").exists())

            # Sibling branch artifacts committed atomically and remain intact
            self.assertTrue((project / "project/artifacts/p4_reconstruct/manifest.json").is_file())
            self.assertTrue((project / "project/artifacts/p6_translate/manifest.json").is_file())
            self.assertTrue((project / "project/artifacts/p8_proofread/manifest.json").is_file())
            self.assertFalse((project / "project/artifacts/p5_verify/manifest.json").exists())

            # Run 2: fix p5_verify and resume; p1..p4, p6, and p8 must be skipped
            _CROSS_BRANCH_FAIL_P5["enabled"] = False
            second = PhaseOrchestrator(project, config=cfg, resume=True).run()
            self.assertEqual(second.status, "complete", second.to_dict())
            self.assertEqual([r.phase for r in second.records], list(CONTRACT_PHASES))

            by_phase = {r.phase: r for r in second.records}
            for skipped_phase in ("p1_extract", "p2_vision", "p3_document", "p4_reconstruct", "p6_translate", "p8_proofread"):
                self.assertTrue(by_phase[skipped_phase].skipped, f"{skipped_phase} should have been reused on resume")
            for rerun_phase in ("p5_verify", "p7_figures", "p9_export"):
                self.assertFalse(by_phase[rerun_phase].skipped, f"{rerun_phase} should have executed")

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
            res = PhaseOrchestrator(project, required_phases=CONTRACT_PHASES[:6], config=cfg).run()
            self.assertEqual(res.status, "partial_complete", res.to_dict())
            self.assertEqual(len(strong_calls), 1)
            decisions = read_json(project / "decisions.json")
            self.assertEqual(decisions["p1_b1"], "A hiba növekszik, ahogy a hőmérséklet emelkedik.")
            doc = read_json(project / "project/artifacts/p6_translate/translation.json")
            self.assertEqual(doc["segments"][0]["target_text"],
                             "A hiba növekszik, ahogy a hőmérséklet emelkedik.")
            self.assertFalse((project / "project/review/p6_translate_human_review.tsv").exists())

    def test_strong_model_is_used_for_semantic_judge_and_translator_worker_stays_fast(self):
        from p0_core.llm import build_provider_callables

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

    def test_structural_en_caption_style_cross_ref_matches_hungarian(self):
        from p0_core.quality.structural import StructuralValidator

        validator = StructuralValidator()
        issues = validator.validate_segment(
            "p9_r10",
            "1. Figure: Structure of a neural network (Source: IBM) [4]",
            "1. ábra: Egy neurális hálózat felépítése (Forrás: IBM) [4]",
        )
        self.assertEqual(issues, ())

    def test_p6_failed_strong_fallback_does_not_mutate_decisions_json(self):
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

            def strong(seg, glossary=None):
                return {"text": "A hiba csökken.", "usage": {}}

            def judge(seg):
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
            res = PhaseOrchestrator(project, required_phases=CONTRACT_PHASES[:6], config=cfg).run()
            self.assertEqual(res.status, "validation_failed")
            self.assertEqual(res.failed_phase, "p6_translate")
            self.assertFalse((project / "decisions.json").exists())

    def test_quality_adapter_preserves_supporting_issues_on_parallel_consistency_merge(self):
        from p0_core.quality.models import Category, Detector, MergedQualityIssue, QualityIssue, Severity
        from p0_core.quality.deduplication import deduplicate_issues
        from p0_core.quality.policy import QualityPolicy

        primary = QualityIssue(
            segment_id="s1", category=Category.TERMINOLOGY, subtype="incorrect_domain_term",
            severity=Severity.MAJOR, detector=Detector.DETERMINISTIC_RULE,
            source_span="learning rate", target_span="tanulási sebesség",
            explanation="glossary miss", rule_id="TERM_GLOSSARY_MISS",
        )
        supporting = QualityIssue(
            segment_id="s1", category=Category.TERMINOLOGY, subtype="incorrect_domain_term",
            severity=Severity.MAJOR, detector=Detector.MORPHOLOGICAL_VALIDATOR,
            source_span="learning rate", target_span="tanulási sebesség",
            explanation="morphological miss", rule_id="TERM_GLOSSARY_MISS",
        )
        merged = MergedQualityIssue(primary=primary, supporting=(supporting,))
        remerged = deduplicate_issues([merged.primary, *merged.supporting], QualityPolicy())
        self.assertEqual(len(remerged), 1)
        self.assertEqual(len(remerged[0].supporting), 1)

    def test_p6_sentence_assembly_maps_translation_back_to_tagged_segments(self):
        from p6_translate.implementation import _translate_prose_groups

        pending = [
            (0, {"segment_id": "p1_b1", "page": 1, "kind": "paragraph",
                 "source_text": "This sentence starts on page one and", "bbox": [36, 760, 500, 775]}),
            (1, {"segment_id": "p2_b1", "page": 2, "kind": "paragraph",
                 "source_text": "continues on page two with value 42.", "bbox": [36, 40, 500, 55]}),
            (2, {"segment_id": "p2_b2", "page": 2, "kind": "paragraph",
                 "source_text": "Another sentence 7.", "bbox": [36, 100, 500, 115]}),
        ]
        seen_sources = []

        def translator(seg, glossary):
            source = str(seg.get("source_text") or "")
            seen_sources.append(source)
            if "[[SEG0]]" in source:
                return source.replace("This sentence starts", "Ez a mondat kezdődik").replace(
                    "continues on page two", "folytatódik a kettes oldalon"
                ).replace("Another sentence", "Egy másik mondat")
            return source.replace("Another sentence", "Egy másik mondat")

        targets: list[str | None] = [None, None, None]
        with tempfile.TemporaryDirectory() as td:
            _translate_prose_groups(pending, targets, translator, {}, Path(td), {"provider_max_workers": 2})
        self.assertEqual(len(seen_sources), 2)
        tagged = [source for source in seen_sources if "[[SEG0]]" in source]
        self.assertEqual(len(tagged), 1)
        self.assertIn("[[SEG1]]", tagged[0])
        self.assertIn("Ez a mondat kezdődik", targets[0])
        self.assertIn("folytatódik a kettes oldalon", targets[1])
        self.assertNotIn("[[SEG", targets[0])
        self.assertNotIn("[[SEG", targets[1])
        self.assertEqual(targets[2], "Egy másik mondat 7.")

    def test_p6_sentence_assembly_falls_back_to_individual_when_tags_missing(self):
        from p6_translate.implementation import _translate_prose_groups

        pending = [
            (0, {"segment_id": "a", "page": 1, "kind": "paragraph",
                 "source_text": "First fragment of", "bbox": [36, 36, 500, 50]}),
            (1, {"segment_id": "b", "page": 1, "kind": "paragraph",
                 "source_text": "the same sentence.", "bbox": [36, 55, 500, 69]}),
        ]
        calls = []

        def translator(seg, glossary):
            calls.append(str(seg.get("source_text") or ""))
            return f"HU:{str(seg.get('segment_id') or '')}"

        targets: list[str | None] = [None, None]
        with tempfile.TemporaryDirectory() as td:
            _translate_prose_groups(pending, targets, translator, {}, Path(td), {"provider_max_workers": 2})
        self.assertEqual(len(calls), 3)
        self.assertEqual(targets, ["HU:a", "HU:b"])

    def test_cli_strong_base_url_without_strong_provider_does_not_crash(self):
        args = build_parser().parse_args([
            "run", "--source-pdf", "x.pdf", "--model", "worker-model",
            "--strong-model", "strong-model", "--strong-base-url", "http://localhost:9000/v1",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["llm_strong_provider"], "openai")
        self.assertEqual(cfg["llm_strong_base_url"], "http://localhost:9000/v1")

    def test_budget_request_estimate_masks_base64_image_payload(self):
        from p0_core.budget import with_request_estimate

        big_image = "data:image/png;base64," + ("A" * 500000)
        estimated = with_request_estimate({}, ({"messages": [{"content": big_image}]},))
        self.assertLess(estimated["estimated_input_tokens"], 5000)
        self.assertGreater(estimated["estimated_input_tokens"], 2048)

    def test_structural_subfigure_ref_with_dot_letter_matches(self):
        from p0_core.quality.structural import StructuralValidator

        validator = StructuralValidator()
        issues = validator.validate_segment(
            "s1", "See Figure 1a for details.", "Lásd az 1.a ábrát a részletekért."
        )
        self.assertEqual(issues, ())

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
            with patch("p0_core.publication.publish_project", side_effect=OSError("disk full")):
                result = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(result.status, "validation_failed")
            self.assertEqual(result.failed_phase, "publication")
            self.assertIn("publication_exception",
                          {i.get("code") for i in result.records[-1].issues})
            self.assertEqual(list(project.glob(".results.staging-*")), [])


    def test_review_tsv_joins_all_sentence_proposals_per_segment(self):
        from p0_core.decisions import load_decisions
        from p0_core.review_tsv import REVIEW_TSV_COLUMNS

        header = "\t".join(REVIEW_TSV_COLUMNS)
        rows = [
            ["p1_b1:s1", "p1_b1", "1", "Methods", "First sentence.", "Első mondat.",
             "p6_translate", "needs_review", "semantic_evaluator_issue", "Első mondat javítva."],
            ["p1_b1:s2", "p1_b1", "1", "Methods", "Second sentence.", "Második mondat.",
             "p6_translate", "needs_review", "semantic_evaluator_issue", "Második mondat javítva."],
            ["p2_b1:s1", "p2_b1", "2", "Methods", "Partial.", "Részleges.",
             "p6_translate", "needs_review", "semantic_evaluator_issue", "Részleges javítás."],
            ["p2_b1:s2", "p2_b1", "2", "Methods", "Unedited.", "Szerkesztetlen.",
             "p6_translate", "needs_review", "semantic_evaluator_issue", ""],
        ]
        with tempfile.TemporaryDirectory() as td:
            project = Path(td)
            tsv = project / "reviewed.tsv"
            tsv.write_text(
                "\n".join("\t".join(row) for row in [header.split("\t"), *rows]) + "\n",
                encoding="utf-8",
            )
            (project / "decisions.json").write_text(
                json.dumps({"p1_b1": "Első mondat. Második mondat."}),
                encoding="utf-8",
            )
            decisions = load_decisions(project, {"review_tsv_path": str(tsv)})
        self.assertEqual(
            decisions["p1_b1"],
            "Első mondat javítva. Második mondat javítva.",
        )
        self.assertNotIn("p2_b1", decisions)

    def test_review_tsv_out_of_order_sentence_rows_join_in_sentence_order(self):
        from p0_core.decisions import load_decisions
        from p0_core.review_tsv import REVIEW_TSV_COLUMNS

        header = "\t".join(REVIEW_TSV_COLUMNS)
        rows = [
            ["p1_b1:s2", "p1_b1", "1", "Methods", "Second sentence.", "Második mondat.",
             "p6_translate", "needs_review", "semantic_evaluator_issue", "Második mondat javítva."],
            ["p1_b1:s1", "p1_b1", "1", "Methods", "First sentence.", "Első mondat.",
             "p6_translate", "needs_review", "semantic_evaluator_issue", "Első mondat javítva."],
        ]
        with tempfile.TemporaryDirectory() as td:
            project = Path(td)
            tsv = project / "reviewed.tsv"
            tsv.write_text(
                "\n".join("\t".join(row) for row in [header.split("\t"), *rows]) + "\n",
                encoding="utf-8",
            )
            decisions = load_decisions(project, {"review_tsv_path": str(tsv)})
        self.assertEqual(
            decisions["p1_b1"],
            "Első mondat javítva. Második mondat javítva.",
        )

    def test_review_server_request_snapshots_store_across_workspace_switch(self) -> None:
        from urllib import request as urlrequest

        from review_ui.server import create_server

        def make_project(name: str, count: int) -> tuple[Path, Path]:
            project = tmp / name
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True, exist_ok=True)
            tsv = review_dir / "p6_translate_human_review.tsv"
            header = (
                "alignment_id\tsource_object_ids\tpage\tsection\tsource_text\ttarget_text\t"
                "stage\tqa_status\treview_comment\tproposed_target_text"
            )
            rows = [
                header,
                *[
                    f"s{i}:s1\ts{i}\t1\t\tSource {i}\tTarget {i}\tp6_translate\tneeds_review\tcheck\t"
                    for i in range(1, count + 1)
                ],
            ]
            tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
            return project, tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            proj_a, tsv_a = make_project("a", 2)
            proj_b, tsv_b = make_project("b", 1)
            server = create_server(
                proj_a,
                tsv_path=tsv_a,
                kb_dir=tmp / "kb",
                workspaces_dir=tmp / "workspaces",
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                old_store = server.store
                original_save = old_store.save_proposal
                switched = {"done": False}

                def save_and_switch(alignment_id: str, proposed: str) -> dict[str, object]:
                    result = original_save(alignment_id, proposed)
                    if not switched["done"]:
                        switched["done"] = True
                        server.switch_workspace(proj_b, tsv_b)
                    return result

                old_store.save_proposal = save_and_switch  # type: ignore[method-assign]
                req = urlrequest.Request(
                    f"{base}/api/save",
                    data=json.dumps(
                        {"alignment_id": "s1:s1", "proposed_target_text": "Javított."}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(switched["done"])
                # The in-flight request must finish against the store it started with.
                self.assertEqual(payload["stats"]["total"], 2)
                self.assertEqual(server.store.project, proj_b.resolve())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_upload_job_reports_phase_failure_detail_and_discards_stale_tsv(self) -> None:
        from types import SimpleNamespace

        from p0_core.gates import GateReport
        from p0_core.phase_contract import PhaseResult
        from review_ui.job_runner import UploadJobRunner

        class FakeUuid:
            hex = "jobfixed01"

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            workspaces = tmp / "workspaces"
            runner = UploadJobRunner(workspaces, base_config={"mock_mode": True})
            stale_tsv = workspaces / "doc_jobfixed01" / "project" / "review" / "p6_translate_human_review.tsv"
            stale_tsv.parent.mkdir(parents=True, exist_ok=True)
            stale_tsv.write_text("stale\n", encoding="utf-8")
            gate = GateReport.from_reports(
                "p6_translate",
                {"status": "failed", "passed": False,
                 "issues": [{"code": "translation_provider_missing"}]},
                {"status": "passed", "passed": True, "issues": []},
            )
            failed = PhaseResult(phase="p6_translate", passed=False, gate=gate)
            with patch("review_ui.job_runner.uuid.uuid4", return_value=FakeUuid()), patch(
                "review_ui.job_runner.p6_translate_phase.run", return_value=failed
            ):
                job = runner.submit_upload("doc.md", b"# Title\n\nHello world.")
                deadline = time.monotonic() + 5.0
                final = runner.get_job(job["job_id"])
                while time.monotonic() < deadline and final is not None and final["status"] in {
                    "queued", "ingesting", "translating"
                }:
                    time.sleep(0.02)
                    final = runner.get_job(job["job_id"])
            self.assertIsNotNone(final)
            assert final is not None
            self.assertEqual(final["status"], "failed")
            self.assertEqual(final["stage"], "Translation failed")
            self.assertIn("translation_provider_missing", final["error"])
            self.assertFalse(stale_tsv.exists())

            class FakeOrchestrator:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    pass

                def run(self) -> object:
                    return SimpleNamespace(
                        passed=False,
                        failed_phase="p1_extract",
                        status="validation_failed",
                        records=[
                            SimpleNamespace(
                                phase="p1_extract",
                                issues=[{"code": "PDF_ENCRYPTED"}],
                            )
                        ],
                        results=[],
                    )

            class FakePdfUuid:
                hex = "jobfixed02"

            pdf_runner = UploadJobRunner(tmp / "pdf_workspaces", base_config={"mock_mode": True})
            with patch("review_ui.job_runner.uuid.uuid4", return_value=FakePdfUuid()), patch(
                "review_ui.job_runner.PhaseOrchestrator", FakeOrchestrator
            ):
                pdf_job = pdf_runner.submit_upload("doc.pdf", b"%PDF-1.4\n")
                deadline = time.monotonic() + 5.0
                pdf_final = pdf_runner.get_job(pdf_job["job_id"])
                while time.monotonic() < deadline and pdf_final is not None and pdf_final["status"] in {
                    "queued", "ingesting", "translating"
                }:
                    time.sleep(0.02)
                    pdf_final = pdf_runner.get_job(pdf_job["job_id"])
            self.assertIsNotNone(pdf_final)
            assert pdf_final is not None
            self.assertEqual(pdf_final["status"], "failed")
            self.assertEqual(pdf_final["stage"], "Failed at p1_extract")
            self.assertIn("PDF_ENCRYPTED", pdf_final["error"])

    def test_review_redraft_uses_central_sqlite_fts_examples(self) -> None:
        from p0_core.review_tsv import REVIEW_TSV_COLUMNS
        from review_ui.knowledge_db import KnowledgeDB
        from review_ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "p6_translate_human_review.tsv"
            header = "\t".join(REVIEW_TSV_COLUMNS)
            row = [
                "p1_b1:s1", "p1_b1", "1", "Methods",
                "Regularization reduces variance at the cost of a small bias.",
                "A regularizáció kis elfogultsággal csökkenti a varianciát.",
                "p6_translate", "needs_review", "false_friend", "",
            ]
            tsv.write_text(header + "\n" + "\t".join(row) + "\n", encoding="utf-8")
            kb = KnowledgeDB(
                kb_dir=tmp / "kb",
                learned_jsonl=tmp / "kb" / "learned_v1.jsonl",
            )
            kb.sqlite_store.record_example(
                source_en="Regularization reduces variance at the cost of a small bias.",
                draft_hu="A regularizáció kis elfogultsággal csökkenti a varianciát.",
                approved_hu="A regularizáció kis torzítás árán csökkenti a varianciát.",
                domain="ml",
            )
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=kb)
            captured: dict[str, object] = {}

            def fake_translator(segment: dict[str, object], glossary: object = None) -> str:
                captured["few_shot"] = segment.get("few_shot_examples")
                return "A regularizáció kis torzítás árán csökkenti a varianciát."

            store.redraft_item("p1_b1:s1", fake_translator)
            few_shot = captured.get("few_shot")
            self.assertIsInstance(few_shot, list)
            assert isinstance(few_shot, list)
            self.assertGreaterEqual(len(few_shot), 1)
            self.assertIn("torzítás", few_shot[0]["approved_target"])
            self.assertIn("elfogultsággal", few_shot[0]["rejected_draft"])

    def test_review_export_decisions_sort_sentences_and_map_multi_source_ids(self) -> None:
        from p0_core.review_tsv import REVIEW_TSV_COLUMNS
        from review_ui.knowledge_db import KnowledgeDB
        from review_ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "p6_translate_human_review.tsv"
            rows = [
                ["p1_b1:s2", "p1_b1", "1", "", "Second.", "Második.", "p6_translate",
                 "needs_review", "check", "Második javítva."],
                ["p1_b1:s1", "p1_b1", "1", "", "First.", "Első.", "p6_translate",
                 "needs_review", "check", "Első javítva."],
                ["p2_b1:s1", "p2_b1,p2_b2", "2", "", "Shared.", "Közös.", "p6_translate",
                 "needs_review", "check", "Közös javítva."],
            ]
            tsv.write_text(
                "\t".join(REVIEW_TSV_COLUMNS) + "\n"
                + "\n".join("\t".join(r) for r in rows) + "\n",
                encoding="utf-8",
            )
            store = ReviewStore(
                project,
                tsv_path=tsv,
                knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"),
            )
            store.export_decisions_json()
            decisions = json.loads((project / "decisions.json").read_text(encoding="utf-8"))
            self.assertEqual(decisions["p1_b1"], "Első javítva. Második javítva.")
            self.assertEqual(decisions["p2_b1"], "Közös javítva.")
            self.assertEqual(decisions["p2_b2"], "Közös javítva.")

    def test_knowledge_store_closes_connection_after_context(self) -> None:
        import sqlite3

        from p0_core.knowledge_home import KnowledgeStore

        with tempfile.TemporaryDirectory() as td:
            store = KnowledgeStore(Path(td) / "knowledge.sqlite3")
            with store._connect() as conn:
                self.assertEqual(conn.execute("SELECT 1").fetchone()[0], 1)
            with self.assertRaises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")

    def test_benchmark_cache_closes_connection_after_context(self) -> None:
        import sqlite3

        from benchmarks.cache import BenchmarkCache

        with tempfile.TemporaryDirectory() as td:
            cache = BenchmarkCache(Path(td) / "cache.sqlite3")
            with cache._connect() as conn:
                self.assertEqual(conn.execute("SELECT 1").fetchone()[0], 1)
            with self.assertRaises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")

    def test_p6_translate_opens_knowledge_store_once_per_run(self) -> None:
        from p0_core.knowledge_home import KnowledgeStore as RealKnowledgeStore
        from p0_core.io_utils import write_json
        from p6_translate.implementation import translate

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            p3_dir = project / "project" / "artifacts" / "p3_document"
            p3_dir.mkdir(parents=True)
            write_json(
                p3_dir / "document_model.json",
                {
                    "schema_version": 1,
                    "source_sha256": "abc123",
                    "page_count": 1,
                    "pages": [
                        {
                            "page": 1,
                            "width": 595.0,
                            "height": 842.0,
                            "objects": [
                                {
                                    "id": "p1_b1",
                                    "kind": "paragraph",
                                    "section": "Methods",
                                    "text": "The first sample sentence.",
                                    "bbox": [36.0, 36.0, 500.0, 100.0],
                                    "reading_order": 1,
                                },
                                {
                                    "id": "p1_b2",
                                    "kind": "paragraph",
                                    "section": "Methods",
                                    "text": "The second sample sentence.",
                                    "bbox": [36.0, 110.0, 500.0, 180.0],
                                    "reading_order": 2,
                                },
                            ],
                        }
                    ],
                },
            )
            kb_dir = tmp / "kb"
            RealKnowledgeStore(kb_dir / "knowledge.sqlite3")
            out_dir = tmp / "out"
            out_dir.mkdir()
            init_calls: list[str] = []

            class CountingKnowledgeStore(RealKnowledgeStore):
                def __init__(self, *args: object, **kwargs: object) -> None:
                    init_calls.append(str(args[0]) if args else "")
                    super().__init__(*args, **kwargs)

            with patch("p0_core.knowledge_home.KnowledgeStore", CountingKnowledgeStore):
                result = translate(
                    project,
                    out_dir,
                    {
                        "mock_mode": True,
                        "kb_dir": str(kb_dir),
                        "max_repair_attempts": 0,
                    },
                )
            self.assertTrue(result["passed"])
            self.assertEqual(len(init_calls), 1)

    def test_knowledge_store_relock_preserves_contrastive_draft(self) -> None:
        from p0_core.knowledge_home import KnowledgeStore

        with tempfile.TemporaryDirectory() as td:
            store = KnowledgeStore(Path(td) / "knowledge.sqlite3")
            store.record_example(
                source_en="Regularization reduces variance.",
                draft_hu="A regularizáció növeli a varianciát.",
                approved_hu="A regularizáció csökkenti a varianciát.",
                domain="ml",
                trust_tier=1,
            )
            action = store.record_examples_batch(
                [{
                    "source_en": "Regularization reduces variance.",
                    "approved_hu": "A regularizáció csökkenti a varianciát.",
                    "draft_hu": "",
                    "domain": "ml",
                    "trust_tier": 1,
                }],
                default_trust_tier=1,
            )
            self.assertEqual(action["updated"], 1)
            hits = store.retrieve_few_shot(
                "Regularization reduces variance.",
                domain="ml",
                max_examples=3,
                include_rejected=True,
            )
            self.assertEqual(hits[0]["approved_target"], "A regularizáció csökkenti a varianciát.")
            self.assertEqual(hits[0].get("rejected_draft"), "A regularizáció növeli a varianciát.")

    def test_review_finalize_preserves_contrastive_draft_in_kb(self) -> None:
        from p0_core.io_utils import write_json
        from p0_core.review_tsv import write_review_tsv
        from review_ui.knowledge_db import KnowledgeDB
        from review_ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            p3_dir = project / "project" / "artifacts" / "p3_document"
            p6_dir = project / "project" / "artifacts" / "p6_translate"
            for directory in (review_dir, p3_dir, p6_dir):
                directory.mkdir(parents=True)
            write_json(p3_dir / "document_model.json", {
                "schema_version": 1,
                "pages": [{
                    "page": 1,
                    "width": 595.0,
                    "height": 842.0,
                    "objects": [{"id": "p1_b2", "kind": "paragraph", "text": "Beta."}],
                }],
            })
            write_json(p6_dir / "translation.json", {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {},
                "segments": [{
                    "segment_id": "p1_b2",
                    "page": 1,
                    "section": "S",
                    "source_text": "Beta.",
                    "target_text": "Beta rossz.",
                    "glossary_hits": {},
                }],
            })
            tsv_path = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv_path,
                [{
                    "segment_id": "p1_b2",
                    "page": 1,
                    "section": "S",
                    "source_text": "Beta.",
                    "target_text": "Beta rossz.",
                    "proposed_target_text": "Beta helyes.",
                }],
                "p6_translate",
                {"p1_b2": ("needs_review", "polarity")},
            )
            store = ReviewStore(
                project,
                tsv_path=tsv_path,
                knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"),
            )
            result = store.finalize_and_export()
            self.assertTrue(result["exported"])
            hits = store.knowledge_db.sqlite_store.retrieve_few_shot(
                "Beta.", domain="ml", max_examples=3, include_rejected=True
            )
            self.assertEqual(hits[0]["approved_target"], "Beta helyes.")
            self.assertEqual(hits[0].get("rejected_draft"), "Beta rossz.")

    def test_review_redraft_and_propagate_use_tracked_callable_logging(self) -> None:
        from p0_core.review_tsv import REVIEW_TSV_COLUMNS
        from review_ui.knowledge_db import KnowledgeDB
        from review_ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "p6_translate_human_review.tsv"
            rows = [
                ["p1_b1:s1", "p1_b1", "1", "Methods", "Regularization reduces variance.",
                 "A regularizáció növeli a varianciát.", "p6_translate", "needs_review",
                 "polarity", ""],
                ["p2_b1:s1", "p2_b1", "2", "Methods", "Regularization reduces variance greatly.",
                 "A regularizáció nagymértékben növeli a varianciát.", "p6_translate",
                 "needs_review", "polarity", ""],
            ]
            tsv.write_text(
                "\t".join(REVIEW_TSV_COLUMNS) + "\n"
                + "\n".join("\t".join(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            store = ReviewStore(
                project,
                tsv_path=tsv,
                knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"),
            )

            def fake_translator(segment: object, glossary: object = None) -> dict[str, object]:
                return {
                    "text": "A regularizáció csökkenti a varianciát.",
                    "usage": {
                        "input_tokens": 12,
                        "output_tokens": 7,
                        "cost_usd": 0.001,
                        "provider": "fake",
                        "model": "fake-m",
                    },
                }

            store.redraft_item(
                "p1_b1:s1", fake_translator,
                config={"run_id": "review-tracked", "budget_usd": 10.0},
            )
            usage = aggregate_api_usage(project, run_id="review-tracked")
            self.assertEqual(usage["provider_calls"], 1)
            self.assertEqual(usage["input_tokens"], 12)
            self.assertEqual(usage["output_tokens"], 7)
            self.assertEqual(usage["by_phase"]["review_redraft"]["calls"], 1)

            prop = store.propagate_fixes(
                source_alignment_id="p1_b1:s1",
                translator_fn=fake_translator,
                config={"run_id": "prop-tracked", "budget_usd": 10.0},
            )
            self.assertEqual(prop["redrafted_count"], 1)
            prop_usage = aggregate_api_usage(project, run_id="prop-tracked")
            self.assertEqual(prop_usage["by_phase"]["review_redraft"]["calls"], 1)

    def test_cli_strong_config_inherits_main_custom_endpoint_when_same_provider(self) -> None:
        args = build_parser().parse_args([
            "run", "--source-pdf", "x.pdf", "--model", "worker-model",
            "--provider", "openai", "--base-url", "http://localhost:9000/v1",
            "--api-key-env", "CUSTOM_KEY", "--strong-model", "strong-model",
            "--strong-api", "chat",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["llm_strong_provider"], "openai")
        self.assertEqual(cfg["llm_strong_base_url"], "http://localhost:9000/v1")
        self.assertEqual(cfg["llm_strong_api_key_env"], "CUSTOM_KEY")
        self.assertEqual(cfg["llm_strong_api"], "chat")

    def test_review_server_cli_exposes_strong_and_provider_options(self) -> None:
        from p0_core.llm import build_provider_config
        from review_ui.server import build_parser as build_review_parser
        from review_ui.server import create_server

        args = build_review_parser().parse_args([
            "--model", "worker-model", "--provider", "openai",
            "--base-url", "http://localhost:9000/v1", "--api-key-env", "MY_KEY",
            "--api", "responses", "--service-tier", "default", "--effort", "high",
            "--strong-model", "strong-model", "--strong-provider", "openrouter",
            "--strong-api-key-env", "STRONG_KEY", "--strong-api", "chat",
        ])
        cfg = build_provider_config(args)
        self.assertEqual(cfg["llm_model"], "worker-model")
        self.assertEqual(cfg["llm_provider"], "openai")
        self.assertEqual(cfg["llm_base_url"], "http://localhost:9000/v1")
        self.assertEqual(cfg["llm_api_key_env"], "MY_KEY")
        self.assertEqual(cfg["llm_api"], "responses")
        self.assertEqual(cfg["llm_service_tier"], "default")
        self.assertEqual(cfg["llm_effort"], "high")
        self.assertEqual(cfg["llm_strong_model"], "strong-model")
        self.assertEqual(cfg["llm_strong_provider"], "openrouter")
        self.assertEqual(cfg["llm_strong_base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(cfg["llm_strong_api_key_env"], "STRONG_KEY")
        self.assertEqual(cfg["llm_strong_api"], "chat")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            server = create_server(
                tmp / "proj",
                kb_dir=tmp / "kb",
                pipeline_config=cfg,
                host="127.0.0.1",
                port=0,
            )
            try:
                self.assertEqual(server.pipeline_config["kb_dir"], str(tmp / "kb"))
                self.assertEqual(server.pipeline_config["llm_strong_model"], "strong-model")
                self.assertEqual(server.pipeline_config["llm_api_key_env"], "MY_KEY")
                self.assertEqual(server.job_runner._base_config["llm_strong_model"], "strong-model")
            finally:
                server.server_close()


    def test_hungarian_ordinal_cross_refs_and_non_prefix_negation_do_not_false_flag(self):
        from p0_core.quality.structural import StructuralValidator
        from p0_core.semantic_qa import evaluate_semantic_qa, negation_mismatch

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

    def test_prose_group_merges_few_shot_examples_across_members(self):
        from p6_translate.prose_groups import translate_prose_groups

        pending = [
            (0, {
                "segment_id": "s1", "page": 1, "kind": "paragraph",
                "source_text": "First part of",
                "few_shot_examples": [{"source_text": "Ex 1", "approved_target": "Példa 1"}],
            }),
            (1, {
                "segment_id": "s2", "page": 1, "kind": "paragraph",
                "source_text": "the sentence.",
                "few_shot_examples": [{"source_text": "Ex 2", "approved_target": "Példa 2"}],
            }),
        ]
        seen: list[list[dict[str, str]]] = []

        def fake_translate(seg, glossary):
            seen.append(list(seg.get("few_shot_examples") or []))
            return "[[SEG0]]Első rész[[/SEG0]] [[SEG1]]a mondatból.[[/SEG1]]"

        targets: list[str | None] = [None, None]
        with tempfile.TemporaryDirectory() as td:
            translate_prose_groups(
                pending, targets, fake_translate, {}, Path(td), {"few_shot_max_examples": 3},
            )
        self.assertEqual(len(seen), 1)
        self.assertEqual([e["source_text"] for e in seen[0]], ["Ex 1", "Ex 2"])

    def test_promote_auto_resolves_clean_pending_row_for_finalize_export(self):
        from p0_core.io_utils import write_json
        from p0_core.review_tsv import write_review_tsv
        from review_ui.knowledge_db import KnowledgeDB
        from review_ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            p3_dir = project / "project" / "artifacts" / "p3_document"
            p6_dir = project / "project" / "artifacts" / "p6_translate"
            for d in (review_dir, p3_dir, p6_dir):
                d.mkdir(parents=True)
            write_json(p3_dir / "document_model.json", {
                "schema_version": 1,
                "pages": [{
                    "page": 1, "width": 595.0, "height": 842.0,
                    "objects": [{"id": "p1_b1", "kind": "paragraph", "text": "The learning rate is 0.01."}],
                }],
            })
            seg = {
                "segment_id": "p1_b1", "page": 1, "section": "S",
                "source_text": "The learning rate is 0.01.",
                "target_text": "A tanulási sebesség 0,01.",
                "glossary_hits": {},
            }
            write_json(p6_dir / "translation.json", {
                "source_language": "en", "target_language": "hu", "glossary": {}, "segments": [seg],
            })
            tsv = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(tsv, [seg], "p6_translate", {"p1_b1": ("needs_review", "TERM_GLOSSARY_MISS")})

            kb = KnowledgeDB(kb_dir=tmp / "kb")
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=kb)
            kb.promote_variant("learning rate", "tanulási sebesség", domain="ml")
            reval = store.revalidate_pending(mark_clean_resolved=True)
            self.assertEqual(reval["now_clean_ids"], ["p1_b1:s1"])

            exp = store.finalize_and_export()
            self.assertTrue(exp["exported"])
            self.assertTrue((project / "results" / "summary.json").is_file())
            self.assertTrue((project / "results" / "summary.md").is_file())
            self.assertIn("summary.json", {f["name"] for f in exp["files"]})

    def test_mock_studio_upload_ignores_placeholder_translation_fidelity_issues(self):
        import threading

        from review_ui.server import create_server

        source = (
            "# Draft\n\n"
            "See Fig. 1 and equation (9). Non-linear units are not zero.\n"
        ).encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            server = create_server(
                project,
                kb_dir=tmp / "kb",
                workspaces_dir=tmp / "workspaces",
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                import base64
                from urllib import request as urlrequest

                req = urlrequest.Request(
                    f"{base}/api/upload",
                    data=json.dumps({
                        "filename": "draft.md",
                        "content_base64": base64.b64encode(source).decode("ascii"),
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    job = json.loads(resp.read().decode("utf-8"))
                deadline = time.monotonic() + 10.0
                final = job
                while time.monotonic() < deadline:
                    with urlrequest.urlopen(f"{base}/api/job/{job['job_id']}") as resp:
                        final = json.loads(resp.read().decode("utf-8"))
                    if final["status"] in {"ready_for_review", "failed"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(final["status"], "ready_for_review", final)
                self.assertTrue(Path(final["tsv_path"]).is_file())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


    def test_p9_export_and_publication_produce_valid_target_docx(self):
        from p0_core.multiformat_ingest import ingest_to_document_model
        from p9_export import build_validator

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
            p9_dir = project / "project" / "artifacts" / "p9_export"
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
            invalid_rep = build_validator.validate({
                "doc": {"pages": [{"page": 1, "width": 595.0, "height": 842.0, "objects": []}]},
                "docx_path": bad_docx,
                "pdf_mode": "not_requested",
                "pdf_status": "not_requested",
            })
            self.assertFalse(invalid_rep["passed"])
            self.assertIn("invalid_target_docx", {i["code"] for i in invalid_rep["issues"]})

    def test_p6_translate_repairs_defective_table_cell(self):
        from p0_core.io_utils import write_json
        from p0_core.phase_contract import PhaseRequest
        from p0_core.phase_helpers import commit_phase_result, staging_phase_dir
        from p6_translate.phase import phase as p6_phase

        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            gate_path = project / "project" / "logs" / "gate_manifest.json"
            staged_p3 = staging_phase_dir(project, "r1", "p3_document")
            model_path = staged_p3 / "document_model.json"
            write_json(model_path, {
                "schema_version": 1,
                "phase": "p3_document",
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
                phase="p3_document",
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
                phase="p6_translate",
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
                (project / "project" / "artifacts" / "p6_translate" / "translation.json")
                .read_text(encoding="utf-8")
            )
            seg = trans["segments"][0]
            self.assertEqual(seg["target_table"]["rows"][0][0], "pontosság 95,5%")
            self.assertIn("95,5%", seg["target_text"])

    def test_review_server_idle_startup_has_no_default_tsv(self):
        import threading
        from urllib.request import urlopen

        from review_ui.server import create_server

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            srv = create_server(
                project=None,
                kb_dir=tmp_path / "kb",
                workspaces_dir=tmp_path / "workspaces",
                port=0,
            )
            self.assertIsNone(srv.store.project)
            self.assertIsNone(srv.store.tsv_path)
            self.assertFalse((tmp_path / "workspaces" / "default").exists())
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}/api/queue"
                with urlopen(url, timeout=5) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(payload["workspace_loaded"])
                self.assertEqual(payload["tsv_path"], "")
                self.assertEqual(payload["items"], [])
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)


    def test_promote_does_not_auto_resolve_semantic_failures(self) -> None:
        from p0_core.review_tsv import write_review_tsv
        from review_ui.knowledge_db import KnowledgeDB
        from review_ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "p6_translate_human_review.tsv"
            seg = {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "Methods",
                "source_text": "Increasing regularization decreases variance.",
                "target_text": "A regularizáció növelése növeli a varianciát.",
            }
            write_review_tsv(
                tsv,
                [seg],
                "p6_translate",
                {"p1_b1": ("needs_review", "semantic_evaluator_issue")},
            )
            kb = KnowledgeDB(kb_dir=tmp / "kb")
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=kb)
            kb.promote_glossary("variance", "variancia", domain="ml")
            reval = store.revalidate_pending(mark_clean_resolved=True)
            self.assertEqual(reval["now_clean_ids"], [])
            self.assertEqual(reval["still_failing_count"], 1)
            rows = store.read_rows()
            self.assertEqual(rows[0]["proposed_target_text"], "")

    def test_markdown_validator_accepts_escaped_table_pipes_and_newlines(self) -> None:
        from p9_export.markdown_export import render_markdown
        from p9_export.md_validator import _validate_markdown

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

    def test_openai_responses_preserves_reasoning_effort_in_provider_callables(self) -> None:
        from p0_core.llm import build_provider_callables

        seen_payloads: list[dict[str, object]] = []

        def fake_transport(payload: dict[str, object]) -> dict[str, object]:
            seen_payloads.append(dict(payload))
            return {
                "status": "completed",
                "output": [{"content": [{"type": "output_text", "text": "Fordítás"}]}],
                "usage": {"input_tokens": 5, "output_tokens": 3},
            }

        providers = build_provider_callables({
            "llm_provider": "openai",
            "llm_api": "responses",
            "llm_model": "gpt-5-mini",
            "llm_effort": "low",
            "llm_transport": fake_transport,
        })
        providers["translator"]({"source_text": "Hello"}, {})
        self.assertEqual(seen_payloads[0].get("reasoning"), {"effort": "low"})

    def test_review_download_json_has_utf8_mime_and_security_headers(self) -> None:
        import threading
        from urllib.request import urlopen

        from review_ui.server import create_server

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            (project / "results").mkdir(parents=True)
            (project / "results" / "summary.json").write_text('{"ok": true}', encoding="utf-8")
            srv = create_server(project, kb_dir=tmp / "kb", port=0)
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}/api/download/summary.json"
                with urlopen(url, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Content-Type"), "application/json; charset=utf-8")
                    self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                    self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
                    self.assertEqual(resp.read(), b'{"ok": true}')
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_knowledge_import_jsonl_respects_argument_trust_tier_and_coerces_invalid_rows(self) -> None:
        from p0_core.knowledge_home import KnowledgeStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            jsonl = tmp / "in.jsonl"
            rows = [
                {
                    "source_en": "A clean sentence about regularization.",
                    "approved_hu": "Egy tiszta mondat a regularizációról.",
                    "trust_tier": 3,
                    "domain": "ml",
                },
                {
                    "source_en": "Another sentence with invalid tier.",
                    "approved_hu": "Egy másik mondat érvénytelen szinttel.",
                    "trust_tier": "bad",
                    "domain": "ml",
                },
            ]
            jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            store = KnowledgeStore(tmp / "knowledge.sqlite3")
            count = store.import_jsonl(jsonl, trust_tier=1)
            self.assertEqual(count, 2)
            stats = store.stats()
            self.assertEqual(stats["by_tier"]["tier_1_human"], 2)
            self.assertEqual(stats["by_tier"]["tier_3_bulk"], 0)

            res = store.record_examples_batch([{
                "source_en": "Bad tier row should not roll back the batch.",
                "approved_hu": "A hibás szint ne dobja vissza a köteget.",
                "trust_tier": "bad",
                "domain": "ml",
            }], default_trust_tier=2)
            self.assertEqual(res["added"], 1)

    def test_finalize_digital_export_blocks_deterministic_qa_regression(self):
        from p0_core.io_utils import write_json
        from p0_core.knowledge_home import KnowledgeStore, resolve_knowledge_db_path
        from p0_core.review_tsv import write_review_tsv
        from review_ui.knowledge_db import KnowledgeDB
        from review_ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            p3_dir = project / "project" / "artifacts" / "p3_document"
            p6_dir = project / "project" / "artifacts" / "p6_translate"
            for directory in (review_dir, p3_dir, p6_dir):
                directory.mkdir(parents=True)
            write_json(p3_dir / "document_model.json", {
                "schema_version": 1,
                "pages": [{
                    "page": 1,
                    "width": 595.0,
                    "height": 842.0,
                    "objects": [{
                        "id": "p1_b1",
                        "kind": "paragraph",
                        "text": "The model uses 16 GB of memory.",
                    }],
                }],
            })
            write_json(p6_dir / "translation.json", {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {},
                "segments": [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "The model uses 16 GB of memory.",
                    "target_text": "A modell 32 GB memóriát használ.",
                    "glossary_hits": {},
                }],
            })
            tsv_path = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv_path,
                [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "The model uses 16 GB of memory.",
                    "target_text": "A modell 32 GB memóriát használ.",
                    "proposed_target_text": "A modell 32 GB memóriát használ.",
                    "glossary_hits": {},
                }],
                "p6_translate",
                {"p1_b1": ("needs_review", "numeric_mismatch")},
            )
            kb_dir = tmp / "kb"
            store = ReviewStore(
                project,
                tsv_path=tsv_path,
                knowledge_db=KnowledgeDB(kb_dir=kb_dir),
            )
            with self.assertRaises(ValueError) as ctx:
                store.finalize_and_export()
            message = str(ctx.exception)
            self.assertIn("deterministic QA", message)
            self.assertIn("p1_b1", message)
            self.assertIn("numeric_mismatch", message)
            self.assertFalse((project / "results" / "target.docx").exists())
            self.assertFalse((project / "results").exists())
            store_db = resolve_knowledge_db_path({"kb_dir": str(kb_dir)})
            self.assertEqual(KnowledgeStore(store_db).stats()["by_tier"]["tier_1_human"], 0)

    def test_review_server_rejects_invalid_utf8_and_bad_integer_params(self):
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen

        from review_ui.server import create_server

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            srv = create_server(
                project=None,
                kb_dir=tmp / "kb",
                workspaces_dir=tmp / "workspaces",
                translator_fn=lambda *_a, **_k: "Fordítás",
                port=0,
            )
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{srv.server_port}"

            def post_expect_400(path: str, data: bytes) -> dict[str, object]:
                req = Request(
                    f"{base}{path}",
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    urlopen(req, timeout=5)
                except HTTPError as exc:
                    try:
                        self.assertEqual(exc.code, 400)
                        return json.loads(exc.read().decode("utf-8"))
                    finally:
                        exc.close()
                self.fail(f"Expected HTTP 400 for {path}")

            try:
                utf8_err = post_expect_400("/api/save", b"\xff\xfe")
                self.assertIn("UTF-8", str(utf8_err.get("error") or ""))

                redraft_err = post_expect_400(
                    "/api/redraft",
                    json.dumps({"alignment_id": "x", "max_examples": "many"}).encode("utf-8"),
                )
                self.assertIn("max_examples", str(redraft_err.get("error") or ""))

                propagate_err = post_expect_400(
                    "/api/propagate",
                    json.dumps({"alignment_id": "x", "max_items": ["bad"]}).encode("utf-8"),
                )
                self.assertIn("max_items", str(propagate_err.get("error") or ""))
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)


    def test_p6_qa_skips_llm_semantic_eval_for_human_overridden_segments(self) -> None:
        from p6_translate.qa import evaluate as p6_qa_evaluate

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

    def test_export_decisions_json_removes_cleared_proposals(self) -> None:
        from p0_core.review_tsv import write_review_tsv
        from review_ui.knowledge_db import KnowledgeDB
        from review_ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{"segment_id": "p1_b1", "page": 1, "section": "S", "source_text": "Src.", "target_text": "Draft."}],
                "p6_translate",
                {"p1_b1": ("needs_review", "check")},
            )
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"))
            store.save_proposal("p1_b1:s1", "Javított.")
            store.export_decisions_json()
            self.assertEqual(read_json(project / "decisions.json").get("p1_b1"), "Javított.")

            store.save_proposal("p1_b1:s1", "")
            store.export_decisions_json()
            self.assertNotIn("p1_b1", read_json(project / "decisions.json"))

    def test_finalize_digital_export_uses_translation_glossary(self) -> None:
        from p0_core.io_utils import write_json
        from p0_core.review_tsv import write_review_tsv
        from review_ui.knowledge_db import KnowledgeDB
        from review_ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            p3_dir = project / "project" / "artifacts" / "p3_document"
            p6_dir = project / "project" / "artifacts" / "p6_translate"
            for directory in (review_dir, p3_dir, p6_dir):
                directory.mkdir(parents=True)
            source = "The learning rate is 0.01."
            target = "A sebesség 0,01."
            write_json(p3_dir / "document_model.json", {
                "schema_version": 1,
                "pages": [{
                    "page": 1, "width": 595.0, "height": 842.0,
                    "objects": [{"id": "p1_b1", "kind": "paragraph", "text": source}],
                }],
            })
            write_json(p6_dir / "translation.json", {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {"learning rate": "tanulási sebesség"},
                "segments": [{
                    "segment_id": "p1_b1", "page": 1, "section": "S",
                    "source_text": source, "target_text": target, "glossary_hits": {},
                }],
            })
            tsv = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{
                    "segment_id": "p1_b1", "page": 1, "section": "S",
                    "source_text": source, "target_text": target,
                    "proposed_target_text": target, "glossary_hits": {},
                }],
                "p6_translate",
                {"p1_b1": ("needs_review", "TERM_GLOSSARY_MISS")},
            )
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"))
            with self.assertRaises(ValueError) as ctx:
                store.finalize_and_export()
            self.assertIn("glossary_term_missing", str(ctx.exception))
            self.assertFalse((project / "results").exists())

    def test_p6_table_segment_routes_to_human_review_and_override_clears_stale_target_table(self) -> None:
        from p0_core.io_utils import write_json
        from p6_translate.implementation import translate
        from p8_proofread.implementation import proofread
        from p9_export.markdown_export import render_markdown

        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            p3_dir = project / "project/artifacts/p3_document"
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
            out_p6 = project / "project/artifacts/p6_translate"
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
            review_tsv = project / "project/review/p6_translate_human_review.tsv"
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

            out_p8 = project / "project/artifacts/p8_proofread"
            out_p8.mkdir(parents=True)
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

    def test_benchmark_metrics_severity_requires_at_least_expected_severity(self) -> None:
        from benchmarks.metrics import _defect_matches
        from benchmarks.schema import RecordedIssue

        expected = {"category": "accuracy", "severity": "critical", "span_hu": "hiba"}
        minor = RecordedIssue(
            segment_id="seg_1_target",
            category="accuracy",
            subtype="minor_issue",
            severity="minor",
            detector="deterministic_rule",
            source_span="",
            target_span="hiba",
            explanation="minor issue at hiba",
        )
        critical = RecordedIssue(
            segment_id="seg_1_target",
            category="accuracy",
            subtype="critical_issue",
            severity="critical",
            detector="deterministic_rule",
            source_span="",
            target_span="hiba",
            explanation="critical issue at hiba",
        )
        self.assertFalse(_defect_matches(expected, minor))
        self.assertTrue(_defect_matches(expected, critical))


    def test_p5_verify_skips_raw_tex_math_for_vector_fallback_equations(self) -> None:
        from p5_verify.implementation import _math_verification

        objects = [
            {"id": "p1_eq1", "kind": "equation", "text": "Fraction $\\frac{a}{b} = c$"},
        ]
        tex = "% PAGE 1\n% OBJ p1_eq1\n\\includegraphics{assets/p1_eq1_vector.pdf}\n"
        eq_ids, missing_math = _math_verification(tex, objects)
        self.assertEqual(eq_ids, {"p1_eq1"})
        self.assertEqual(missing_math, [])

    def test_layout_adapter_catches_clipped_short_equation(self) -> None:
        from p0_core.layout_adapter import validate_pdf_layout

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

    def test_extract_protected_tokens_handles_escaped_dollar_in_display_math(self) -> None:
        from p0_core.pre_translation import extract_protected_tokens

        tokens = extract_protected_tokens(r"Total is $$\text{USD } \$5 + x$$ here.")
        math_tokens = [t for t in tokens if t["kind"] == "math_display"]
        self.assertEqual(len(math_tokens), 1)
        self.assertEqual(math_tokens[0]["token"], r"$$\text{USD } \$5 + x$$")
        self.assertEqual([t for t in tokens if t["kind"] == "math_inline"], [])

    def test_p1_extract_and_vector_crop_handle_nonzero_page_origin(self) -> None:
        from p0_core.layout_render import crop_vector_pdf, pdf_text_lines_with_text, pdf_vector_rules
        from p1_extract.implementation import extract_document

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf = root / "cropped.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=600, height=800)
            page.set_cropbox(pymupdf.Rect(100, 150, 500, 700))
            page.insert_text((140, 210), "Fraction x + y = 1")
            page.draw_line(pymupdf.Point(140, 215), pymupdf.Point(210, 215))
            doc.save(str(pdf))
            doc.close()

            project = root / "proj"
            out_dir = root / "p1_out"
            out_dir.mkdir(parents=True)
            res = extract_document(project, out_dir, pdf, {})
            self.assertTrue(res["passed"], res)

            page_doc = res["doc"]["pages"][0]
            self.assertEqual(page_doc["width"], 400.0)
            self.assertEqual(page_doc["height"], 550.0)
            block = page_doc["blocks"][0]
            self.assertGreaterEqual(block["bbox"][0], 0.0)
            self.assertLessEqual(block["bbox"][2], 400.0)
            self.assertTrue(block["has_math"])
            self.assertEqual(block["horizontal_rule_count"], 1)

            lines = pdf_text_lines_with_text(pdf, 1)
            self.assertEqual(len(lines), 1)
            self.assertGreaterEqual(lines[0][0][0], 0.0)
            self.assertEqual(len(pdf_vector_rules(pdf, 1)), 1)

            vec_out = root / "eq_vec.pdf"
            self.assertTrue(crop_vector_pdf(pdf, 1, block["bbox"], vec_out))
            with pymupdf.open(str(vec_out)) as clipped:
                self.assertIn("Fraction", clipped[0].get_text())

    def test_rotated_and_cropped_pdf_coordinates_consistent_across_p1_p2_p3(self) -> None:
        from p0_core.page_strategy import analyze_page
        from p1_extract.implementation import extract_document
        from p2_vision.implementation import run_vision
        from p3_document.implementation import build_document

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
            p1_out = project / "project/artifacts/p1_extract"
            p2_out = project / "project/artifacts/p2_vision"
            p3_out = project / "project/artifacts/p3_document"
            for d in (p1_out, p2_out, p3_out):
                d.mkdir(parents=True)

            r1 = extract_document(project, p1_out, pdf, {})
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

    def test_p7_figures_handles_rotated_embedded_image_and_strict_label_containment(self) -> None:
        from p0_core.io_utils import sha256_bytes
        from p7_figures.implementation import _embedded_native_labels, translate_images

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            project = root / "proj"
            p1_assets = project / "project/artifacts/p1_extract/assets"
            p5_locked = project / "project/artifacts/p5_verify/locked"
            p6_dir = project / "project/artifacts/p6_translate"
            for d in (p1_assets, p5_locked, p6_dir):
                d.mkdir(parents=True)

            img_doc = pymupdf.open()
            img_page = img_doc.new_page(width=200, height=100)
            img_page.draw_rect(pymupdf.Rect(0, 0, 100, 100), color=(1, 0, 0), fill=(1, 0, 0))
            img_page.draw_rect(pymupdf.Rect(100, 0, 200, 100), color=(0, 0, 1), fill=(0, 0, 1))
            raw_png_bytes = img_doc[0].get_pixmap(dpi=72).tobytes("png")
            img_doc.close()

            digest = sha256_bytes(raw_png_bytes)
            (p1_assets / f"{digest[:16]}.png").write_bytes(raw_png_bytes)
            (project / "project/artifacts/p1_extract/extracted.json").write_text(
                json.dumps({
                    "pages": [{
                        "page": 1,
                        "rotation": 90,
                        "origin": [0.0, 0.0],
                        "origin_normalized": True,
                        "blocks": [
                            {"id": "p1_b_protrude", "text": "Protruding text", "bbox": [120, 100, 165, 120]},
                        ],
                    }]
                }),
                encoding="utf-8",
            )
            (project / "project/artifacts/p5_verify/source_lock.json").write_text(
                json.dumps({"lock_id": "L1"}), encoding="utf-8",
            )
            (p5_locked / "document_model.json").write_text(
                json.dumps({
                    "page_count": 1,
                    "pages": [{
                        "page": 1,
                        "width": 500.0,
                        "height": 700.0,
                        "assets": [{
                            "id": "p1_img1",
                            "kind": "image",
                            "source_phase": "p1_extract",
                            "source_file": f"{digest[:16]}.png",
                            "sha256": digest,
                            "bbox": [50.0, 50.0, 150.0, 250.0],
                        }],
                        "objects": [{
                            "id": "p1_f1",
                            "kind": "figure",
                            "text": "Fig 1",
                            "bbox": [50.0, 50.0, 150.0, 250.0],
                            "labels": [{"label_id": "p1_f1_l1", "text": "Signal", "bbox": [60.0, 70.0, 140.0, 95.0]}],
                        }],
                    }],
                }),
                encoding="utf-8",
            )
            (p6_dir / "context.json").write_text(json.dumps({"glossary": {}}), encoding="utf-8")

            self.assertEqual(
                _embedded_native_labels(
                    "p1_f1",
                    [50.0, 50.0, 150.0, 250.0],
                    [{"id": "p1_b_protrude", "text": "Protruding text", "bbox": [120, 100, 165, 120]}],
                    [],
                ),
                [],
            )

            out_dir = project / "p7_out"
            out_dir.mkdir()
            res = translate_images(project, out_dir, {"mock_mode": True})
            self.assertTrue(res["passed"], res)
            self.assertEqual(res["fit_failures"], [])
            rendered_png = out_dir / "figures/p1_f1.png"
            self.assertTrue(rendered_png.is_file())
            with pymupdf.open(str(rendered_png)) as out_pdf:
                pix = out_pdf[0].get_pixmap()
                self.assertGreater(pix.height, pix.width)


    def test_markdown_and_docx_preserve_two_column_reading_order_and_equations(self) -> None:
        import zipfile
        from p0_core.docx_export import render_docx_bytes
        from p9_export.markdown_export import render_markdown
        from p9_export.md_validator import _validate_markdown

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


    def test_hungarian_stem_lengthening_and_plural_english_glossary_matching(self) -> None:
        from p0_core.quality.morphology import DeterministicHungarianAnalyzer, strip_hungarian_suffixes
        from p0_core.quality.terminology import TerminologyValidator
        from p0_core.quality.terminology_kb import FalseFriendEntry, GlossaryEntry, TerminologyKnowledgeBase

        self.assertEqual(strip_hungarian_suffixes("rátával"), "ráta")
        self.assertEqual(strip_hungarian_suffixes("hibát"), "hiba")
        self.assertEqual(strip_hungarian_suffixes("korszakában"), "korszak")

        kb = TerminologyKnowledgeBase(
            glossary=(
                GlossaryEntry("learning rate", "tanulási ráta", "ml"),
                GlossaryEntry("neural network", "neurális hálózat", "ml"),
            ),
            false_friends=(
                FalseFriendEntry(
                    "bias", "elfogultság", "eltolási paraméter",
                    context_keywords=("neural", "layer"), domain="ml",
                ),
            ),
        )
        validator = TerminologyValidator(kb, analyzer=DeterministicHungarianAnalyzer(), domain="ml")

        ok_issues = validator.validate_segment(
            "s1",
            "We train neural networks with a small learning rate.",
            "Kis tanulási rátával tanítjuk a neurális hálózatokat.",
        )
        self.assertEqual(ok_issues, ())

        miss_issues = validator.validate_segment(
            "s2",
            "Deep neural networks generalize well.",
            "A mély modellek jól általánosítanak.",
        )
        self.assertEqual({i.rule_id for i in miss_issues}, {"TERM_GLOSSARY_MISS"})

        distant_ctx = validator.validate_segment(
            "s3",
            "Historical dataset bias leads to unfair hiring outcomes in practice. "
            + ("This socio-technical auditing observation applies broadly across institutions. " * 2)
            + "Separately, each neural layer applies an activation.",
            "A történeti adathalmazok elfogultsága igazságtalan felvételi eredményekhez vezet a gyakorlatban. "
            + ("Ez a társadalmi-technikai auditálási megfigyelés széles körben érvényes az intézményekben. " * 2)
            + "Külön, minden egyes réteg aktivációt alkalmaz.",
        )
        self.assertNotIn("TERM_FALSE_FRIEND", {i.rule_id for i in distant_ctx})


    def test_reflow_two_column_page_with_full_width_title_does_not_overlap_columns(self) -> None:
        from p0_core.layout_adapter import validate_pdf_layout
        from p0_core.tex_utils import compile_tex_to_pdf
        from p9_export.reflow_latex import render_target_latex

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
            ok, err = compile_tex_to_pdf(tex_path, pdf_path, out_dir)
            if ok:
                layout = validate_pdf_layout(pdf_path, doc)
                self.assertEqual(layout["issues"], [])

    def test_pdf_verifier_symbol_counts_accepts_ascii_minus_for_unicode_minus(self) -> None:
        from p9_export.pdf_verifier import _symbol_counts

        self.assertEqual(_symbol_counts("a − b = c"), _symbol_counts("a - b = c"))
        self.assertNotEqual(_symbol_counts("10⁻³"), _symbol_counts("10³"))


    def test_cli_headless_propagate_forwards_fixes_and_auto_applies_clean(self) -> None:
        from p0_core.cli import main as cli_main
        from p0_core.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            p6_dir = project / "project" / "artifacts" / "p6_translate"
            review_dir.mkdir(parents=True)
            p6_dir.mkdir(parents=True)

            segments = [
                {
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "Regularization reduces variance with small bias.",
                    "target_text": "A regularizáció kis elfogultsággal csökkenti a varianciát.",
                    "proposed_target_text": "A regularizáció kis torzítással csökkenti a varianciát.",
                },
                {
                    "segment_id": "p2_b1",
                    "page": 2,
                    "section": "Results",
                    "source_text": "L2 regularization reduces variance with small bias.",
                    "target_text": "Az L2 regularizáció kis elfogultsággal csökkenti a varianciát.",
                },
            ]
            tsv = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv,
                segments,
                "p6_translate",
                {"p1_b1": ("needs_review", "false_friend"), "p2_b1": ("needs_review", "false_friend")},
            )
            (p6_dir / "translation.json").write_text(
                json.dumps({"source_language": "en", "target_language": "hu", "glossary": {}, "segments": segments}),
                encoding="utf-8",
            )

            with patch(
                "p0_core.cli.build_provider_callables",
                return_value={"translator": lambda seg, g=None: "Az L2 regularizáció kis torzítással csökkenti a varianciát."},
            ):
                rc = cli_main([
                    "propagate",
                    "--project", str(project),
                    "--kb-dir", str(tmp / "kb"),
                    "--model", "fake-model",
                    "--propagate-from", "p1_b1:s1",
                    "--propagate-term", "bias",
                    "--auto-apply-clean",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            updated_tsv = tsv.read_text(encoding="utf-8")
            self.assertIn("Az L2 regularizáció kis torzítással csökkenti a varianciát.", updated_tsv)

    def test_cli_headless_promote_adds_rules_and_revalidates_workspace(self) -> None:
        from p0_core.cli import main as cli_main
        from p0_core.quality import TerminologyKnowledgeBase
        from p0_core.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kb_dir = tmp / "kb"
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)

            tsv = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "The learning rate is 0.01.",
                    "target_text": "A tanulási sebesség 0,01.",
                }],
                "p6_translate",
                {"p1_b1": ("needs_review", "TERM_GLOSSARY_MISS")},
            )

            rc1 = cli_main([
                "promote",
                "--kb-dir", str(kb_dir),
                "--project", str(project),
                "--promote-kind", "variant",
                "--source-term", "learning rate",
                "--target-term", "tanulási sebesség",
                "--domain", "ml",
                "--revalidate",
                "--json",
            ])
            self.assertEqual(rc1, 0)
            self.assertIn("A tanulási sebesség 0,01.", tsv.read_text(encoding="utf-8").splitlines()[1].split("\t")[-1])

            rc2 = cli_main([
                "promote",
                "--kb-dir", str(kb_dir),
                "--promote-kind", "false_friend",
                "--source-term", "bias",
                "--forbidden-term", "elfogultság",
                "--target-term", "torzítás",
                "--context-keywords", "variance,estimator",
                "--domain", "ml",
                "--json",
            ])
            self.assertEqual(rc2, 0)
            kb = TerminologyKnowledgeBase.from_directory(kb_dir / "terminology")
            self.assertTrue(
                any(ff.source_term == "bias" and ff.forbidden_hu == "elfogultság" and ff.preferred_hu == "torzítás"
                    for ff in kb.false_friends)
            )

    def test_cli_headless_redraft_uses_kb_and_auto_applies_clean(self) -> None:
        from p0_core.cli import main as cli_main
        from p0_core.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)

            tsv = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "The model uses 16 GB of memory.",
                    "target_text": "A modell 32 GB memóriát használ.",
                }],
                "p6_translate",
                {"p1_b1": ("needs_review", "numeric_mismatch")},
            )

            with patch(
                "p0_core.cli.build_provider_callables",
                return_value={"translator": lambda seg, g=None: "A modell 16 GB memóriát használ."},
            ):
                rc = cli_main([
                    "redraft",
                    "--project", str(project),
                    "--kb-dir", str(tmp / "kb"),
                    "--model", "fake-model",
                    "--redraft-id", "p1_b1:s1",
                    "--auto-apply-clean",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            saved_line = tsv.read_text(encoding="utf-8").splitlines()[1]
            self.assertTrue(saved_line.endswith("\tA modell 16 GB memóriát használ."))
            cand_path = review_dir / "p6_translate_candidates.json"
            self.assertTrue(cand_path.is_file())
            cands = json.loads(cand_path.read_text(encoding="utf-8"))
            self.assertEqual(cands["p1_b1:s1"][0]["label"], "Live Redraft (KB)")

    def test_cli_headless_queue_and_show_inspect_tsv_and_candidates(self) -> None:
        import contextlib
        from p0_core.cli import main as cli_main
        from p0_core.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)

            tsv = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [
                    {
                        "segment_id": "p1_b1",
                        "page": 1,
                        "section": "Methods",
                        "source_text": "The model uses 16 GB of memory.",
                        "target_text": "A modell 32 GB memóriát használ.",
                    },
                    {
                        "segment_id": "p1_b2",
                        "page": 1,
                        "section": "Methods",
                        "source_text": "Dropout reduces overfitting.",
                        "target_text": "A dropout csökkenti a túltanulást.",
                        "proposed_target_text": "A dropout csökkenti a túltanulást.",
                    },
                ],
                "p6_translate",
                {"p1_b1": ("needs_review", "numeric_mismatch"), "p1_b2": ("passed", "")},
            )
            (review_dir / "p6_translate_candidates.json").write_text(
                json.dumps({"p1_b1:s1": [{"label": "Strong Model", "text": "A modell 16 GB memóriát használ."}]}),
                encoding="utf-8",
            )

            buf_q = io.StringIO()
            with contextlib.redirect_stdout(buf_q):
                rc_q = cli_main(["queue", "--project", str(project), "--kb-dir", str(tmp / "kb"), "--status", "pending", "--json"])
            self.assertEqual(rc_q, 0)
            q_payload = json.loads(buf_q.getvalue())
            self.assertEqual(q_payload["total"], 2)
            self.assertEqual(q_payload["pending"], 1)
            self.assertEqual(q_payload["filtered_count"], 1)
            self.assertEqual(q_payload["items"][0]["alignment_id"], "p1_b1:s1")

            buf_s = io.StringIO()
            with contextlib.redirect_stdout(buf_s):
                rc_s = cli_main(["show", "--project", str(project), "--kb-dir", str(tmp / "kb"), "--show", "p1_b1:s1", "--json"])
            self.assertEqual(rc_s, 0)
            item_payload = json.loads(buf_s.getvalue())
            self.assertEqual(item_payload["alignment_id"], "p1_b1:s1")
            self.assertEqual(len(item_payload["candidates"]), 2)

    def test_cli_end_to_end_headless_docx_review_and_export_lifecycle(self) -> None:
        import contextlib
        import zipfile
        from p0_core.cli import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kb_dir = tmp / "kb"
            project = tmp / "ws_docx"
            docx_path = tmp / "input.docx"
            doc_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://openxmlformats.org">'
                '<w:body><w:p><w:r><w:t>The model uses 16 GB of memory.</w:t></w:r></w:p></w:body></w:document>'
            )
            with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("word/document.xml", doc_xml)

            with patch(
                "p0_core.cli.build_provider_callables",
                return_value={"translator": lambda seg, g=None: "A modell 32 GB memóriát használ."},
            ):
                rc_run = cli_main([
                    "run", "--source", str(docx_path), "--project", str(project),
                    "--kb-dir", str(kb_dir), "--model", "fake-model", "--json",
                ])
            self.assertEqual(rc_run, 1)

            self.assertEqual(
                cli_main([
                    "validate", "--project", str(project), "--kb-dir", str(kb_dir),
                    "--alignment-id", "p1_b1:s1", "--draft-text", "A modell 32 GB memóriát használ.",
                ]),
                1,
            )
            self.assertEqual(
                cli_main([
                    "validate", "--project", str(project), "--kb-dir", str(kb_dir),
                    "--alignment-id", "p1_b1:s1", "--draft-text", "A modell 16 GB memóriát használ.",
                ]),
                0,
            )

            self.assertEqual(
                cli_main([
                    "save", "--project", str(project), "--kb-dir", str(kb_dir),
                    "--alignment-id", "p1_b1:s1", "--proposal", "A modell 16 GB memóriát használ.",
                ]),
                0,
            )
            buf_kb = io.StringIO()
            with contextlib.redirect_stdout(buf_kb):
                self.assertEqual(cli_main(["kb-stats", "--kb-dir", str(kb_dir), "--json"]), 0)
            self.assertEqual(json.loads(buf_kb.getvalue())["counts"]["sqlite_examples"], 1)

            self.assertEqual(cli_main(["export-decisions", "--project", str(project), "--kb-dir", str(kb_dir)]), 0)
            self.assertTrue((project / "decisions.json").is_file())

            self.assertEqual(cli_main(["export", "--project", str(project), "--kb-dir", str(kb_dir)]), 0)
            self.assertTrue((project / "results" / "target.docx").is_file())
            self.assertTrue((project / "results" / "target.md").is_file())

    def test_cli_export_passes_pdf_mode_and_archived_source_pdf_for_pdf_workspace(self) -> None:
        from p0_core.cli import main as cli_main
        from p0_core.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "ws_pdf"
            p1_dir = project / "project" / "artifacts" / "p1_extract"
            p5_dir = project / "project" / "artifacts" / "p5_verify"
            review_dir = project / "project" / "review"
            for d in (p1_dir, p5_dir, review_dir):
                d.mkdir(parents=True)

            archived_pdf = p1_dir / "source.pdf"
            archived_pdf.write_bytes(MINIMAL_PDF)
            (p5_dir / "source_lock.json").write_text("{}", encoding="utf-8")
            tsv = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "Original value 42.",
                    "target_text": "Eredeti érték 42.",
                    "proposed_target_text": "Eredeti érték 42.",
                }],
                "p6_translate",
                {"p1_b1": ("passed", "")},
            )

            captured_cfg: dict[str, object] = {}

            def fake_finalize(self, *, pipeline_config=None):
                captured_cfg.update(pipeline_config or {})
                return {
                    "exported": True, "mode": "full_pipeline",
                    "results_dir": str(project / "results"), "locked_examples": 1, "files": [],
                }

            with patch("review_ui.store.ReviewStore.finalize_and_export", fake_finalize):
                rc = cli_main([
                    "export",
                    "--project", str(project),
                    "--kb-dir", str(tmp / "kb"),
                    "--pdf-mode", "required",
                    "--mock-mode",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(captured_cfg.get("pdf_mode"), "required")
            self.assertEqual(captured_cfg.get("source_pdf"), str(archived_pdf.resolve()))

    def test_cli_headless_md_txt_docx_mock_run_exports_and_export_only(self) -> None:
        import zipfile
        from p0_core.cli import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            samples = tmp / "samples"
            samples.mkdir()
            md = samples / "notes.md"
            md.write_text("# Notes\n\nRegularization reduces variance.\n", encoding="utf-8")
            txt = samples / "notes.txt"
            txt.write_text("The model uses 16 GB of memory.\n", encoding="utf-8")
            docx = samples / "notes.docx"
            doc_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://openxmlformats.org"><w:body>'
                '<w:p><w:r><w:t>Dropout reduces overfitting.</w:t></w:r></w:p>'
                '</w:body></w:document>'
            )
            with zipfile.ZipFile(docx, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("word/document.xml", doc_xml)
            kb = tmp / "kb"
            for source in (md, txt, docx):
                project = tmp / f"ws_{source.suffix.lstrip('.')}"
                rc = cli_main([
                    "run", "--source", str(source), "--project", str(project),
                    "--kb-dir", str(kb), "--mock-mode", "--json",
                ])
                self.assertEqual(rc, 0, source)
                for name in ("target.md", "source.md", "target.docx", "final_approved.tsv"):
                    self.assertTrue((project / "results" / name).is_file(), (source, name))

    def test_cli_parser_top_level_source_and_tex_flags(self) -> None:
        parser = build_parser(prog="python -m p0_core")
        args = parser.parse_args([
            "--source", "doc.md", "--mock-mode",
            "--target-pdf-engine", "xelatex", "--tex-engine", "xelatex",
            "--tex-timeout-s", "180",
            "--kb-dir", "kb_custom", "--terminology-dir", "term_custom",
            "--learned-jsonl", "learned_custom.jsonl",
        ])
        self.assertEqual(args.command, "run")
        cfg = build_config(args)
        self.assertEqual(cfg["source_pdf"], "doc.md")
        self.assertEqual(cfg["target_pdf_engine"], "xelatex")
        self.assertEqual(cfg["tex_engine"], "xelatex")
        self.assertEqual(cfg["tex_timeout_s"], 180.0)
        self.assertEqual(cfg["kb_dir"], "kb_custom")
        self.assertEqual(cfg["terminology_dir"], "term_custom")
        self.assertEqual(cfg["learned_jsonl"], "learned_custom.jsonl")


    def test_cli_top_level_export_only_and_module_entrypoint(self) -> None:
        import subprocess
        import sys
        from p0_core.cli import main as cli_main

        proc = subprocess.run(
            [sys.executable, "-m", "p0_core", "--help"],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("python -m p0_core", proc.stdout)
        self.assertIn("--export-only", proc.stdout)
        self.assertIn("kb-stats", proc.stdout)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "ws_md"
            source = tmp / "sample.md"
            source.write_text("# Notes\n\nRegularization reduces variance.\n", encoding="utf-8")
            kb = tmp / "kb"
            self.assertEqual(
                cli_main([
                    "--source", str(source), "--project", str(project),
                    "--kb-dir", str(kb), "--mock-mode", "--json",
                ]),
                0,
            )
            tsv = project / "project" / "review" / "p6_translate_human_review.tsv"
            if not tsv.is_file():
                tsv = project / "project" / "artifacts" / "p6_translate" / "review.tsv"
            self.assertTrue(tsv.is_file())
            for name in ("target.md", "summary.json"):
                (project / "results" / name).unlink()
            self.assertEqual(
                cli_main([
                    "--project", str(project), "--review-tsv", str(tsv),
                    "--kb-dir", str(kb), "--export-only", "--mock-mode", "--json",
                ]),
                0,
            )
            self.assertTrue((project / "results" / "target.md").is_file())
            self.assertTrue((project / "results" / "summary.json").is_file())


    def test_mock_mode_proofread_skips_placeholder_glossary_fidelity(self) -> None:
        from p8_proofread.qa import evaluate as p8_qa_evaluate
        from p8_proofread.validator import validate as p8_validate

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


if __name__ == "__main__":
    unittest.main()
