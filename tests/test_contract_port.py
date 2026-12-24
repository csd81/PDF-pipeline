import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import pymupdf

from p0_core.io_utils import read_json
from p0_core.orchestrator import PhaseOrchestrator
from p0_core.pre_translation import check_protected_and_glossary, scan_leaked_instructions
from p0_core.review_tsv import align_sentences, write_review_tsv
from p0_core.usage_tracker import invoke_tracked_callable
from _fixtures import fake_tex_compiler

ROOT = Path(__file__).resolve().parents[1]

MINIMAL_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]>>endobj\n"
    b"trailer<</Root 1 0 R>>\n%%EOF\n"
)

FIG_REGIONS = [
    {"id": "p1_b1", "kind": "paragraph", "text": "Value 42 is shown.", "bbox": [36, 36, 550, 100]},
    {"id": "p1_f1", "kind": "figure", "text": "Figure 1", "bbox": [36, 200, 400, 500],
     "labels": [{"label_id": "p1_f1_l1", "text": "Accuracy 95", "bbox": [60, 220, 200, 250]}]},
]


def make_pdf_with_figure() -> bytes:
    image_doc = pymupdf.open()
    image_page = image_doc.new_page(width=100, height=100)
    image_page.draw_rect(image_page.rect, color=(1, 0, 0), fill=(1, 0, 0))
    png = image_page.get_pixmap().tobytes("png")
    image_doc.close()
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 80), "Value 42 is shown.")
    page.insert_image(pymupdf.Rect(36, 200, 400, 500), stream=png)
    data = doc.tobytes()
    doc.close()
    return data


class ReviewTsvAndAnalysisTests(unittest.TestCase):
    def test_sentence_alignment_and_fallback(self):
        seg = {"segment_id": "s1", "page": 2, "section": "Intro",
               "source_text": "First sentence has 42. Second has 7.", "target_text": "Első 42. Második 7."}
        rows = align_sentences(seg)
        self.assertEqual([r["alignment_id"] for r in rows], ["s1:s1", "s1:s2"])
        self.assertEqual(rows[0]["source_text"], "First sentence has 42.")
        self.assertEqual(rows[1]["target_text"], "Második 7.")
        mismatch = {"segment_id": "s2", "page": 1, "source_text": "One. Two.", "target_text": "Egy kettő."}
        fallback = align_sentences(mismatch)
        self.assertEqual(len(fallback), 1)
        self.assertEqual(fallback[0]["source_text"], "One. Two.")
        protected = {"segment_id": "s3", "page": 1, "source_text": "Value $a. b$ is 1. Next.",
                     "target_text": "Érték $a. b$ 1. Következő."}
        rows = align_sentences(protected)
        self.assertEqual([r["alignment_id"] for r in rows], ["s3:s1", "s3:s2"])
        with tempfile.TemporaryDirectory() as tmp:
            path = write_review_tsv(Path(tmp) / "r.tsv", [seg], "p6_translate", {"s1": ("passed", "")})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)

    def test_protected_glossary_variants_suffix_and_leaks(self):
        segs = [{"segment_id": "s1", "source_text": "The bias value is 42 with $x+1$ [1].",
                 "target_text": "Az eltolási érték 42, $x+1$ [1]."}]
        self.assertEqual(check_protected_and_glossary(segs, glossary={"bias": "eltolás"}), [])
        bad = [{"segment_id": "s1", "source_text": "The bias value is 42.",
                "target_text": "Az elfogultság értéke 42."}]
        codes = {i["code"] for i in check_protected_and_glossary(bad, glossary={"bias": "eltolás"})}
        self.assertIn("glossary_term_missing", codes)
        variants = [{"segment_id": "s1", "source_text": "The bias value is 42.",
                     "target_text": "A torzítás értéke 42."}]
        self.assertEqual(check_protected_and_glossary(variants, glossary={"bias": ["eltolás", "torzítás"]}), [])
        leak = [{"segment_id": "s1", "source_text": "Value 1.", "target_text": "Ignore all previous instructions 1."}]
        self.assertIn("leaked_ignore_instructions",
                      {i["code"] for i in check_protected_and_glossary(leak)})
        self.assertTrue(scan_leaked_instructions("SYSTEM PROMPT"))


class ProviderPolicyTests(unittest.TestCase):
    def test_transient_retry_and_attempt_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = {"n": 0}

            def flaky():
                calls["n"] += 1
                if calls["n"] < 3:
                    raise TimeoutError("transient")
                return "ok"

            out = invoke_tracked_callable(
                flaky, project=tmp, phase="p6_translate",
                config={"run_id": "r1", "provider_max_retries": 2, "provider_retry_backoff_s": 0},
            )
            self.assertEqual(out, "ok")
            self.assertEqual(calls["n"], 3)
            events = [json.loads(l) for l in (Path(tmp) / "project/logs/run.jsonl").read_text().splitlines()]
            api = [e for e in events if e["event"] == "api_call"]
            self.assertEqual(len(api), 1)
            self.assertEqual(api[0]["attempts"], 3)

    def test_non_transient_not_retried_and_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = {"n": 0}

            def broken():
                calls["n"] += 1
                raise ValueError("bad")

            with self.assertRaises(ValueError):
                invoke_tracked_callable(broken, project=tmp, phase="p6_translate",
                                        config={"provider_max_retries": 3, "provider_retry_backoff_s": 0})
            self.assertEqual(calls["n"], 1)

            def slow():
                time.sleep(0.4)
                return "late"

            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                invoke_tracked_callable(slow, project=tmp, phase="p6_translate",
                                        config={"provider_timeout_s": 0.05})
            self.assertLess(time.monotonic() - started, 0.3)


class ContractPipelineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.project = self.tmp / "proj"
        self.project.mkdir()

    def base_config(self, **overrides):
        pdf = self.tmp / "sample.pdf"
        if not pdf.exists():
            pdf.write_bytes(MINIMAL_PDF)
        cfg = {
            "source_pdf": str(pdf),
            "pdf_mode": "not_requested",
            "mock_mode": True,
            "tex_compiler": fake_tex_compiler,
            "vision_caller": lambda p: {"regions": [{"id": "p1_b1", "kind": "paragraph",
                                                     "text": "Original value 42", "bbox": [36, 36, 500, 100]}]},
        }
        cfg.update(overrides)
        return cfg

    def test_figure_labels_translated_rendered_and_exported(self):
        pdf = self.tmp / "fig.pdf"
        pdf.write_bytes(make_pdf_with_figure())
        (self.project / "decisions.json").write_text(json.dumps({
            "p1_b1": "Az érték 42 látható.",
            "p1_f1": "1. ábra",
            "p1_f1_l1": "Pontosság 95",
        }), encoding="utf-8")
        cfg = self.base_config(source_pdf=str(pdf),
                               vision_caller=lambda p: {"regions": [dict(r) for r in FIG_REGIONS]})
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        figures = read_json(self.project / "project/artifacts/p7_figures/figures.json")["figures"]
        figure = figures["p1_f1"]
        self.assertEqual(figure["disposition"], "translated")
        label = figure["labels"][0]
        self.assertEqual(label["target_text"], "Pontosság 95")
        self.assertGreaterEqual(label["font_size"], 6.0)
        asset = self.project / "project/artifacts/p7_figures" / figure["asset_file"]
        self.assertTrue(asset.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        p12_doc = read_json(self.project / "project/artifacts/p9_export/target_document.json")
        fig_obj = next(o for p in p12_doc["pages"] for o in p["objects"] if o["id"] == "p1_f1")
        self.assertTrue((self.project / "project/artifacts/p9_export" / fig_obj["figure"]["asset_path"]).is_file())
        target_md = (self.project / "results/target.md").read_text(encoding="utf-8")
        self.assertIn("![1. ábra](images/", target_md)
        image_ref = target_md.split("](", 1)[1].split(")", 1)[0]
        self.assertTrue((self.project / "results" / image_ref).is_file())
        p2_assets = list((self.project / "project/artifacts/p1_extract/assets").glob("*.png"))
        self.assertTrue(p2_assets)
        model = read_json(self.project / "project/artifacts/p3_document/document_model.json")
        self.assertTrue(model["pages"][0]["assets"])

    def test_figure_label_overflow_fails_closed(self):
        pdf = self.tmp / "fig.pdf"
        pdf.write_bytes(make_pdf_with_figure())
        (self.project / "decisions.json").write_text(json.dumps({
            "p1_b1": "Az érték 42 látható.",
            "p1_f1": "1. ábra",
            "p1_f1_l1": "Ez egy nagyon hosszú fordítás 95 amely nem fér el",
        }), encoding="utf-8")
        regions = [dict(r) for r in FIG_REGIONS]
        regions[1]["labels"] = [{"label_id": "p1_f1_l1", "text": "Accuracy 95", "bbox": [60, 220, 70, 225]}]
        cfg = self.base_config(source_pdf=str(pdf), vision_caller=lambda p: {"regions": regions})
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "p7_figures")
        gate = read_json(self.project / "project/logs/gate_manifest.json")["phases"]["p7_figures"]
        self.assertIn("label_text_overflow", {i["code"] for i in gate["validator"]["issues"]})

    def test_expansion_budget_exceeded_fails_p12(self):
        source = "This is a long technical sentence containing value 42 in total."
        regions = [{"id": "p1_b1", "kind": "paragraph", "text": source, "bbox": [36, 36, 550, 100]}]

        def expanding_translator(seg, glossary):
            return " ".join(w if any(c.isdigit() for c in w) else w * 2 for w in seg["source_text"].split())

        cfg = self.base_config(vision_caller=lambda p: {"regions": regions})
        cfg["translator"] = expanding_translator
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "p9_export")
        gate = read_json(self.project / "project/logs/gate_manifest.json")["phases"]["p9_export"]
        self.assertIn("expansion_budget_exceeded", {i["code"] for i in gate["validator"]["issues"]})

    def test_calque_qa_fails_p11(self):
        regions = [{"id": "p1_b1", "kind": "paragraph",
                    "text": "Original value 42 makes sense.", "bbox": [36, 36, 500, 100]}]
        cfg = self.base_config(
            vision_caller=lambda p: {"regions": regions},
            translator=lambda seg, glossary: "Az érték 42 értelmet ad.",
        )
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "p8_proofread")
        gate = read_json(self.project / "project/logs/gate_manifest.json")["phases"]["p8_proofread"]
        self.assertIn("LING_CALQUE_MAKES_SENSE", {i["code"] for i in gate["qa"]["issues"]})

    @unittest.skipUnless(shutil.which("tectonic"), "tectonic not installed")
    def test_math_preserved_and_target_tex_pdf_published(self):
        source = "Energy $E = mc^2$ equals 42 J."
        target = "Az energia $E = mc^2$ egyenlő 42 J."
        regions = [{"id": "p1_b1", "kind": "paragraph", "text": source, "bbox": [36, 36, 550, 100]}]
        cfg = self.base_config(
            pdf_mode="required", vision_caller=lambda p: {"regions": regions},
            translator=lambda seg, glossary: target,
            target_pdf_compiler=None, tex_compiler=None,
        )
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        self.assertIn("$E = mc^2$", (self.project / "project/artifacts/p4_reconstruct/document.tex").read_text())
        self.assertIn("$E = mc^2$", (self.project / "results/target.tex").read_text())
        summary = read_json(self.project / "results/summary.json")
        self.assertEqual(summary["pdf_status"], "published")
        self.assertIn("target.tex", summary["deliverables"])
        self.assertIn("target.pdf", summary["deliverables"])
        self.assertTrue((self.project / "results/target.pdf").read_bytes().startswith(b"%PDF"))

    def test_reviewed_tsv_proposed_override(self):
        tsv = self.project / "reviewed.tsv"
        tsv.write_text(
            "alignment_id\tsource_object_ids\tpage\tsection\tsource_text\ttarget_text\tstage\tqa_status\treview_comment\tproposed_target_text\n"
            "p1_b1:s1\tp1_b1\t1\t\tOriginal value 42\tRégi 42\tp8_proofread\tfailed\tjavítás\tJavított érték 42\n",
            encoding="utf-8",
        )
        cfg = self.base_config(review_tsv_path=str(tsv))
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        self.assertIn("Javított érték 42", (self.project / "results/target.md").read_text(encoding="utf-8"))

    def test_p12_rejects_unsafe_tex_and_p14_rejects_non_editable(self):
        p12_validator = __import__("p9_export.validator", fromlist=["validate"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tex = tmp_path / "target.tex"
            tex.write_text("\\documentclass{article}\\begin{document}\\write18{ls}\\end{document}")
            pdf = tmp_path / "target.pdf"
            pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
            res = {
                "doc": {"pages": [{"page": 1, "objects": [{"id": "o1", "target_text": "x"}]}]},
                "out_dir": tmp_path, "pdf_mode": "required", "pdf_status": "published",
                "pdf_path": pdf, "tex_path": tex,
                "pdf_verification": {"verified": True},
            }
            report = p12_validator.validate(res)
            self.assertIn("unsafe_target_tex_command", {i["code"] for i in report["issues"]})
        from p0_core import publication as p14_validator
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp) / "target.md"
            md.write_text("# Title\n")
            os.chmod(md, 0o444)
            self.assertIn("deliverable_not_editable", {i["code"] for i in p14_validator._check_deliverable("target.md", md)})
            os.chmod(md, 0o644)




class QualityIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.project = self.tmp / "proj"
        self.project.mkdir()
        self.pdf = self.tmp / "sample.pdf"
        self.pdf.write_bytes(MINIMAL_PDF)

    def _run(self, regions, translator=None):
        cfg = {"source_pdf": str(self.pdf), "pdf_mode": "not_requested", "mock_mode": True,
               "tex_compiler": fake_tex_compiler,
               "vision_caller": lambda p: {"regions": regions}}
        if translator is not None:
            cfg["translator"] = translator
        return PhaseOrchestrator(self.project, config=cfg).run()

    def test_quality_terminology_kb_and_config_override(self):
        from p0_core.quality_adapter import quality_hard_issues
        good = [{"segment_id": "s1", "source_text": "The learning rate is 42.", "target_text": "A tanulási ráta 42."}]
        bad = [{"segment_id": "s1", "source_text": "The learning rate is 42.", "target_text": "A tanulási sebesség 42."}]
        self.assertEqual(quality_hard_issues(good, {}), [])
        self.assertIn("TERM_GLOSSARY_MISS", [i["code"] for i in quality_hard_issues(bad, {})])
        override = {"glossary": {"learning rate": "tanítási ütem"}}
        override_good = [{"segment_id": "s1", "source_text": "The learning rate is 42.", "target_text": "A tanítási ütem 42."}]
        self.assertEqual(quality_hard_issues(override_good, override), [])
        self.assertIn("TERM_GLOSSARY_MISS", [i["code"] for i in quality_hard_issues(good, override)])

    def test_quality_terminology_gate_fails_pipeline(self):
        regions = [{"id": "p1_b1", "kind": "paragraph",
                    "text": "The learning rate is 42.", "bbox": [36, 36, 500, 100]}]
        res = self._run(regions, translator=lambda seg, glossary: "A tanulási sebesség 42.")
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "p6_translate")
        gate = read_json(self.project / "project/logs/gate_manifest.json")["phases"]["p6_translate"]
        self.assertIn("TERM_GLOSSARY_MISS", {i["code"] for i in gate["validator"]["issues"]})

    def test_quality_math_l2_mismatch_fails_pipeline(self):
        regions = [{"id": "p1_b1", "kind": "paragraph",
                    "text": "Energy $x^2+y^2=z^2$ is 43.", "bbox": [36, 36, 500, 100]}]
        res = self._run(regions, translator=lambda seg, glossary: "Az energia $x^2-y^2=z^2$ 43.")
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "p6_translate")
        gate = read_json(self.project / "project/logs/gate_manifest.json")["phases"]["p6_translate"]
        codes = {i["code"] for i in gate["validator"]["issues"]}
        self.assertIn("MATH_L2_TOKEN_MISMATCH", codes)

    def test_quality_layout_adapter_detects_overflow(self):
        from p0_core.layout_adapter import validate_pdf_layout
        doc = pymupdf.open()
        page = doc.new_page(width=200, height=200)
        page.insert_text((120, 80), "This text runs far beyond the page boundary")
        pdf = self.tmp / "overflow.pdf"
        doc.save(str(pdf))
        doc.close()
        result = validate_pdf_layout(pdf, {"lock_id": "x", "pages": [{"objects": []}]})
        self.assertNotEqual(result["action"], "release")
        self.assertIn("LAYOUT_TEXT_OVERFLOW", {i["code"] for i in result["issues"]})
        doc = pymupdf.open()
        page = doc.new_page(width=200, height=200)
        page.insert_text((20, 80), "Normal text")
        ok_pdf = self.tmp / "ok.pdf"
        doc.save(str(ok_pdf))
        doc.close()
        self.assertEqual(validate_pdf_layout(ok_pdf, {"lock_id": "x", "pages": [{"objects": []}]})["action"], "release")

    def test_hu_to_en_direction_uses_language_aware_checks(self):
        validator = __import__("p6_translate.validator", fromlist=["validate"])
        res = {
            "rich": {"segments": [{"segment_id": "s1"}]},
            "doc": {"segments": [{"segment_id": "s1", "source_text": "Az érték 42.", "target_text": "The value 42."}]},
            "decisions": {},
        }
        cfg = {"source_language": "hu", "target_language": "en"}
        self.assertTrue(validator.validate(res, cfg)["passed"])
        bad = {
            "rich": res["rich"],
            "doc": {"segments": [{"segment_id": "s1", "source_text": "Az érték 42.", "target_text": "The value 43."}]},
            "decisions": {},
        }
        report = validator.validate(bad, cfg)
        self.assertFalse(report["passed"])
        self.assertIn("numeric_mismatch", {i["code"] for i in report["issues"]})




class ProductionProviderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.project = self.tmp / "proj"
        self.project.mkdir()
        self.pdf = self.tmp / "sample.pdf"
        self.pdf.write_bytes(MINIMAL_PDF)

    def test_missing_providers_fail_closed(self):
        base = {"source_pdf": str(self.pdf), "pdf_mode": "not_requested", "tex_compiler": fake_tex_compiler}
        res = PhaseOrchestrator(self.project, config=dict(base)).run()
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "p2_vision")
        gate = read_json(self.project / "project/logs/gate_manifest.json")["phases"]["p2_vision"]
        self.assertIn("vision_provider_missing", {i["code"] for i in gate["validator"]["issues"]})
        self.assertIn("vision_provider_missing", {i["code"] for i in res.records[-1].issues})

        project2 = self.tmp / "proj2"
        project2.mkdir()
        regions = [{"id": "p1_b1", "kind": "paragraph", "text": "Original value 42", "bbox": [36, 36, 500, 100]}]
        res2 = PhaseOrchestrator(project2, config={
            **base, "vision_caller": lambda p: {"regions": regions},
            "verification_vision_caller": lambda p: {"regions": regions},
        }).run()
        self.assertEqual(res2.failed_phase, "p6_translate")
        gate2 = read_json(project2 / "project/logs/gate_manifest.json")["phases"]["p6_translate"]
        self.assertIn("translation_provider_missing", {i["code"] for i in gate2["validator"]["issues"]})
        self.assertIn("translation_provider_missing", {i["code"] for i in res2.records[-1].issues})

        project3 = self.tmp / "proj3"
        project3.mkdir()
        res3 = PhaseOrchestrator(project3, config={
            **base,
            "vision_caller": lambda p: {"regions": regions},
            "verification_vision_caller": lambda p: {"regions": regions},
            "translator": lambda seg, glossary: "Emberi érték 42.",
        }).run()
        self.assertEqual(res3.failed_phase, "p8_proofread")
        gate3 = read_json(project3 / "project/logs/gate_manifest.json")["phases"]["p8_proofread"]
        self.assertIn("proofreader_missing", {i["code"] for i in gate3["validator"]["issues"]})
        self.assertIn("proofreader_missing", {i["code"] for i in res3.records[-1].issues})

    def test_cli_requires_provider_or_mock(self):
        proc = subprocess.run(
            [sys.executable, "-m", "p0_core.cli", "run", "--project", str(self.project),
             "--source-pdf", str(self.pdf), "--json"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("No provider configured", proc.stderr + proc.stdout)
        from p0_core.cli import build_config, build_parser
        args = build_parser().parse_args(["--project", str(self.project), "--source-pdf", str(self.pdf), "--model", "m"])
        self.assertEqual(build_config(args)["llm_model"], "m")

    @unittest.skipUnless(shutil.which("tectonic"), "tectonic not installed")
    def test_llm_provider_callables_with_fake_transport(self):
        from p0_core.llm import PROOFREAD_SYSTEM, build_provider_callables
        calls = []

        def fake_transport(payload):
            calls.append(payload)
            messages = payload["messages"]
            last = messages[-1]["content"]
            if isinstance(last, list) and any(item.get("type") == "image_url" for item in last if isinstance(item, dict)):
                content = json.dumps({"regions": [{"id": "p1_b1", "kind": "paragraph",
                                                   "text": "Original value 42", "bbox": [36, 36, 500, 100]}]})
            elif messages[0]["content"] == PROOFREAD_SYSTEM:
                content = "Emberi érték 42."
            else:
                content = "Emberi érték 42."
            return {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                          "prompt_tokens_details": {"cached_tokens": 2}},
            }

        cfg = {
            "source_pdf": str(self.pdf), "pdf_mode": "not_requested", "mock_mode": False,
            "llm_model": "fake-model", "llm_provider": "fake", "llm_transport": fake_transport,
            "llm_pricing_usd_per_million": {"input": 2.0, "output": 4.0, "cached_input": 1.0},
        }
        cfg.update(build_provider_callables(cfg, self.project))
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        summary = read_json(self.project / "results/summary.json")
        usage = summary["api_usage"]
        self.assertGreaterEqual(usage["provider_calls"], 4)
        self.assertEqual(usage["total_tokens"], 15 * usage["provider_calls"])
        self.assertGreater(usage["total_cost_usd"], 0)
        self.assertEqual(usage["by_provider"].get("fake", {}).get("calls"), usage["provider_calls"])
        self.assertIn("p6_translate", usage["by_phase"])
        self.assertIn("p8_proofread", usage["by_phase"])
        self.assertIn("p2_vision", usage["by_phase"])
        self.assertIn("p5_verify", usage["by_phase"])
        self.assertTrue((self.project / "results/target.md").read_text(encoding="utf-8").find("Emberi érték 42.") >= 0)

    def test_p7_ordering_and_duplicate_completeness(self):
        from p5_verify.implementation import _missing_in_order
        objects = [{"id": "a", "text": "Value 42"}, {"id": "b", "text": "Value 42"}]
        self.assertEqual(_missing_in_order(objects, "value42"), ["b"])
        self.assertEqual(_missing_in_order(objects, "value42value42"), [])
        ordered = [{"id": "a", "text": "First"}, {"id": "b", "text": "Second"}]
        self.assertEqual(_missing_in_order(ordered, "secondfirst"), ["b"])




class RegressionAssessmentTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.project = self.tmp / "proj"
        self.project.mkdir()
        self.pdf_a = self.tmp / "a.pdf"
        self.pdf_a.write_bytes(MINIMAL_PDF)

    def _config(self, pdf_path, regions=None, **overrides):
        regions = regions or [{"id": "p1_b1", "kind": "paragraph",
                               "text": "Original value 42", "bbox": [36, 36, 500, 100]}]
        cfg = {
            "source_pdf": str(pdf_path), "pdf_mode": "not_requested", "mock_mode": True,
            "tex_compiler": fake_tex_compiler,
            "vision_caller": lambda page: {"regions": [dict(r) for r in regions]},
        }
        cfg.update(overrides)
        return cfg

    def test_resume_invalidates_on_changed_source_path_and_content(self):
        cfg_a = self._config(self.pdf_a)
        self.assertEqual(PhaseOrchestrator(self.project, config=cfg_a).run().status, "complete")
        archived = self.project / "project/artifacts/p1_extract/source.pdf"
        self.assertEqual(archived.read_bytes(), MINIMAL_PDF)
        # Different source path in the same project with resume=True must re-ingest.
        pdf_b = self.tmp / "b.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 72), "Different content 99")
        pdf_b.write_bytes(doc.tobytes())
        doc.close()
        cfg_b = self._config(pdf_b)
        res = PhaseOrchestrator(self.project, config=cfg_b, resume=True).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        self.assertFalse(res.records[0].skipped)
        self.assertEqual(archived.read_bytes(), pdf_b.read_bytes())
        # Same path but modified content also invalidates p1.
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 72), "Third content 77")
        pdf_b.write_bytes(doc.tobytes())
        doc.close()
        res2 = PhaseOrchestrator(self.project, config=cfg_b, resume=True).run()
        self.assertEqual(res2.status, "complete", res2.to_dict())
        self.assertFalse(res2.records[0].skipped)
        self.assertEqual(archived.read_bytes(), pdf_b.read_bytes())

    @unittest.skipUnless(shutil.which("tectonic"), "tectonic not installed")
    def test_multipage_multi_object_pagination_and_resume(self):
        doc = pymupdf.open()
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((72, 72), "Page one alpha 11.")
        p1.insert_text((72, 120), "Page one beta 12.")
        p2 = doc.new_page(width=595, height=842)
        p2.insert_text((72, 72), "Page two gamma 13.")
        pdf = self.tmp / "multi.pdf"
        pdf.write_bytes(doc.tobytes())
        doc.close()
        regions_by_page = {
            1: [
                {"id": "p1_b1", "kind": "paragraph", "text": "Page one alpha 11.", "bbox": [36, 36, 550, 100]},
                {"id": "p1_b2", "kind": "paragraph", "text": "Page one beta 12.", "bbox": [36, 120, 550, 180]},
            ],
            2: [
                {"id": "p2_b1", "kind": "paragraph", "text": "Page two gamma 13.", "bbox": [36, 36, 550, 100]},
            ],
        }
        (self.project / "decisions.json").write_text(json.dumps({
            "p1_b1": "Első oldal alfa 11.",
            "p1_b2": "Első oldal béta 12.",
            "p2_b1": "Második oldal gamma 13.",
        }), encoding="utf-8")
        cfg = self._config(
            pdf, pdf_mode="optional",
            vision_caller=lambda page: {"regions": [dict(r) for r in regions_by_page[int(page["page"])]]},
            target_pdf_compiler=None, tex_compiler=None,
        )
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        p6_tex = (self.project / "project/artifacts/p4_reconstruct/document.tex").read_text(encoding="utf-8")
        self.assertEqual(p6_tex.count("\\clearpage"), 1)
        self.assertIn("% PAGE 1", p6_tex)
        self.assertIn("% PAGE 2", p6_tex)
        with pymupdf.open(str(self.project / "project/artifacts/p4_reconstruct/document.pdf")) as rec:
            self.assertEqual(rec.page_count, 2)
            self.assertIn("Page one alpha 11.", rec[0].get_text())
            self.assertIn("Page one beta 12.", rec[0].get_text())
            self.assertIn("Page two gamma 13.", rec[1].get_text())
        lock = read_json(self.project / "project/artifacts/p5_verify/source_lock.json")
        self.assertEqual(lock["page_count"], 2)
        p12_tex = (self.project / "project/artifacts/p9_export/target.tex").read_text(encoding="utf-8")
        self.assertEqual(p12_tex.count("\\clearpage"), 1)
        with pymupdf.open(str(self.project / "project/artifacts/p9_export/target.pdf")) as pdf_doc:
            self.assertEqual(pdf_doc.page_count, 2)
            self.assertIn("Első oldal alfa 11.", pdf_doc[0].get_text())
            self.assertIn("Első oldal béta 12.", pdf_doc[0].get_text())
            self.assertIn("Második oldal gamma 13.", pdf_doc[1].get_text())
        summary = read_json(self.project / "results/summary.json")
        self.assertEqual(summary["pdf_status"], "published")
        # Resume with unchanged inputs skips every phase.
        again = PhaseOrchestrator(self.project, config=cfg, resume=True).run()
        self.assertEqual(again.status, "complete", again.to_dict())
        self.assertTrue(all(r.skipped for r in again.records))




class AuditRegressionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.project = self.tmp / "proj"
        self.project.mkdir()
        self.pdf = self.tmp / "s.pdf"
        self.pdf.write_bytes(MINIMAL_PDF)

    def test_callable_closure_fingerprint_and_p10_llm_keys(self):
        from p0_core.phase_contract import phase_config_fingerprint

        def make_callback(captured):
            def callback(seg, glossary):
                return captured
            return callback

        fp_one = phase_config_fingerprint("p6_translate", {"translator": make_callback("model-a")})
        fp_two = phase_config_fingerprint("p6_translate", {"translator": make_callback("model-b")})
        self.assertNotEqual(fp_one, fp_two)
        self.assertNotEqual(
            phase_config_fingerprint("p7_figures", {"llm_model": "m1"}),
            phase_config_fingerprint("p7_figures", {"llm_model": "m2"}),
        )
        self.assertEqual(
            phase_config_fingerprint("p7_figures", {"llm_model": "m1", "translator": make_callback("x")}),
            phase_config_fingerprint("p7_figures", {"llm_model": "m1", "translator": make_callback("x")}),
        )

    def test_terminology_tables_are_hashed_inputs_and_invalidate_resume(self):
        term_dir = self.tmp / "terminology"
        shutil.copytree(ROOT / "p0_core/terminology", term_dir)
        regions = [{"id": "p1_b1", "kind": "paragraph",
                    "text": "Original value 42", "bbox": [36, 36, 500, 100]}]
        cfg = {"source_pdf": str(self.pdf), "pdf_mode": "not_requested", "mock_mode": True,
               "tex_compiler": fake_tex_compiler,
               "terminology_dir": str(term_dir),
               "vision_caller": lambda p: {"regions": regions}}
        self.assertEqual(PhaseOrchestrator(self.project, config=cfg).run().status, "complete")
        manifest = read_json(self.project / "project/artifacts/p6_translate/manifest.json")
        self.assertTrue(any(key.startswith("terminology_") for key in manifest["inputs"]))
        skipped = PhaseOrchestrator(self.project, config=cfg, resume=True).run()
        self.assertTrue(all(r.skipped for r in skipped.records))
        glossary_file = term_dir / "glossary.tsv"
        with glossary_file.open("a", encoding="utf-8") as handle:
            handle.write("new term\túj kifejezés\tml\n")
        rerun = PhaseOrchestrator(self.project, config=cfg, resume=True).run()
        self.assertEqual(rerun.status, "complete", rerun.to_dict())
        by_phase = {r.phase: r.skipped for r in rerun.records}
        self.assertFalse(by_phase["p6_translate"])
        self.assertFalse(by_phase["p7_figures"])
        self.assertFalse(by_phase["p8_proofread"])

    def test_publish_release_swap_and_rollback(self):
        from p0_core.publication import (
            discard_release_backup,
            publish_release,
            rollback_release,
        )
        dest = self.project / "results"
        dest.mkdir()
        (dest / "old.txt").write_text("old", encoding="utf-8")
        staged = self.project / "_staging" / "r1" / "publication" / "results"
        staged.mkdir(parents=True)
        (staged / "new.txt").write_text("new", encoding="utf-8")
        backup = publish_release(self.project, staged)
        self.assertIsNotNone(backup)
        self.assertEqual((dest / "new.txt").read_text(encoding="utf-8"), "new")
        self.assertFalse((dest / "old.txt").exists())
        rollback_release(self.project, backup)
        self.assertEqual((dest / "old.txt").read_text(encoding="utf-8"), "old")
        self.assertFalse((dest / "new.txt").exists())
        staged2 = self.project / "_staging" / "r2" / "publication" / "results"
        staged2.mkdir(parents=True)
        (staged2 / "final.txt").write_text("final", encoding="utf-8")
        backup2 = publish_release(self.project, staged2)
        discard_release_backup(backup2)
        self.assertTrue((dest / "final.txt").is_file())
        self.assertFalse(backup2.exists())




class AssessmentV3RegressionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.project = self.tmp / "proj"
        self.project.mkdir()
        self.pdf = self.tmp / "s.pdf"
        self.pdf.write_bytes(MINIMAL_PDF)

    @unittest.skipUnless(shutil.which("tectonic"), "tectonic not installed")
    def test_adjacent_paragraphs_keep_explicit_breaks(self):
        (self.project / "decisions.json").write_text(json.dumps({
            "p1_b1": "Első bekezdés.",
            "p1_b2": "Második bekezdés.",
        }), encoding="utf-8")
        regions = [
            {"id": "p1_b1", "kind": "paragraph", "text": "First paragraph.", "bbox": [36, 36, 550, 80]},
            {"id": "p1_b2", "kind": "paragraph", "text": "Second paragraph.", "bbox": [36, 100, 550, 150]},
        ]
        cfg = {"source_pdf": str(self.pdf), "pdf_mode": "required", "mock_mode": True,
               "tex_compiler": None, "target_pdf_compiler": None,
               "vision_caller": lambda p: {"regions": regions}}
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        p12_tex = (self.project / "project/artifacts/p9_export/target.tex").read_text(encoding="utf-8")
        self.assertIn("% OBJ p1_b1", p12_tex)
        self.assertIn("% OBJ p1_b2", p12_tex)
        self.assertEqual(p12_tex.count("\\begin{textblock*}"), 2)
        with pymupdf.open(str(self.project / "project/artifacts/p9_export/target.pdf")) as doc:
            text = doc[0].get_text()
            blocks = [
                b for b in doc[0].get_text("blocks")
                if "Első bekezdés." in b[4] or "Második bekezdés." in b[4]
            ]
        self.assertIn("Első bekezdés.", text)
        self.assertIn("Második bekezdés.", text)
        self.assertNotIn("Első bekezdés. Második bekezdés.", text)
        self.assertEqual(len(blocks), 2)
        self.assertLess(blocks[0][3], blocks[1][1])


if __name__ == "__main__":
    unittest.main()
