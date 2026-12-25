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

from core import publication as publication
from core.artifact_contract import ArtifactManifest, validate_artifact_manifest
from core.io_utils import read_json
from core.cli import build_config, build_parser
from core.errors import BudgetExceededError, ConfigurationError, InsufficientDiskSpaceError
from core.llm import _cost_usd, build_provider_callables, chat, llm_semantic_evaluator_callable
from core.phase_contract import CONTRACT_PHASES, PHASE_CONFIG_KEYS, phase_config_fingerprint, validate_phase_config
from core.phase_helpers import commit_phase_result
from core.orchestrator import PhaseOrchestrator
from core.publication import _check_deliverable
from core.quality_adapter import _GenericLinguisticValidator, quality_hard_issues, quality_qa_issues, run_custom_evaluators
from core.redaction import collect_secret_values, is_secret_key
from core.tex_utils import TEX_UNICODE_FALLBACK_PREAMBLE, UNSAFE_TEX_RE, is_equation_line
from core.semantic_qa import evaluate_semantic_qa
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
    def test_fingerprints_distinguish_paths_and_partials(self):
        self.assertNotEqual(
            phase_config_fingerprint("ingest", {"source_pdf": Path("a.pdf")}),
            phase_config_fingerprint("ingest", {"source_pdf": Path("b.pdf")}),
        )
        def translator(seg, glossary, a=None):
            return a
        self.assertNotEqual(
            phase_config_fingerprint("translate", {"translator": functools.partial(translator, a="old")}),
            phase_config_fingerprint("translate", {"translator": functools.partial(translator, a="new")}),
        )

    def test_translator_callable_change_invalidates_resume(self):
        regions = [{"id": "p1_b1", "kind": "paragraph",
                    "text": "Original value 42", "bbox": [36, 36, 500, 100]}]

        def translator_original(seg, glossary):
            return "Eredeti érték 42"

        def translator_updated(seg, glossary):
            return "Új érték 42"

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            pdf = tmp / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            base = {"source_pdf": str(pdf), "pdf_mode": "not_requested", "mock_mode": True,
                    "tex_compiler": fake_tex_compiler,
                    "vision_caller": lambda p: {"regions": regions}}
            cfg1 = {**base, "translator": translator_original}
            self.assertEqual(PhaseOrchestrator(project, config=cfg1).run().status, "complete")
            cfg2 = {**base, "translator": translator_updated}
            rerun = PhaseOrchestrator(project, config=cfg2, resume=True).run()
            self.assertEqual(rerun.status, "complete", rerun.to_dict())
            by_phase = {r.phase: r.skipped for r in rerun.records}
            self.assertTrue(by_phase["ingest"])
            self.assertFalse(by_phase["translate"])
            self.assertIn("Új érték 42", (project / "results/target.md").read_text(encoding="utf-8"))

    def test_translate_batches_label_translations_and_verifications(self):
        from translate.figure_implementation import translate_images

        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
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
                "translate.figure_implementation.run_bounded",
                side_effect=spy_run_bounded,
            ) as bounded:
                res = translate_images(project, out_dir, cfg)
            self.assertTrue(res["passed"])
            self.assertEqual(bounded.call_count, 3)
            self.assertEqual(batch_sizes, [3, 2, 2])

    def test_image_layer_ocr_text_is_attached_once_and_removed_from_text_objects(self):
        from ingest.document_implementation import _absorb_image_layer_text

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
        from ingest.document_implementation import _absorb_image_layer_text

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

    def test_cli_strong_model_and_review_tsv_flags(self):
        args = build_parser().parse_args([
            "run", "x.pdf", "--model", "weak-model",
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

    def test_structural_en_caption_style_cross_ref_matches_hungarian(self):
        from quality.structural import StructuralValidator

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
            res = PhaseOrchestrator(project, config=cfg).run()
            self.assertEqual(res.status, "validation_failed")
            self.assertEqual(res.failed_phase, "translate")
            self.assertFalse((project / "decisions.json").exists())

    def test_quality_adapter_preserves_supporting_issues_on_parallel_consistency_merge(self):
        from quality.models import Category, Detector, MergedQualityIssue, QualityIssue, Severity
        from quality.deduplication import deduplicate_issues
        from quality.policy import QualityPolicy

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
        from translate.translation_implementation import _translate_prose_groups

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
        from translate.translation_implementation import _translate_prose_groups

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

    def test_structural_subfigure_ref_with_dot_letter_matches(self):
        from quality.structural import StructuralValidator

        validator = StructuralValidator()
        issues = validator.validate_segment(
            "s1", "See Figure 1a for details.", "Lásd az 1.a ábrát a részletekért."
        )
        self.assertEqual(issues, ())

    def test_translate_opens_knowledge_store_once_per_run(self) -> None:
        from core.knowledge_home import KnowledgeStore as RealKnowledgeStore
        from core.io_utils import write_json
        from translate.translation_implementation import translate

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            p3_dir = project / "project" / "artifacts" / "ingest"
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
            kb_dir.mkdir(parents=True, exist_ok=True)
            (kb_dir / "memory.jsonl").write_text("", encoding="utf-8")
            out_dir = tmp / "out"
            out_dir.mkdir()
            init_calls: list[str] = []

            class CountingKnowledgeStore(RealKnowledgeStore):
                def __init__(self, *args: object, **kwargs: object) -> None:
                    init_calls.append(str(args[0]) if args else "")
                    super().__init__(*args, **kwargs)

            with patch("translate.translation_implementation.KnowledgeStore", CountingKnowledgeStore):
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


    def test_translate_retrieves_few_shot_for_all_segments_without_rereading_memory(self) -> None:
        from core import knowledge_home as kh
        from core.io_utils import iter_jsonl_objects as real_iter, write_json
        from core.knowledge_home import KnowledgeStore
        from translate.translation_implementation import translate

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            ingest_dir = project / "project" / "artifacts" / "ingest"
            ingest_dir.mkdir(parents=True)
            write_json(
                ingest_dir / "document_model.json",
                {
                    "schema_version": 1,
                    "source_sha256": "abc123",
                    "page_count": 1,
                    "pages": [{
                        "page": 1, "width": 595.0, "height": 842.0,
                        "objects": [
                            {"id": "p1_b1", "kind": "paragraph", "section": "Methods",
                             "text": "Gradient descent updates the weight matrix.",
                             "bbox": [36.0, 36.0, 500.0, 100.0], "reading_order": 1},
                            {"id": "p1_b2", "kind": "paragraph", "section": "Methods",
                             "text": "Regularization reduces overfitting.",
                             "bbox": [36.0, 110.0, 500.0, 180.0], "reading_order": 2},
                        ],
                    }],
                },
            )
            kb_dir = tmp / "kb"
            store = KnowledgeStore(kb_dir / "memory.jsonl")
            store.record_example(
                source_en="Gradient descent updates the weight matrix.",
                approved_hu="A gradiens módszer frissíti a súlymátrixot.",
                domain="ml",
                trust_tier=1,
            )
            store.record_example(
                source_en="Regularization reduces overfitting.",
                approved_hu="A regularizáció csökkenti a túlilleszkedést.",
                domain="ml",
                trust_tier=1,
            )
            out_dir = tmp / "out"
            out_dir.mkdir()
            calls: list[str] = []

            def counting_iter(path: object):
                calls.append(str(path))
                yield from real_iter(path)  # type: ignore[arg-type]

            with patch.object(kh, "iter_jsonl_objects", side_effect=counting_iter):
                result = translate(
                    project, out_dir,
                    {"mock_mode": True, "kb_dir": str(kb_dir), "max_repair_attempts": 0},
                )
            self.assertTrue(result["passed"], result)
            self.assertEqual(len(calls), 1)


    def test_prose_group_merges_few_shot_examples_across_members(self):
        from translate.prose_groups import translate_prose_groups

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

    def test_openai_responses_preserves_reasoning_effort_in_provider_callables(self) -> None:
        from core.llm import build_provider_callables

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

    def test_extract_protected_tokens_handles_escaped_dollar_in_display_math(self) -> None:
        from core.pre_translation import extract_protected_tokens

        tokens = extract_protected_tokens(r"Total is $$\text{USD } \$5 + x$$ here.")
        math_tokens = [t for t in tokens if t["kind"] == "math_display"]
        self.assertEqual(len(math_tokens), 1)
        self.assertEqual(math_tokens[0]["token"], r"$$\text{USD } \$5 + x$$")
        self.assertEqual([t for t in tokens if t["kind"] == "math_inline"], [])

    def test_translate_handles_rotated_embedded_image_and_strict_label_containment(self) -> None:
        from core.io_utils import sha256_bytes
        from translate.figure_implementation import _embedded_native_labels, translate_images

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            project = root / "proj"
            p1_assets = project / "project/artifacts/ingest/assets"
            p5_locked = project / "project/artifacts/ingest/locked"
            p6_dir = project / "project/artifacts/translate"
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
            (project / "project/artifacts/ingest/extracted.json").write_text(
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
            (project / "project/artifacts/ingest/source_lock.json").write_text(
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
                            "source_phase": "ingest",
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

    def test_hungarian_stem_lengthening_and_plural_english_glossary_matching(self) -> None:
        from quality.morphology import DeterministicHungarianAnalyzer, strip_hungarian_suffixes
        from quality.terminology import TerminologyValidator
        from quality.terminology_kb import FalseFriendEntry, GlossaryEntry, TerminologyKnowledgeBase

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
