"""Tests for pre-context TSV rule distillation and auto-learn in the translate stage."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.io_utils import write_json
from pipeline.review_tsv import write_review_tsv
from pipeline.rule_distiller import RuleProposal, record_candidate_rules
from pipeline.terminology_loader import load_knowledge_base, segment_rule_hints
from translate.translation_implementation import (
    _distill_escalation_wins,
    _distill_reviewed_tsv_rules,
    translate,
)


def _write_project_model(project: Path, texts: list[str]) -> None:
    p3_dir = project / "project/artifacts/ingest"
    p3_dir.mkdir(parents=True, exist_ok=True)
    write_json(p3_dir / "document_model.json", {
        "schema_version": 1,
        "source_sha256": "abc123",
        "page_count": 1,
        "pages": [{
            "page": 1,
            "width": 595.0,
            "height": 842.0,
            "objects": [
                {
                    "id": f"p1_b{index}",
                    "kind": "paragraph",
                    "section": "Methods",
                    "text": text,
                    "reading_order": index,
                }
                for index, text in enumerate(texts, start=1)
            ],
        }],
    })


class FakeRuleDistiller:
    def __init__(self, rules: list[dict[str, object]]) -> None:
        self.rules = rules

    def __call__(self, payload: dict[str, object]) -> str:
        return json.dumps({"rules": list(self.rules)})


def _make_rule_tables(term_dir: Path) -> None:
    term_dir.mkdir(parents=True, exist_ok=True)
    (term_dir / "false_friends.tsv").write_text(
        "source_term\tforbidden_hu\tpreferred_hu\tcontext_keywords\tdomain\n"
        "bias\telfogultság\ttorzítás\t\tml\n"
        "kernel\tmag\tkerne\t\tfinance\n",
        encoding="utf-8",
    )
    (term_dir / "dnt.tsv").write_text(
        "src_pattern\thyphenate_suffix\tdomain\nReLU\t1\tml\n",
        encoding="utf-8",
    )
    (term_dir / "style_rules.tsv").write_text(
        "trigger_pattern\tbad_pattern\tpreferred_pattern\tdomain\n"
        "is computed by\tszámításra kerül\tkiszámítható\tml\n",
        encoding="utf-8",
    )


class ReviewTsvDistillationTests(unittest.TestCase):
    def test_distills_edited_review_rows_into_promoted_rule_before_context(self) -> None:
        class FakeDistiller:
            def __call__(self, payload: dict[str, object]) -> str:
                return json.dumps({"rules": [{
                    "type": "glossary",
                    "src_term": "bias",
                    "preferred_hu": "torzítás",
                    "confidence": 0.9,
                }]})

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [
                    {
                        "segment_id": "p1_b1", "page": 1, "section": "S",
                        "source_text": "The bias is large.",
                        "target_text": "A nagy elfogultság.",
                        "proposed_target_text": "A nagy torzítás.",
                    },
                    {
                        "segment_id": "p1_b2", "page": 1, "section": "S",
                        "source_text": "Bias matters here.",
                        "target_text": "Az elfogultság számít.",
                        "proposed_target_text": "A torzítás számít.",
                    },
                ],
                "translate",
                {"p1_b1": ("needs_review", "false_friend"), "p1_b2": ("needs_review", "false_friend")},
            )
            kb_dir = tmp / "kb"
            cfg = {
                "review_tsv_path": str(tsv),
                "kb_dir": str(kb_dir),
                "rule_distiller": FakeDistiller(),
                "auto_distill_rules": True,
                "rule_promotion_threshold": 2,
                "mock_mode": True,
            }
            result = _distill_reviewed_tsv_rules(project, cfg)
            self.assertEqual(result, {"status": "completed", "promoted": 1, "staged": 1})
            glossary = (kb_dir / "terminology" / "glossary.tsv").read_text(encoding="utf-8")
            self.assertIn("bias\ttorzítás", glossary)
            self.assertNotIn("A nagy torzítás", glossary)
            candidates = json.loads((kb_dir / "rule_candidates.json").read_text(encoding="utf-8"))
            self.assertEqual(candidates, {})
            loaded = load_knowledge_base({"kb_dir": str(kb_dir)})
            self.assertTrue(any(e.source_term == "bias" and e.canonical_hu == "torzítás" for e in loaded.glossary))
            self.assertFalse((kb_dir / "memory.jsonl").exists())

    def test_disabled_and_unconfigured_distillation_are_noops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            self.assertEqual(
                _distill_reviewed_tsv_rules(project, {"auto_distill_rules": False}),
                {"status": "disabled", "promoted": 0, "staged": 0},
            )
            self.assertEqual(
                _distill_reviewed_tsv_rules(project, {}),
                {"status": "not_configured", "promoted": 0, "staged": 0},
            )
            self.assertEqual(
                _distill_reviewed_tsv_rules(project, {"rule_distiller": lambda payload: "{}"}),
                {"status": "no_review_tsv", "promoted": 0, "staged": 0},
            )

    def test_distill_review_rows_respects_auto_flag_blank_rows_and_source_object_ids(self) -> None:
        from pipeline.rule_distiller import KnowledgeDB
        from pipeline.rule_learning import distill_review_rows

        with tempfile.TemporaryDirectory() as td:
            kb = KnowledgeDB(
                kb_dir=Path(td) / "kb", terminology_dir=Path(td) / "terminology",
            )
            distiller = FakeRuleDistiller([{
                "type": "glossary", "src_term": "widget",
                "preferred_hu": "kütyü", "confidence": 0.95,
            }])
            rows = [
                {
                    "alignment_id": "", "source_object_ids": "p1_b1",
                    "source_text": "The widget is small.",
                    "target_text": "A widget kicsi.",
                    "proposed_target_text": "A kütyü kicsi.",
                },
                {
                    "alignment_id": "p1_b2:s1", "source_object_ids": "p1_b2",
                    "source_text": "",
                    "target_text": "A widget kicsi.",
                    "proposed_target_text": "A kütyü kicsi.",
                },
            ]
            disabled = distill_review_rows(
                kb, rows, config={"auto_distill_rules": False, "rule_distiller": distiller},
            )
            self.assertEqual(disabled, {"promoted": [], "staged": [], "proposals": []})
            result = distill_review_rows(
                kb, rows,
                config={
                    "auto_distill_rules": True,
                    "rule_distiller": distiller,
                    "rule_promotion_threshold": 0,
                },
            )
            self.assertEqual(len(result["proposals"]), 1)
            self.assertEqual(len(result["promoted"]), 1)
            self.assertIn(
                "widget\tkütyü\tml",
                (kb.terminology_dir / "glossary.tsv").read_text(encoding="utf-8"),
            )


class SegmentRuleHintsTests(unittest.TestCase):
    def test_segment_rule_hints_matches_only_current_domain_and_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            term_dir = Path(td) / "terminology"
            _make_rule_tables(term_dir)
            cfg = {"terminology_dir": str(term_dir), "terminology_domain": "ml"}
            hints = segment_rule_hints(
                "The ReLU bias is computed by the layer.",
                cfg,
            )
            self.assertEqual(hints["dnt"], [
                {"term": "ReLU", "hyphenate_suffix": True},
            ])
            self.assertEqual(hints["false_friends"], [
                {"term": "bias", "avoid": "elfogultság", "use": "torzítás"},
            ])
            self.assertEqual(hints["style_rules"], [{
                "trigger": "is computed by",
                "avoid": "számításra kerül",
                "prefer": "kiszámítható",
            }])
            self.assertEqual(
                segment_rule_hints("Nothing matches here.", cfg),
                {
                    "dnt": [],
                    "false_friends": [],
                    "domain_rules": [],
                    "accepted_variants": [],
                    "style_rules": [],
                },
            )
            finance = segment_rule_hints(
                "The kernel is small.", {**cfg, "terminology_domain": "finance"},
            )
            self.assertEqual(finance["false_friends"], [
                {"term": "kernel", "avoid": "mag", "use": "kerne"},
            ])

    def test_segment_rule_hints_context_priority_structured_dnt_and_variants(self) -> None:
        from pipeline.terminology_loader import terminology_hints

        with tempfile.TemporaryDirectory() as td:
            term_dir = Path(td) / "terminology"
            term_dir.mkdir()
            (term_dir / "glossary.tsv").write_text(
                "source_term\tcanonical_hu\tdomain\n"
                "widget\tkütyü\tml\nwidget\teszterga\tfinance\n",
                encoding="utf-8",
            )
            (term_dir / "dnt.tsv").write_text(
                "src_pattern\thyphenate_suffix\tarticle\tdomain\nReLU\t1\taz\tml\n",
                encoding="utf-8",
            )
            (term_dir / "false_friends.tsv").write_text(
                "source_term\tforbidden_hu\tpreferred_hu\tcontext_keywords\tdomain\n"
                "bias\telfogultság\ttorzítás\tlayer,neural\tml\n",
                encoding="utf-8",
            )
            (term_dir / "domain_rules.tsv").write_text(
                "domain\tsource_term\tpreferred_hu\tcontext_keywords\n"
                "ml\tbias\teltolási paraméter\tlayer,neural\n",
                encoding="utf-8",
            )
            (term_dir / "accepted_variants.tsv").write_text(
                "source_term\tvariant_hu\tdomain\n"
                "overfitting\ttúlilleszkedés\tml\n"
                "overfitting\ttúltanulás\tml\n",
                encoding="utf-8",
            )
            style_rows = [
                "\tg0\tp0\t0\tml",
                "\tg1\tp1\t0\tml",
                "\tg2\tp2\t0\tml",
                "\tg3\tp3\t0\tml",
                "\tg4\tp4\t0\tml",
                "is computed by\tszámításra kerül\tkiszámítható\t0\tml",
            ]
            (term_dir / "style_rules.tsv").write_text(
                "trigger_pattern\tbad_pattern\tpreferred_pattern\tis_regex\tdomain\n"
                + "\n".join(style_rows) + "\n",
                encoding="utf-8",
            )
            cfg = {"terminology_dir": str(term_dir), "terminology_domain": "ml"}
            hints = segment_rule_hints(
                "Each neural layer adds a bias and ReLU prevents overfitting "
                "and is computed by the loss.",
                cfg,
            )
            self.assertEqual(hints["dnt"], [
                {"term": "ReLU", "hyphenate_suffix": True, "article": "az"},
            ])
            self.assertEqual(hints["false_friends"], [
                {"term": "bias", "avoid": "elfogultság", "use": "torzítás"},
            ])
            self.assertEqual(hints["domain_rules"], [{
                "term": "bias",
                "use": "eltolási paraméter",
                "context_keywords": ["layer", "neural"],
            }])
            self.assertEqual(hints["accepted_variants"], [{
                "term": "overfitting",
                "allow": ["túlilleszkedés", "túltanulás"],
            }])
            self.assertEqual(len(hints["style_rules"]), 5)
            self.assertEqual(hints["style_rules"][0]["trigger"], "is computed by")

            no_context = segment_rule_hints(
                "Bias affects fairness and ReLU helps.", cfg,
            )
            self.assertEqual(no_context["false_friends"], [])
            self.assertEqual(no_context["domain_rules"], [])
            self.assertEqual([entry["term"] for entry in no_context["dnt"]], ["ReLU"])
            self.assertEqual(
                segment_rule_hints("This is a prelude.", cfg)["dnt"], [],
            )
            self.assertEqual(
                terminology_hints({"terminology_dir": str(term_dir), "domain": "finance"}),
                {"widget": "eszterga"},
            )

    def test_translate_injects_matched_kb_rules_into_worker_payload(self) -> None:
        captured: list[dict[str, object]] = []

        def translator(segment: dict[str, object], glossary=None) -> str:
            captured.append(dict(segment))
            return "A ReLU a rétegben kiszámítható."

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            _write_project_model(project, ["ReLU bias is computed by the layer."])
            term_dir = tmp / "terminology"
            _make_rule_tables(term_dir)
            out_dir = project / "project/artifacts/translate"
            out_dir.mkdir(parents=True)
            result = translate(
                project,
                out_dir,
                {
                    "mock_mode": True,
                    "terminology_dir": str(term_dir),
                    "kb_dir": str(tmp / "kb"),
                    "translator": translator,
                    "max_repair_attempts": 0,
                },
            )
            self.assertTrue(result["passed"])
            self.assertEqual(len(captured), 1)
            kb_rules = captured[0]["kb_rules"]
            self.assertEqual(kb_rules["dnt"][0]["term"], "ReLU")
            self.assertTrue(kb_rules["dnt"][0]["hyphenate_suffix"])
            self.assertEqual(kb_rules["false_friends"][0]["use"], "torzítás")
            self.assertEqual(kb_rules["style_rules"][0]["prefer"], "kiszámítható")

    def test_translate_provider_payload_includes_segment_kb_rules(self) -> None:
        from pipeline.llm import build_provider_callables

        captured: list[dict[str, object]] = []

        def transport(payload: dict[str, object]) -> dict[str, object]:
            captured.append(dict(payload))
            return {
                "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            }

        providers = build_provider_callables({
            "llm_model": "fake-model",
            "llm_provider": "openai",
            "llm_api": "chat",
            "llm_transport": transport,
        })
        providers["translator"]({
            "source_text": "ReLU bias is computed by the layer.",
            "kb_rules": {
                "dnt": ["ReLU"],
                "false_friends": [{"term": "bias", "avoid": "elfogultság", "use": "torzítás"}],
                "style_rules": [],
            },
        }, {})
        self.assertIn("kb_rules", str(captured[0]["messages"][0]["content"]))
        user_payload = json.loads(str(captured[0]["messages"][1]["content"]))
        self.assertEqual(user_payload["kb_rules"]["dnt"], ["ReLU"])
        self.assertEqual(
            user_payload["kb_rules"]["false_friends"][0]["avoid"], "elfogultság",
        )


class BitextReuseTests(unittest.TestCase):
    def test_exact_project_bitext_skips_retranslation_and_proofreading(self) -> None:
        from translate.proofread_implementation import proofread

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            _write_project_model(project, ["Exact sentence stays."])
            committed = project / "project/artifacts/translate"
            committed.mkdir(parents=True, exist_ok=True)
            write_json(committed / "translation.json", {
                "schema_version": 1, "lock_id": "previous-model", "page_count": 1,
                "source_language": "en", "target_language": "hu", "glossary": {},
                "segments": [{
                    "segment_id": "p1_b1", "page": 1, "kind": "paragraph",
                    "section": "Methods", "source_text": "Exact sentence stays.",
                    "target_text": "A pontos mondat marad.", "classification": "translatable",
                }],
            })
            calls: list[object] = []

            def translator(seg, glossary=None):
                calls.append(("translate", seg))
                return "WRONG"

            def proofreader(seg):
                calls.append(("proofread", seg))
                return "WRONG"

            cfg = {
                "mock_mode": True,
                "translator": translator,
                "proofreader": proofreader,
                "max_repair_attempts": 0,
                "kb_dir": str(tmp / "kb"),
                "terminology_dir": str(tmp / "terminology"),
            }
            res = translate(project, tmp / "staged", cfg)
            self.assertTrue(res["passed"])
            seg = res["doc"]["segments"][0]
            self.assertEqual(seg["target_text"], "A pontos mondat marad.")
            self.assertTrue(seg.get("bitext_reused"))
            self.assertEqual(calls, [])

            proof = proofread(
                project, tmp / "staged_proof", cfg, translation_path=res["trans_path"],
            )
            self.assertTrue(proof["passed"])
            self.assertEqual(proof["doc"]["segments"][0]["target_text"], "A pontos mondat marad.")
            self.assertEqual(calls, [])

    def test_project_review_proposal_overrides_committed_bitext(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            _write_project_model(project, ["Exact sentence stays."])
            committed = project / "project/artifacts/translate"
            committed.mkdir(parents=True, exist_ok=True)
            write_json(committed / "translation.json", {
                "schema_version": 1, "lock_id": "abc123", "page_count": 1,
                "source_language": "en", "target_language": "hu", "glossary": {},
                "segments": [{
                    "segment_id": "p1_b1", "page": 1, "kind": "paragraph",
                    "section": "Methods", "source_text": "Exact sentence stays.",
                    "target_text": "A régi mondat.", "classification": "translatable",
                }],
            })
            review_dir = project / "project/review"
            review_dir.mkdir(parents=True, exist_ok=True)
            write_review_tsv(
                review_dir / "translate_human_review.tsv",
                [{
                    "segment_id": "p1_b1", "page": 1, "section": "Methods",
                    "source_text": "Exact sentence stays.",
                    "target_text": "A régi mondat.",
                    "proposed_target_text": "A pontos mondat marad.",
                }],
                "translate", {"p1_b1": ("needs_review", "style")},
            )
            self.assertEqual(
                translate(project, tmp / "staged", {
                    "mock_mode": True, "kb_dir": str(tmp / "kb"),
                    "terminology_dir": str(tmp / "terminology"),
                    "review_tsv_path": str(review_dir / "translate_human_review.tsv"),
                    "translator": lambda seg, g=None: "WRONG",
                    "max_repair_attempts": 0,
                })["doc"]["segments"][0]["target_text"],
                "A pontos mondat marad.",
            )


class AutoLearnTests(unittest.TestCase):
    def test_auto_learn_promotes_only_after_three_zero_defect_escalations(self) -> None:
        sources = [
            "The widget is small in segment one.",
            "The widget is small in segment two.",
            "The widget is small in segment three.",
        ]

        def weak(segment: dict[str, object], glossary=None) -> str:
            return "A widget kicsi az egyes szegmensben."

        def strong(segment: dict[str, object], glossary=None) -> str:
            return "A kütyü kicsi az egyes szegmensben."

        def judge(segment: dict[str, object]) -> dict[str, object]:
            if "kütyü" in str(segment.get("target_text") or ""):
                return {"passed": True, "score": 0.95, "issues": []}
            return {
                "passed": False,
                "score": 0.2,
                "issues": [{"category": "terminology", "severity": "major", "message": "term"}],
            }

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            _write_project_model(project, sources)
            term_dir = tmp / "terminology"
            term_dir.mkdir()
            kb_dir = tmp / "kb"
            out_dir = project / "project/artifacts/translate"
            out_dir.mkdir(parents=True)
            cfg = {
                "mock_mode": True,
                "kb_dir": str(kb_dir),
                "terminology_dir": str(term_dir),
                "terminology_domain": "ml",
                "translator": weak,
                "escalation_translator": strong,
                "semantic_evaluator": judge,
                "semantic_evaluate_all": True,
                "max_repair_attempts": 0,
                "auto_learn_mode": "auto_promote",
                "auto_learn_promotion_threshold": 3,
                "rule_distiller": FakeRuleDistiller([{
                    "type": "glossary", "src_term": "widget",
                    "preferred_hu": "kütyü", "confidence": 0.95,
                }]),
            }
            result = translate(project, out_dir, cfg)
            self.assertTrue(result["passed"])
            self.assertEqual(result["auto_learn"], {
                "status": "auto_promote", "promoted": 1, "staged": 2, "wins_seen": 3,
            })
            self.assertEqual(result["escalation_rate"], 1.0)
            ctx = json.loads((out_dir / "context.json").read_text(encoding="utf-8"))
            self.assertEqual(ctx["auto_learn"], result["auto_learn"])
            self.assertEqual(ctx["escalation_rate"], 1.0)
            self.assertIn("rule_distillation", ctx)
            glossary = (term_dir / "glossary.tsv").read_text(encoding="utf-8")
            self.assertIn("widget\tkütyü\tml", glossary)
            self.assertNotIn("A kütyü kicsi", glossary)
            self.assertNotIn("A widget kicsi", glossary)
            self.assertTrue((kb_dir / "rule_candidates.json").is_file())
            self.assertEqual(
                json.loads((kb_dir / "rule_candidates.json").read_text(encoding="utf-8")), {},
            )
            self.assertFalse((kb_dir / "memory.jsonl").exists())

    def test_auto_learn_accumulates_candidate_across_multi_file_pages(self) -> None:
        sources = [
            "The widget is small in file one.",
            "The widget is small in file two.",
            "The widget is small in file three.",
        ]

        def weak(segment, glossary=None):
            return "A widget kicsi."

        def strong(segment, glossary=None):
            return "A kütyü kicsi."

        def judge(segment):
            if "kütyü" in str(segment.get("target_text") or ""):
                return {"passed": True, "score": 0.95, "issues": []}
            return {"passed": False, "score": 0.2, "issues": [
                {"category": "terminology", "severity": "major", "message": "term"},
            ]}

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            model_path = project / "project/artifacts/ingest/document_model.json"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            pages = []
            for page_no, text in enumerate(sources, start=1):
                pages.append({
                    "page": page_no, "width": 595.0, "height": 842.0,
                    "source_file": f"file_{page_no}.md", "source_index": page_no,
                    "source_page": 1,
                    "objects": [{
                        "id": f"p{page_no}_b1", "kind": "paragraph",
                        "section": "Methods", "text": text, "reading_order": 1,
                    }],
                })
            write_json(model_path, {
                "schema_version": 1, "source_sha256": "multihash",
                "source_format": "multi", "page_count": 3, "pages": pages,
                "source_files": [
                    {"filename": f"file_{i}.md", "page_start": i, "page_count": 1}
                    for i in range(1, 4)
                ],
            })
            term_dir = tmp / "terminology"
            term_dir.mkdir()
            kb_dir = tmp / "kb"
            out_dir = project / "project/artifacts/translate"
            out_dir.mkdir(parents=True)
            cfg = {
                "mock_mode": True, "kb_dir": str(kb_dir),
                "terminology_dir": str(term_dir), "terminology_domain": "ml",
                "translator": weak, "escalation_translator": strong,
                "semantic_evaluator": judge, "semantic_evaluate_all": True,
                "max_repair_attempts": 0, "auto_learn_mode": "auto_promote",
                "auto_learn_promotion_threshold": 3,
                "rule_distiller": FakeRuleDistiller([{
                    "type": "glossary", "src_term": "widget",
                    "preferred_hu": "kütyü", "confidence": 0.95,
                }]),
            }
            result = translate(project, out_dir, cfg)
            self.assertTrue(result["passed"])
            self.assertEqual(result["auto_learn"]["promoted"], 1)
            glossary = (term_dir / "glossary.tsv").read_text(encoding="utf-8")
            self.assertIn("widget\tkütyü\tml", glossary)
            self.assertFalse((kb_dir / "memory.jsonl").exists())

    def test_auto_learn_stage_only_keeps_rules_out_of_tsv(self) -> None:
        class SilentDistiller:
            def __call__(self, payload: dict[str, object]) -> str:
                return json.dumps({"rules": [{
                    "type": "glossary", "src_term": "widget",
                    "preferred_hu": "kütyü", "confidence": 0.95,
                }]})

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            kb_dir = tmp / "kb"
            term_dir = tmp / "terminology"
            cfg = {
                "mock_mode": True,
                "kb_dir": str(kb_dir),
                "terminology_dir": str(term_dir),
                "rule_distiller": SilentDistiller(),
                "auto_learn_mode": "stage_only",
                "auto_learn_promotion_threshold": 3,
            }
            wins = [
                (f"p1_b{i}", "The widget is small.", "A widget kicsi.", "A kütyü kicsi.")
                for i in range(1, 4)
            ]
            result = _distill_escalation_wins(project, cfg, wins)
            self.assertEqual(result, {
                "status": "stage_only", "promoted": 0, "staged": 3, "wins_seen": 3,
            })
            self.assertFalse((term_dir / "glossary.tsv").exists())
            candidates_text = (kb_dir / "rule_candidates.json").read_text(encoding="utf-8")
            candidates = json.loads(candidates_text)
            self.assertEqual(len(candidates), 1)
            entry = next(iter(candidates.values()))
            self.assertEqual(entry["source"], "auto_escalation")
            self.assertEqual(entry["src_term"], "widget")
            self.assertEqual(entry["confirm_count"], 3)
            self.assertNotIn("The widget is small.", candidates_text)
            self.assertNotIn("A kütyü kicsi.", candidates_text)

    def test_auto_learn_stages_variant_rules_for_hitl_only(self) -> None:
        class VariantDistiller:
            def __call__(self, payload: dict[str, object]) -> str:
                return json.dumps({"rules": [{
                    "type": "variant", "src_term": "widget",
                    "preferred_hu": "szerkezet", "confidence": 0.95,
                }]})

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            kb_dir = tmp / "kb"
            term_dir = tmp / "terminology"
            cfg = {
                "mock_mode": True,
                "kb_dir": str(kb_dir),
                "terminology_dir": str(term_dir),
                "rule_distiller": VariantDistiller(),
                "auto_learn_mode": "auto_promote",
                "auto_learn_promotion_threshold": 3,
            }
            wins = [
                (f"p1_b{i}", "The widget is small.", "A widget kicsi.", "A szerkezet kicsi.")
                for i in range(1, 4)
            ]
            result = _distill_escalation_wins(project, cfg, wins)
            self.assertEqual(result, {
                "status": "auto_promote", "promoted": 0, "staged": 3, "wins_seen": 3,
            })
            self.assertFalse((term_dir / "accepted_variants.tsv").exists())
            candidates = json.loads(
                (kb_dir / "rule_candidates.json").read_text(encoding="utf-8")
            )
            entry = next(iter(candidates.values()))
            self.assertTrue(entry["hitl_required"])
            self.assertEqual(entry["rule_type"], "variant")
            self.assertEqual(entry["source"], "auto_escalation")

            from ui.knowledge_db import KnowledgeDB
            kb = KnowledgeDB(kb_dir=kb_dir, terminology_dir=term_dir)
            self.assertTrue(kb.approve_candidate(entry["rule_key"]))
            self.assertIn(
                "widget\tszerkezet\tml",
                (term_dir / "accepted_variants.tsv").read_text(encoding="utf-8"),
            )

    def test_auto_learn_rejects_partial_escalation_fixes(self) -> None:
        sources = ["The widget is small in segment one."]

        def weak(segment: dict[str, object], glossary=None) -> str:
            return "A widget kicsi az egyes szegmensben."

        def strong(segment: dict[str, object], glossary=None) -> str:
            return "A kütyü kicsi az egyes szegmensben."

        def judge(segment: dict[str, object]) -> dict[str, object]:
            return {
                "passed": False,
                "score": 0.2,
                "issues": [{"category": "terminology", "severity": "major", "message": "still bad"}],
            }

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            _write_project_model(project, sources)
            term_dir = tmp / "terminology"
            term_dir.mkdir()
            kb_dir = tmp / "kb"
            out_dir = project / "project/artifacts/translate"
            out_dir.mkdir(parents=True)
            result = translate(project, out_dir, {
                "mock_mode": True,
                "kb_dir": str(kb_dir),
                "terminology_dir": str(term_dir),
                "translator": weak,
                "escalation_translator": strong,
                "semantic_evaluator": judge,
                "semantic_evaluate_all": True,
                "max_repair_attempts": 0,
                "auto_learn_mode": "auto_promote",
                "auto_learn_promotion_threshold": 3,
                "rule_distiller": FakeRuleDistiller([{
                    "type": "glossary", "src_term": "widget",
                    "preferred_hu": "kütyü", "confidence": 0.95,
                }]),
            })
            self.assertEqual(result["auto_learn"]["promoted"], 0)
            self.assertEqual(result["auto_learn"]["staged"], 0)
            self.assertEqual(result["auto_learn"]["wins_seen"], 0)
            self.assertFalse((kb_dir / "rule_candidates.json").exists())

    def test_auto_escalation_never_overwrites_existing_human_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            kb_dir = tmp / "kb"
            term_dir = tmp / "terminology"
            term_dir.mkdir()
            (term_dir / "glossary.tsv").write_text(
                "source_term\tcanonical_hu\tdomain\nbias\telfogultság\tml\n",
                encoding="utf-8",
            )
            cfg = {
                "mock_mode": True,
                "kb_dir": str(kb_dir),
                "terminology_dir": str(term_dir),
                "rule_distiller": FakeRuleDistiller([{
                    "type": "glossary", "src_term": "bias",
                    "preferred_hu": "torzítás", "confidence": 0.95,
                }]),
                "auto_learn_mode": "auto_promote",
                "auto_learn_promotion_threshold": 3,
            }
            wins = [
                (f"p1_b{i}", "The bias is large.", "Az elfogultság nagy.", "A torzítás nagy.")
                for i in range(1, 4)
            ]
            result = _distill_escalation_wins(project, cfg, wins)
            self.assertEqual(result["promoted"], 0)
            glossary = (term_dir / "glossary.tsv").read_text(encoding="utf-8")
            self.assertIn("bias\telfogultság\tml", glossary)
            self.assertNotIn("torzítás", glossary)
            self.assertEqual(
                json.loads((kb_dir / "rule_candidates.json").read_text(encoding="utf-8")), {},
            )

            # The same guard applies to false_friend auto rules and direct auto candidates.
            (term_dir / "false_friends.tsv").write_text(
                "source_term\tforbidden_hu\tpreferred_hu\tcontext_keywords\tdomain\n"
                "bias\telfogultság\ttorzítás\t\tml\n",
                encoding="utf-8",
            )
            auto_gate = record_candidate_rules(
                kb_dir,
                [RuleProposal(
                    rule_type="false_friend", src_term="bias",
                    forbidden_hu="elfogultság", preferred_hu="más", domain="ml",
                )],
                segment_id="esc:p1_b1",
                project_id="proj",
                auto_promote_threshold=1,
                terminology_dir=term_dir,
                source="auto_escalation",
            )
            self.assertEqual(auto_gate["promoted"], [])
            false_friends = (term_dir / "false_friends.tsv").read_text(encoding="utf-8")
            self.assertIn("bias\telfogultság\ttorzítás", false_friends)
            self.assertNotIn("\tmás\t", false_friends)

            # Human-sourced distillation still updates the same key.
            human_gate = record_candidate_rules(
                term_dir.parent / "human_kb",
                [RuleProposal(
                    rule_type="glossary", src_term="bias",
                    preferred_hu="torzítás", domain="ml",
                )],
                segment_id="p1_b1",
                project_id="proj",
                auto_promote_threshold=1,
                terminology_dir=term_dir,
                source="human_edit",
            )
            self.assertEqual(len(human_gate["promoted"]), 1)
            self.assertIn(
                "bias\ttorzítás\tml",
                (term_dir / "glossary.tsv").read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
