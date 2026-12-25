"""Tests for stateless rule distillation and KnowledgeDB candidate gate."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline.rule_distiller import (
    RuleProposal,
    distill_rules,
    has_lexical_change,
    mask_protected_tokens,
    parse_rule_proposals,
    promote_rule_record,
    record_candidate_rules,
)
from ui.knowledge_db import KnowledgeDB


class RuleDistillerTests(unittest.TestCase):
    def test_masks_protected_tokens_and_detects_punctuation_only_edits(self) -> None:
        masked = mask_protected_tokens("Use $x^2$ with `batch` size 16.")
        self.assertNotIn("$x^2$", masked)
        self.assertNotIn("`batch`", masked)
        self.assertIn("⟪TOK_", masked)
        self.assertFalse(has_lexical_change("A modell 16 GB.", "A modell 16 GB!"))
        self.assertTrue(has_lexical_change("A modell növeli.", "A modell csökkenti."))

    def test_distill_skips_without_lexical_change_and_masks_payload(self) -> None:
        calls: list[dict[str, object]] = []

        def fake_distiller(payload: dict[str, object]) -> str:
            calls.append(dict(payload))
            return json.dumps({"rules": [{
                "type": "glossary",
                "src_term": "bias",
                "preferred_hu": "torzítás",
                "confidence": 0.95,
            }]})

        self.assertEqual(
            distill_rules("The bias.", "A torzítás.", "A torzítás!", distiller_fn=fake_distiller),
            (),
        )
        self.assertEqual(calls, [])

        rules = distill_rules(
            "Use $z$ for the bias.",
            "Használd a $z$ jelet az elfogultságra.",
            "Használd a $z$ jelet a torzításra.",
            distiller_fn=fake_distiller,
            domain="ml",
        )
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].rule_type, "glossary")
        self.assertEqual(rules[0].src_term, "bias")
        self.assertEqual(rules[0].preferred_hu, "torzítás")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("$z$", str(calls[0]["source_en"]))

    def test_fail_closed_parser_rejects_invalid_or_long_rules(self) -> None:
        self.assertEqual(parse_rule_proposals("not json"), ())
        self.assertEqual(parse_rule_proposals('{"type": "skip"}'), ())
        self.assertEqual(parse_rule_proposals('{"rules": "bad"}'), ())
        parsed = parse_rule_proposals(json.dumps({"rules": [
            {"type": "glossary", "src_term": "bias", "preferred_hu": "torzítás"},
            {"type": "glossary", "src_term": "x" * 100, "preferred_hu": "y"},
            {"type": "false_friend", "src_term": "bias", "forbidden_hu": "elfogultság"},
            {"type": "dnt", "src_term": "ReLU", "hyphenate_suffix": True, "article": "az"},
            {
                "type": "style", "src_term": "is computed by",
                "forbidden_hu": "számításra kerül", "preferred_hu": "kiszámítható",
            },
            {
                "type": "style", "forbidden_hu": r"számításra\s+kerül\w*",
                "preferred_hu": "kiszámítható", "is_regex": True,
            },
            {
                "type": "style", "forbidden_hu": "[", "is_regex": True,
                "preferred_hu": "kiszámítható",
            },
            {
                "type": "style", "forbidden_hu": ".*", "is_regex": True,
                "preferred_hu": "kiszámítható",
            },
            {
                "type": "domain_rule", "src_term": "bias",
                "preferred_hu": "eltolási paraméter",
                "context_keywords": ["layer", "neural"],
            },
            {
                "type": "domain_rule", "src_term": "bias",
                "preferred_hu": "eltolási paraméter",
            },
            {"type": "variant", "src_term": "bias", "preferred_hu": "torzítás"},
            {"type": "variant", "src_term": "bias"},
            {"type": "glossary", "src_term": "bias", "preferred_hu": "torzítás"},
        ]}))
        self.assertEqual(
            [rule.rule_type for rule in parsed],
            ["glossary", "dnt", "style", "style", "domain_rule", "variant"],
        )
        self.assertEqual(parsed[1].article, "az")
        self.assertFalse(parsed[2].is_regex)
        self.assertTrue(parsed[3].is_regex)
        self.assertEqual(parsed[3].src_term, "")
        self.assertEqual(parsed[4].context_keywords, ("layer", "neural"))
        wrapped = parse_rule_proposals({
            "text": json.dumps({"rules": [{
                "type": "glossary", "src_term": "widget",
                "preferred_hu": "kütyü",
            }]}),
            "usage": {},
        })
        self.assertEqual([rule.src_term for rule in wrapped], ["widget"])


class CandidateGateTests(unittest.TestCase):
    def test_two_strike_promotion_deduplicates_and_stores_only_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kb_dir = Path(td) / "kb"
            kb = KnowledgeDB(kb_dir=kb_dir)
            proposal = RuleProposal(
                rule_type="false_friend", src_term="bias",
                forbidden_hu="elfogultság", preferred_hu="torzítás", domain="ml",
            )
            first = kb.record_candidate_rules([proposal], segment_id="p1_b1:s1", project_id="proj")
            self.assertEqual(len(first["staged"]), 1)
            self.assertEqual(first["promoted"], [])
            candidates_file = kb_dir / "rule_candidates.json"
            self.assertTrue(candidates_file.is_file())
            self.assertNotIn("source_en", candidates_file.read_text(encoding="utf-8"))
            self.assertNotIn(
                "bias\telfogultság\ttorzítás",
                (kb.terminology_dir / "false_friends.tsv").read_text(encoding="utf-8"),
            )

            second = kb.record_candidate_rules([proposal], segment_id="p1_b2:s1", project_id="proj")
            self.assertEqual(len(second["promoted"]), 1)
            self.assertEqual(second["staged"], [])
            false_friends = (kb.terminology_dir / "false_friends.tsv").read_text(encoding="utf-8")
            self.assertIn("bias\telfogultság\ttorzítás", false_friends)
            self.assertEqual(json.loads(candidates_file.read_text(encoding="utf-8")), {})

    def test_load_knowledge_base_preserves_dnt_and_style_rules(self) -> None:
        from pipeline.terminology_loader import load_knowledge_base
        from quality import TerminologyKnowledgeBase, TerminologyValidator

        with tempfile.TemporaryDirectory() as td:
            term_dir = Path(td) / "terminology"
            term_dir.mkdir()
            (term_dir / "dnt.tsv").write_text(
                "src_pattern\thyphenate_suffix\tdomain\nReLU\t1\tml\n",
                encoding="utf-8",
            )
            (term_dir / "style_rules.tsv").write_text(
                "trigger_pattern\tbad_pattern\tpreferred_pattern\tdomain\n"
                "is computed by\tszámításra kerül\tkiszámítható\tml\n",
                encoding="utf-8",
            )
            loaded = load_knowledge_base({
                "terminology_dir": str(term_dir),
                "glossary": {"bias": "torzítás"},
            })
            self.assertEqual(len(loaded.dnt_rules), 1)
            self.assertEqual(len(loaded.style_rules), 1)
            self.assertEqual(loaded.dnt_rules[0].src_pattern, "ReLU")
            self.assertEqual(loaded.style_rules[0].bad_pattern, "számításra kerül")

            validator = TerminologyValidator(loaded, domain="ml")
            dnt_issues = validator.validate_segment(
                "s1", "ReLU is computed by the layer.",
                "A rektifikált lineáris egység számításra kerül a rétegben.",
            )
            codes = {issue.rule_id for issue in dnt_issues}
            self.assertIn("TERM_DNT_VIOLATION", codes)
            self.assertIn("STYLE_RULE_VIOLATION", codes)

            clean = validator.validate_segment(
                "s2", "ReLU is computed by the layer.",
                "A ReLU-t kiszámítható a rétegben.",
            )
            self.assertEqual(
                {issue.rule_id for issue in clean},
                set(),
            )
            raw_kb = TerminologyKnowledgeBase.from_directory(term_dir)
            self.assertEqual(len(raw_kb.dnt_rules), 1)
            self.assertEqual(len(raw_kb.style_rules), 1)

    def test_approve_reject_and_override_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kb_dir = Path(td) / "kb"
            kb = KnowledgeDB(kb_dir=kb_dir)
            glossary = RuleProposal(rule_type="glossary", src_term="loss function", preferred_hu="veszteségfüggvény")
            dnt = RuleProposal(rule_type="dnt", src_term="ReLU", hyphenate_suffix=True)
            style = RuleProposal(
                rule_type="style", src_term="is computed by",
                forbidden_hu="számításra kerül", preferred_hu="kiszámítható",
            )
            gate = kb.record_candidate_rules([glossary, dnt, style], segment_id="s1", project_id="p")
            self.assertEqual(len(gate["staged"]), 3)
            keys = {entry["rule_type"]: entry["rule_key"] for entry in gate["staged"]}

            self.assertTrue(kb.approve_candidate(keys["glossary"]))
            self.assertIn("loss function\tveszteségfüggvény", (kb.terminology_dir / "glossary.tsv").read_text(encoding="utf-8"))
            self.assertTrue(kb.reject_candidate(keys["style"]))
            self.assertFalse(kb.reject_candidate(keys["style"]))

            # DNT promotes through its schema entry and loads cleanly.
            from quality import TerminologyKnowledgeBase
            dnt_entry = kb.list_candidates()[0]
            self.assertEqual(dnt_entry["rule_type"], "dnt")
            self.assertTrue(kb.approve_candidate(keys["dnt"]))
            kb2 = TerminologyKnowledgeBase.from_directory(kb.terminology_dir)
            self.assertTrue(any(rule.src_pattern == "ReLU" and rule.hyphenate_suffix for rule in kb2.dnt_rules))

            first = kb.record_rule_override("missing-rule")
            self.assertEqual(first["override_count"], 1)
            second = kb.record_rule_override("missing-rule")
            self.assertEqual(second["status"], "needs_demotion")
            self.assertTrue((kb_dir / "rule_overrides.json").is_file())
            self.assertEqual(len(kb.list_overrides()), 1)
            self.assertNotIn("missing-rule", kb.list_candidates())
            self.assertEqual(
                json.loads((kb_dir / "rule_candidates.json").read_text(encoding="utf-8")),
                {},
            )

    def test_auto_cross_table_conflicts_stage_for_hitl_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            term_dir = tmp / "terminology"
            term_dir.mkdir()
            (term_dir / "glossary.tsv").write_text(
                "source_term\tcanonical_hu\tdomain\nbias\telfogultság\tml\n",
                encoding="utf-8",
            )
            kb = KnowledgeDB(kb_dir=tmp / "kb", terminology_dir=term_dir)
            dnt = RuleProposal(
                rule_type="dnt", src_term="bias", hyphenate_suffix=True,
                article="az", domain="ml",
            )
            gate = kb.record_candidate_rules(
                [dnt], segment_id="esc:s1", project_id="proj",
                auto_promote_threshold=1, source="auto_escalation",
            )
            self.assertEqual(gate["promoted"], [])
            self.assertEqual(len(gate["staged"]), 1)
            conflict = gate["staged"][0]
            self.assertEqual(conflict["status"], "conflict")
            self.assertEqual(conflict["conflict"], "conflicts_with_glossary")
            self.assertTrue(conflict["hitl_required"])
            self.assertFalse((term_dir / "dnt.tsv").exists())
            self.assertEqual(kb.stats()["rule_candidates"], 1)
            self.assertTrue(kb.approve_candidate(conflict["rule_key"]))
            self.assertIn(
                "bias\t1\taz\tml",
                (term_dir / "dnt.tsv").read_text(encoding="utf-8"),
            )

    def test_domain_rule_promotes_and_variant_is_hitl_only(self) -> None:
        from quality import TerminologyKnowledgeBase

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kb = KnowledgeDB(kb_dir=tmp / "kb", terminology_dir=tmp / "terminology")
            domain_rule = RuleProposal(
                rule_type="domain_rule",
                src_term="widget",
                preferred_hu="kütyü",
                context_keywords=("layer", "neural"),
                domain="ml",
            )
            self.assertEqual(
                kb.record_candidate_rules(
                    [domain_rule], segment_id="s1", project_id="p",
                )["promoted"], [],
            )
            promoted = kb.record_candidate_rules(
                [domain_rule], segment_id="s2", project_id="p",
            )["promoted"]
            self.assertEqual(len(promoted), 1)
            domain_tsv = (kb.terminology_dir / "domain_rules.tsv").read_text(encoding="utf-8")
            self.assertIn("ml\twidget\tkütyü\tlayer,neural", domain_tsv)

            variant = RuleProposal(
                rule_type="variant", src_term="widget",
                preferred_hu="szerkezet", domain="ml",
            )
            for index in range(3):
                gate = kb.record_candidate_rules(
                    [variant], segment_id=f"esc:s{index}", project_id="p",
                    auto_promote_threshold=2, source="auto_escalation",
                )
                self.assertEqual(gate["promoted"], [])
                self.assertEqual(len(gate["staged"]), 1)
                self.assertTrue(gate["staged"][0]["hitl_required"])
            self.assertFalse((kb.terminology_dir / "accepted_variants.tsv").exists())
            human_gate = kb.record_candidate_rules(
                [variant], segment_id="s3", project_id="p", source="hitl",
            )
            self.assertEqual(len(human_gate["promoted"]), 1)
            variants = TerminologyKnowledgeBase.from_directory(kb.terminology_dir)
            self.assertTrue(any(
                entry.source_term == "widget" and entry.variant_hu == "szerkezet"
                for entry in variants.accepted_variants
            ))

    def test_dnt_article_hyphen_enforcement_and_legacy_schema_upgrade(self) -> None:
        from quality import DeterministicHungarianAnalyzer, TerminologyKnowledgeBase
        from quality import TerminologyValidator

        with tempfile.TemporaryDirectory() as td:
            term_dir = Path(td) / "terminology"
            term_dir.mkdir()
            (term_dir / "dnt.tsv").write_text(
                "src_pattern\thyphenate_suffix\tarticle\tdomain\n"
                "ReLU\t1\taz\tml\n",
                encoding="utf-8",
            )
            kb = TerminologyKnowledgeBase.from_directory(term_dir)
            self.assertEqual(kb.dnt_rules[0].article, "az")
            validator = TerminologyValidator(
                kb, analyzer=DeterministicHungarianAnalyzer(), domain="ml",
            )
            issues = validator.validate_segment(
                "s1", "ReLU is used here.", "A ReLUval működik.",
            )
            codes = {issue.rule_id for issue in issues}
            self.assertIn("TERM_DNT_HYPHEN_MISSING", codes)
            self.assertIn("TERM_DNT_ARTICLE_MISMATCH", codes)
            hyphen = next(issue for issue in issues if issue.rule_id == "TERM_DNT_HYPHEN_MISSING")
            self.assertEqual(hyphen.suggested_fix, "ReLU-val")
            clean = validator.validate_segment(
                "s2", "ReLU is used here.", "az ReLU-val működik.",
            )
            self.assertEqual({issue.rule_id for issue in clean}, set())

            # Legacy 3-column dnt.tsv stays readable and upgrades on promotion.
            legacy_dir = Path(td) / "legacy"
            legacy_dir.mkdir()
            (legacy_dir / "dnt.tsv").write_text(
                "src_pattern\thyphenate_suffix\tdomain\nReLU\t1\tml\n",
                encoding="utf-8",
            )
            legacy_kb = TerminologyKnowledgeBase.from_directory(legacy_dir)
            self.assertEqual(legacy_kb.dnt_rules[0].article, "")
            promoted = promote_rule_record(
                {
                    "rule_type": "dnt", "src_term": "SGD", "hyphenate_suffix": True,
                    "article": "az", "domain": "ml",
                },
                terminology_dir=legacy_dir,
            )
            self.assertEqual(promoted["action"], "added")
            upgraded_text = (legacy_dir / "dnt.tsv").read_text(encoding="utf-8")
            self.assertIn("src_pattern\thyphenate_suffix\tarticle\tdomain", upgraded_text)
            upgraded = TerminologyKnowledgeBase.from_directory(legacy_dir)
            by_term = {rule.src_pattern: rule for rule in upgraded.dnt_rules}
            self.assertEqual(by_term["ReLU"].article, "")
            self.assertEqual(by_term["SGD"].article, "az")

    def test_style_regex_optional_trigger_and_lemma_matching(self) -> None:
        from quality import DeterministicHungarianAnalyzer, TerminologyKnowledgeBase
        from quality import TerminologyValidator

        with tempfile.TemporaryDirectory() as td:
            term_dir = Path(td) / "terminology"
            term_dir.mkdir()
            (term_dir / "style_rules.tsv").write_text(
                "trigger_pattern\tbad_pattern\tpreferred_pattern\tis_regex\tdomain\n"
                "is computed by\tszámításra kerül\tkiszámítható\t0\tml\n"
                "\tnagyon\\s+gyorsan\tgyorsan\t1\tml\n",
                encoding="utf-8",
            )
            kb = TerminologyKnowledgeBase.from_directory(term_dir)
            self.assertEqual(len(kb.style_rules), 2)
            self.assertTrue(kb.style_rules[1].is_regex)
            self.assertEqual(kb.style_rules[1].trigger_pattern, "")
            validator = TerminologyValidator(
                kb, analyzer=DeterministicHungarianAnalyzer(), domain="ml",
            )
            inflected = validator.validate_segment(
                "s1", "The loss is computed by the layer.",
                "A veszteség számításra kerülnek a rétegben.",
            )
            self.assertIn("STYLE_RULE_VIOLATION", {issue.rule_id for issue in inflected})
            target_only = validator.validate_segment(
                "s2", "No matching trigger here.",
                "A modell nagyon gyorsan fut.",
            )
            self.assertIn("STYLE_RULE_VIOLATION", {issue.rule_id for issue in target_only})

            invalid_dir = Path(td) / "invalid"
            invalid_dir.mkdir()
            (invalid_dir / "style_rules.tsv").write_text(
                "trigger_pattern\tbad_pattern\tpreferred_pattern\tis_regex\tdomain\n"
                "\t[\tkiszámítható\t1\tml\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                TerminologyKnowledgeBase.from_directory(invalid_dir)

            empty_dir = Path(td) / "empty_match"
            empty_dir.mkdir()
            (empty_dir / "style_rules.tsv").write_text(
                "trigger_pattern\tbad_pattern\tpreferred_pattern\tis_regex\tdomain\n"
                "\t.*\tkiszámítható\t1\tml\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                TerminologyKnowledgeBase.from_directory(empty_dir)


if __name__ == "__main__":
    unittest.main()
