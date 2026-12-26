# ruff: noqa: ARG001, ARG002, ARG005, PLR0915, PLR2004
from __future__ import annotations
import json
from pathlib import Path
import pytest
from core.io_utils import write_json
from pipeline.kb import (
    KBPaths,
    kb_stats,
    load_knowledge_base,
    promote_from_mapping,
    segment_rule_hints,
)
from pipeline.knowledge_home import ensure_kb_home, resolve_central_terminology_dir
from pipeline.rule_candidates import (
    approve_rule_candidate,
    list_rule_candidates,
    promote_rule_record,
    record_candidate_rules,
    reject_rule_candidate,
)
from pipeline.rule_distiller import (
    RuleProposal,
    distill_rules,
    has_lexical_change,
    mask_protected_tokens,
    parse_rule_proposals,
)
from translate.escalation import _distill_escalation_wins
from translate.translation_implementation import _distill_reviewed_tsv_rules, translate


def _record(kb, proposals, **kwargs):
    return record_candidate_rules(
        kb.kb_dir, proposals, terminology_dir=kb.terminology_dir, **kwargs
    )


class FakeRuleDistiller:
    def __init__(self, rules: list[dict[str, object]]) -> None:
        self.rules = rules

    def __call__(self, payload: dict[str, object]) -> str:
        return json.dumps({"rules": list(self.rules)})


def _make_rule_tables(term_dir: Path) -> None:
    term_dir.mkdir(parents=True, exist_ok=True)
    (term_dir / "false_friends.tsv").write_text(
        "source_term\tforbidden_hu\tpreferred_hu\tcontext_keywords\tdomain\nbias\telfogultság\ttorzítás\t\tml\nkernel\tmag\tkerne\t\tfinance\n",
        encoding="utf-8",
    )
    (term_dir / "dnt.tsv").write_text(
        "src_pattern\thyphenate_suffix\tdomain\nReLU\t1\tml\n", encoding="utf-8"
    )
    (term_dir / "style_rules.tsv").write_text(
        "trigger_pattern\tbad_pattern\tpreferred_pattern\tdomain\nis computed by\tszámításra kerül\tkiszámítható\tml\n",  # noqa: E501
        encoding="utf-8",
    )


def test_bootstrap_seeds_global_tsvs_and_persists_across_projects(tmp_path: Path):
    kb_root = tmp_path / "central_kb"
    home = ensure_kb_home(kb_root)
    term_dir = home / "terminology"
    assert (term_dir / "glossary.tsv").is_file()
    assert (term_dir / "false_friends.tsv").is_file()
    kb_paths = KBPaths.resolve(kb_dir=kb_root)
    promote_from_mapping(
        {
            "kind": "glossary",
            "source_term": "attention head",
            "preferred_hu": "figyelmi fej",
            "domain": "ml",
        },
        kb_dir=kb_paths.kb_dir,
        terminology_dir=kb_paths.terminology_dir,
    )
    cfg_b = {"kb_dir": str(kb_root)}
    assert resolve_central_terminology_dir(cfg_b) == term_dir.resolve()
    loaded_kb = load_knowledge_base(cfg_b)
    assert any(
        (
            e.source_term == "attention head" and e.canonical_hu == "figyelmi fej"
            for e in loaded_kb.glossary
        )
    )
    stats = kb_stats(kb_root)
    assert stats["counts"]["glossary"] >= 1


def test_masks_protected_tokens_and_detects_punctuation_only_edits():
    masked = mask_protected_tokens("Use $x^2$ with `batch` size 16.")
    assert "$x^2$" not in masked
    assert "`batch`" not in masked
    assert "⟪TOK_" in masked
    assert not has_lexical_change("A modell 16 GB.", "A modell 16 GB!")
    assert has_lexical_change("A modell növeli.", "A modell csökkenti.")


def test_distill_skips_without_lexical_change_and_masks_payload():
    calls: list[dict[str, object]] = []

    def fake_distiller(payload: dict[str, object]) -> str:
        calls.append(dict(payload))
        return json.dumps(
            {
                "rules": [
                    {
                        "type": "glossary",
                        "src_term": "bias",
                        "preferred_hu": "torzítás",
                        "confidence": 0.95,
                    }
                ]
            }
        )

    assert (
        distill_rules("The bias.", "A torzítás.", "A torzítás!", distiller_fn=fake_distiller) == ()
    )
    assert calls == []
    rules = distill_rules(
        "Use $z$ for the bias.",
        "Használd a $z$ jelet az elfogultságra.",
        "Használd a $z$ jelet a torzításra.",
        distiller_fn=fake_distiller,
        domain="ml",
    )
    assert len(rules) == 1
    assert rules[0].rule_type == "glossary"
    assert rules[0].src_term == "bias"
    assert rules[0].preferred_hu == "torzítás"
    assert len(calls) == 1
    assert "$z$" not in str(calls[0]["source_en"])


def test_fail_closed_parser_rejects_invalid_or_long_rules():
    assert parse_rule_proposals("not json") == ()
    assert parse_rule_proposals('{"type": "skip"}') == ()
    assert parse_rule_proposals('{"rules": "bad"}') == ()
    parsed = parse_rule_proposals(
        json.dumps(
            {
                "rules": [
                    {"type": "glossary", "src_term": "bias", "preferred_hu": "torzítás"},
                    {"type": "glossary", "src_term": "x" * 100, "preferred_hu": "y"},
                    {"type": "false_friend", "src_term": "bias", "forbidden_hu": "elfogultság"},
                    {"type": "dnt", "src_term": "ReLU", "hyphenate_suffix": True, "article": "az"},
                    {
                        "type": "style",
                        "src_term": "is computed by",
                        "forbidden_hu": "számításra kerül",
                        "preferred_hu": "kiszámítható",
                    },
                    {
                        "type": "style",
                        "forbidden_hu": "számításra\\s+kerül\\w*",
                        "preferred_hu": "kiszámítható",
                        "is_regex": True,
                    },
                    {
                        "type": "style",
                        "forbidden_hu": "[",
                        "is_regex": True,
                        "preferred_hu": "kiszámítható",
                    },
                    {
                        "type": "style",
                        "forbidden_hu": ".*",
                        "is_regex": True,
                        "preferred_hu": "kiszámítható",
                    },
                    {
                        "type": "domain_rule",
                        "src_term": "bias",
                        "preferred_hu": "eltolási paraméter",
                        "context_keywords": ["layer", "neural"],
                    },
                    {
                        "type": "domain_rule",
                        "src_term": "bias",
                        "preferred_hu": "eltolási paraméter",
                    },
                    {"type": "variant", "src_term": "bias", "preferred_hu": "torzítás"},
                    {"type": "variant", "src_term": "bias"},
                    {"type": "glossary", "src_term": "bias", "preferred_hu": "torzítás"},
                ]
            }
        )
    )
    assert [rule.rule_type for rule in parsed] == [
        "glossary",
        "dnt",
        "style",
        "style",
        "domain_rule",
        "variant",
    ]
    assert parsed[1].article == "az"
    assert not parsed[2].is_regex
    assert parsed[3].is_regex
    assert parsed[3].src_term == ""
    assert parsed[4].context_keywords == ("layer", "neural")
    wrapped = parse_rule_proposals(
        {
            "text": json.dumps(
                {"rules": [{"type": "glossary", "src_term": "widget", "preferred_hu": "kütyü"}]}
            ),
            "usage": {},
        }
    )
    assert [rule.src_term for rule in wrapped] == ["widget"]


def test_two_strike_promotion_deduplicates_and_stores_only_rules(tmp_path: Path, kb_env):
    kb_dir = kb_env.kb_dir
    kb = kb_env.paths
    proposal = RuleProposal(
        rule_type="false_friend",
        src_term="bias",
        forbidden_hu="elfogultság",
        preferred_hu="torzítás",
        domain="ml",
    )
    first = _record(kb, [proposal], segment_id="p1_b1:s1", project_id="proj")
    assert len(first["staged"]) == 1
    assert first["promoted"] == []
    candidates_file = kb_dir / "rule_candidates.json"
    assert candidates_file.is_file()
    assert "source_en" not in candidates_file.read_text(encoding="utf-8")
    assert "bias\telfogultság\ttorzítás" not in (
        kb.terminology_dir / "false_friends.tsv"
    ).read_text(encoding="utf-8")
    second = _record(kb, [proposal], segment_id="p1_b2:s1", project_id="proj")
    assert len(second["promoted"]) == 1
    assert second["staged"] == []
    false_friends = (kb.terminology_dir / "false_friends.tsv").read_text(encoding="utf-8")
    assert "bias\telfogultság\ttorzítás" in false_friends
    assert json.loads(candidates_file.read_text(encoding="utf-8")) == {}


def test_load_knowledge_base_preserves_dnt_and_style_rules(tmp_path: Path):
    from pipeline.kb import load_knowledge_base
    from quality.terminology import TerminologyValidator
    from quality.terminology_kb import TerminologyKnowledgeBase

    term_dir = tmp_path / "terminology"
    term_dir.mkdir()
    (term_dir / "dnt.tsv").write_text(
        "src_pattern\thyphenate_suffix\tdomain\nReLU\t1\tml\n", encoding="utf-8"
    )
    (term_dir / "style_rules.tsv").write_text(
        "trigger_pattern\tbad_pattern\tpreferred_pattern\tdomain\nis computed by\tszámításra kerül\tkiszámítható\tml\n",  # noqa: E501
        encoding="utf-8",
    )
    loaded = load_knowledge_base(
        {"terminology_dir": str(term_dir), "glossary": {"bias": "torzítás"}}
    )
    assert len(loaded.dnt_rules) == 1
    assert len(loaded.style_rules) == 1
    assert loaded.dnt_rules[0].src_pattern == "ReLU"
    assert loaded.style_rules[0].bad_pattern == "számításra kerül"
    validator = TerminologyValidator(loaded, domain="ml")
    dnt_issues = validator.validate_segment(
        "s1",
        "ReLU is computed by the layer.",
        "A rektifikált lineáris egység számításra kerül a rétegben.",
    )
    codes = {issue.rule_id for issue in dnt_issues}
    assert "TERM_DNT_VIOLATION" in codes
    assert "STYLE_RULE_VIOLATION" in codes
    clean = validator.validate_segment(
        "s2", "ReLU is computed by the layer.", "A ReLU-t kiszámítható a rétegben."
    )
    assert {issue.rule_id for issue in clean} == set()
    raw_kb = TerminologyKnowledgeBase.from_directory(term_dir)
    assert len(raw_kb.dnt_rules) == 1
    assert len(raw_kb.style_rules) == 1


def test_approve_reject_candidate_lifecycle(tmp_path: Path, kb_env):
    kb_dir = kb_env.kb_dir
    kb = kb_env.paths
    glossary = RuleProposal(
        rule_type="glossary", src_term="loss function", preferred_hu="veszteségfüggvény"
    )
    dnt = RuleProposal(rule_type="dnt", src_term="ReLU", hyphenate_suffix=True)
    style = RuleProposal(
        rule_type="style",
        src_term="is computed by",
        forbidden_hu="számításra kerül",
        preferred_hu="kiszámítható",
    )
    gate = _record(kb, [glossary, dnt, style], segment_id="s1", project_id="p")
    assert len(gate["staged"]) == 3
    keys = {entry["rule_type"]: entry["rule_key"] for entry in gate["staged"]}
    assert approve_rule_candidate(kb.kb_dir, keys["glossary"], terminology_dir=kb.terminology_dir)
    assert "loss function\tveszteségfüggvény" in (kb.terminology_dir / "glossary.tsv").read_text(
        encoding="utf-8"
    )
    assert reject_rule_candidate(kb.kb_dir, keys["style"])
    assert not reject_rule_candidate(kb.kb_dir, keys["style"])
    from quality.terminology_kb import TerminologyKnowledgeBase

    dnt_entry = list_rule_candidates(kb.kb_dir)[0]
    assert dnt_entry["rule_type"] == "dnt"
    assert approve_rule_candidate(kb.kb_dir, keys["dnt"], terminology_dir=kb.terminology_dir)
    kb2 = TerminologyKnowledgeBase.from_directory(kb.terminology_dir)
    assert any((rule.src_pattern == "ReLU" and rule.hyphenate_suffix for rule in kb2.dnt_rules))
    assert json.loads((kb_dir / "rule_candidates.json").read_text(encoding="utf-8")) == {}


def test_auto_cross_table_conflicts_stage_for_hitl_override(tmp_path: Path):
    tmp = tmp_path
    term_dir = tmp / "terminology"
    term_dir.mkdir()
    (term_dir / "glossary.tsv").write_text(
        "source_term\tcanonical_hu\tdomain\nbias\telfogultság\tml\n", encoding="utf-8"
    )
    kb = KBPaths.resolve(kb_dir=tmp / "kb", terminology_dir=term_dir)
    dnt = RuleProposal(
        rule_type="dnt", src_term="bias", hyphenate_suffix=True, article="az", domain="ml"
    )
    gate = _record(
        kb,
        [dnt],
        segment_id="esc:s1",
        project_id="proj",
        auto_promote_threshold=1,
        source="auto_escalation",
    )
    assert gate["promoted"] == []
    assert len(gate["staged"]) == 1
    conflict = gate["staged"][0]
    assert conflict["status"] == "conflict"
    assert conflict["conflict"] == "conflicts_with_glossary"
    assert conflict["hitl_required"]
    assert not (term_dir / "dnt.tsv").exists()
    assert kb_stats(kb.kb_dir, kb.terminology_dir)["rule_candidates"] == 1
    assert approve_rule_candidate(
        kb.kb_dir, conflict["rule_key"], terminology_dir=kb.terminology_dir
    )
    assert "bias\t1\taz\tml" in (term_dir / "dnt.tsv").read_text(encoding="utf-8")


def test_domain_rule_promotes_and_variant_is_hitl_only(tmp_path: Path):
    from quality.terminology_kb import TerminologyKnowledgeBase

    tmp = tmp_path
    kb = KBPaths.resolve(kb_dir=tmp / "kb", terminology_dir=tmp / "terminology")
    domain_rule = RuleProposal(
        rule_type="domain_rule",
        src_term="widget",
        preferred_hu="kütyü",
        context_keywords=("layer", "neural"),
        domain="ml",
    )
    assert _record(kb, [domain_rule], segment_id="s1", project_id="p")["promoted"] == []
    promoted = _record(kb, [domain_rule], segment_id="s2", project_id="p")["promoted"]
    assert len(promoted) == 1
    domain_tsv = (kb.terminology_dir / "domain_rules.tsv").read_text(encoding="utf-8")
    assert "ml\twidget\tkütyü\tlayer,neural" in domain_tsv
    variant = RuleProposal(
        rule_type="variant", src_term="widget", preferred_hu="szerkezet", domain="ml"
    )
    for index in range(3):
        gate = _record(
            kb,
            [variant],
            segment_id=f"esc:s{index}",
            project_id="p",
            auto_promote_threshold=2,
            source="auto_escalation",
        )
        assert gate["promoted"] == []
        assert len(gate["staged"]) == 1
        assert gate["staged"][0]["hitl_required"]
    assert not (kb.terminology_dir / "accepted_variants.tsv").exists()
    human_gate = _record(kb, [variant], segment_id="s3", project_id="p", source="hitl")
    assert len(human_gate["promoted"]) == 1
    variants = TerminologyKnowledgeBase.from_directory(kb.terminology_dir)
    assert any(
        (
            entry.source_term == "widget" and entry.variant_hu == "szerkezet"
            for entry in variants.accepted_variants
        )
    )


def test_dnt_article_hyphen_enforcement_and_legacy_schema_upgrade(tmp_path: Path):
    from quality.morphology import DeterministicHungarianAnalyzer
    from quality.terminology import TerminologyValidator
    from quality.terminology_kb import TerminologyKnowledgeBase

    term_dir = tmp_path / "terminology"
    term_dir.mkdir()
    (term_dir / "dnt.tsv").write_text(
        "src_pattern\thyphenate_suffix\tarticle\tdomain\nReLU\t1\taz\tml\n", encoding="utf-8"
    )
    kb = TerminologyKnowledgeBase.from_directory(term_dir)
    assert kb.dnt_rules[0].article == "az"
    validator = TerminologyValidator(kb, analyzer=DeterministicHungarianAnalyzer(), domain="ml")
    issues = validator.validate_segment("s1", "ReLU is used here.", "A ReLUval működik.")
    codes = {issue.rule_id for issue in issues}
    assert "TERM_DNT_HYPHEN_MISSING" in codes
    assert "TERM_DNT_ARTICLE_MISMATCH" in codes
    hyphen = next((issue for issue in issues if issue.rule_id == "TERM_DNT_HYPHEN_MISSING"))
    assert hyphen.suggested_fix == "ReLU-val"
    clean = validator.validate_segment("s2", "ReLU is used here.", "az ReLU-val működik.")
    assert {issue.rule_id for issue in clean} == set()
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "dnt.tsv").write_text(
        "src_pattern\thyphenate_suffix\tdomain\nReLU\t1\tml\n", encoding="utf-8"
    )
    legacy_kb = TerminologyKnowledgeBase.from_directory(legacy_dir)
    assert legacy_kb.dnt_rules[0].article == ""
    promoted = promote_rule_record(
        {
            "rule_type": "dnt",
            "src_term": "SGD",
            "hyphenate_suffix": True,
            "article": "az",
            "domain": "ml",
        },
        terminology_dir=legacy_dir,
    )
    assert promoted["action"] == "added"
    upgraded_text = (legacy_dir / "dnt.tsv").read_text(encoding="utf-8")
    assert "src_pattern\thyphenate_suffix\tarticle\tdomain" in upgraded_text
    upgraded = TerminologyKnowledgeBase.from_directory(legacy_dir)
    by_term = {rule.src_pattern: rule for rule in upgraded.dnt_rules}
    assert by_term["ReLU"].article == ""
    assert by_term["SGD"].article == "az"


def test_style_regex_optional_trigger_and_lemma_matching(tmp_path: Path):
    from quality.morphology import DeterministicHungarianAnalyzer
    from quality.terminology import TerminologyValidator
    from quality.terminology_kb import TerminologyKnowledgeBase

    term_dir = tmp_path / "terminology"
    term_dir.mkdir()
    (term_dir / "style_rules.tsv").write_text(
        "trigger_pattern\tbad_pattern\tpreferred_pattern\tis_regex\tdomain\nis computed by\tszámításra kerül\tkiszámítható\t0\tml\n\tnagyon\\s+gyorsan\tgyorsan\t1\tml\n",  # noqa: E501
        encoding="utf-8",
    )
    kb = TerminologyKnowledgeBase.from_directory(term_dir)
    assert len(kb.style_rules) == 2
    assert kb.style_rules[1].is_regex
    assert kb.style_rules[1].trigger_pattern == ""
    validator = TerminologyValidator(kb, analyzer=DeterministicHungarianAnalyzer(), domain="ml")
    inflected = validator.validate_segment(
        "s1", "The loss is computed by the layer.", "A veszteség számításra kerülnek a rétegben."
    )
    assert "STYLE_RULE_VIOLATION" in {issue.rule_id for issue in inflected}
    target_only = validator.validate_segment(
        "s2", "No matching trigger here.", "A modell nagyon gyorsan fut."
    )
    assert "STYLE_RULE_VIOLATION" in {issue.rule_id for issue in target_only}
    invalid_dir = tmp_path / "invalid"
    invalid_dir.mkdir()
    (invalid_dir / "style_rules.tsv").write_text(
        "trigger_pattern\tbad_pattern\tpreferred_pattern\tis_regex\tdomain\n\t[\tkiszámítható\t1\tml\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        TerminologyKnowledgeBase.from_directory(invalid_dir)
    empty_dir = tmp_path / "empty_match"
    empty_dir.mkdir()
    (empty_dir / "style_rules.tsv").write_text(
        "trigger_pattern\tbad_pattern\tpreferred_pattern\tis_regex\tdomain\n\t.*\tkiszámítható\t1\tml\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        TerminologyKnowledgeBase.from_directory(empty_dir)


def test_distills_edited_review_rows_into_promoted_rule_before_context(
    tmp_path: Path, project: Path, write_review, kb_env
):

    class FakeDistiller:
        def __call__(self, payload: dict[str, object]) -> str:
            return json.dumps(
                {
                    "rules": [
                        {
                            "type": "glossary",
                            "src_term": "bias",
                            "preferred_hu": "torzítás",
                            "confidence": 0.9,
                        }
                    ]
                }
            )

    review_dir = project / "project" / "review"
    review_dir.mkdir(parents=True)
    tsv = review_dir / "translate_human_review.tsv"
    write_review(
        tsv,
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "S",
                "source_text": "The bias is large.",
                "target_text": "A nagy elfogultság.",
                "proposed_target_text": "A nagy torzítás.",
            },
            {
                "segment_id": "p1_b2",
                "page": 1,
                "section": "S",
                "source_text": "Bias matters here.",
                "target_text": "Az elfogultság számít.",
                "proposed_target_text": "A torzítás számít.",
            },
        ],
        "translate",
        {"p1_b1": ("needs_review", "false_friend"), "p1_b2": ("needs_review", "false_friend")},
    )
    kb_dir = kb_env.kb_dir
    cfg = {
        "review_tsv_path": str(tsv),
        "kb_dir": str(kb_dir),
        "rule_distiller": FakeDistiller(),
        "auto_distill_rules": True,
        "rule_promotion_threshold": 2,
        "mock_mode": True,
    }
    result = _distill_reviewed_tsv_rules(project, cfg)
    assert result == {"status": "completed", "promoted": 1, "staged": 1}
    glossary = (kb_dir / "terminology" / "glossary.tsv").read_text(encoding="utf-8")
    assert "bias\ttorzítás" in glossary
    assert "A nagy torzítás" not in glossary
    candidates = json.loads((kb_dir / "rule_candidates.json").read_text(encoding="utf-8"))
    assert candidates == {}
    loaded = load_knowledge_base({"kb_dir": str(kb_dir)})
    assert any((e.source_term == "bias" and e.canonical_hu == "torzítás" for e in loaded.glossary))


def test_disabled_and_unconfigured_distillation_are_noops(project: Path):
    assert _distill_reviewed_tsv_rules(project, {"auto_distill_rules": False}) == {
        "status": "disabled",
        "promoted": 0,
        "staged": 0,
    }
    assert _distill_reviewed_tsv_rules(project, {}) == {
        "status": "not_configured",
        "promoted": 0,
        "staged": 0,
    }
    assert _distill_reviewed_tsv_rules(project, {"rule_distiller": lambda payload: "{}"}) == {
        "status": "no_review_tsv",
        "promoted": 0,
        "staged": 0,
    }


def test_distill_reviewed_tsv_respects_auto_flag_blank_rows_and_source_object_ids(
    tmp_path: Path, project: Path, kb_env
):
    tmp = tmp_path
    tsv = tmp / "review.tsv"
    tsv.write_text(
        "alignment_id\tsource_object_ids\tpage\tsection\tsource_text\ttarget_text\tstage\tqa_status\treview_comment\tproposed_target_text\n\tp1_b1\t1\tS\tThe widget is small.\tA widget kicsi.\ttranslate\tneeds_review\t\tA kütyü kicsi.\np1_b2:s1\tp1_b2\t1\tS\t\tA widget kicsi.\ttranslate\tneeds_review\t\tA kütyü kicsi.\n",  # noqa: E501
        encoding="utf-8",
    )
    kb_dir = kb_env.kb_dir
    term_dir = tmp / "terminology"
    distiller = FakeRuleDistiller(
        [{"type": "glossary", "src_term": "widget", "preferred_hu": "kütyü", "confidence": 0.95}]
    )
    disabled = _distill_reviewed_tsv_rules(
        project,
        {
            "review_tsv_path": str(tsv),
            "kb_dir": str(kb_dir),
            "terminology_dir": str(term_dir),
            "auto_distill_rules": False,
            "rule_distiller": distiller,
        },
    )
    assert disabled == {"status": "disabled", "promoted": 0, "staged": 0}
    result = _distill_reviewed_tsv_rules(
        project,
        {
            "review_tsv_path": str(tsv),
            "kb_dir": str(kb_dir),
            "terminology_dir": str(term_dir),
            "auto_distill_rules": True,
            "rule_distiller": distiller,
            "rule_promotion_threshold": 0,
            "mock_mode": True,
        },
    )
    assert result == {"status": "completed", "promoted": 1, "staged": 0}
    assert "widget\tkütyü\tml" in (term_dir / "glossary.tsv").read_text(encoding="utf-8")


def test_segment_rule_hints_matches_only_current_domain_and_rules(tmp_path: Path):
    term_dir = tmp_path / "terminology"
    _make_rule_tables(term_dir)
    cfg = {"terminology_dir": str(term_dir), "terminology_domain": "ml"}
    hints = segment_rule_hints("The ReLU bias is computed by the layer.", cfg)
    assert hints["dnt"] == [{"term": "ReLU", "hyphenate_suffix": True}]
    assert hints["false_friends"] == [{"term": "bias", "avoid": "elfogultság", "use": "torzítás"}]
    assert hints["style_rules"] == [
        {"trigger": "is computed by", "avoid": "számításra kerül", "prefer": "kiszámítható"}
    ]
    assert segment_rule_hints("Nothing matches here.", cfg) == {
        "dnt": [],
        "false_friends": [],
        "domain_rules": [],
        "accepted_variants": [],
        "style_rules": [],
    }
    finance = segment_rule_hints("The kernel is small.", {**cfg, "terminology_domain": "finance"})
    assert finance["false_friends"] == [{"term": "kernel", "avoid": "mag", "use": "kerne"}]


def test_segment_rule_hints_context_priority_structured_dnt_and_variants(tmp_path: Path):
    from pipeline.kb import terminology_hints

    term_dir = tmp_path / "terminology"
    term_dir.mkdir()
    (term_dir / "glossary.tsv").write_text(
        "source_term\tcanonical_hu\tdomain\nwidget\tkütyü\tml\nwidget\teszterga\tfinance\n",
        encoding="utf-8",
    )
    (term_dir / "dnt.tsv").write_text(
        "src_pattern\thyphenate_suffix\tarticle\tdomain\nReLU\t1\taz\tml\n", encoding="utf-8"
    )
    (term_dir / "false_friends.tsv").write_text(
        "source_term\tforbidden_hu\tpreferred_hu\tcontext_keywords\tdomain\nbias\telfogultság\ttorzítás\tlayer,neural\tml\n",
        encoding="utf-8",
    )
    (term_dir / "domain_rules.tsv").write_text(
        "domain\tsource_term\tpreferred_hu\tcontext_keywords\nml\tbias\teltolási paraméter\tlayer,neural\n",  # noqa: E501
        encoding="utf-8",
    )
    (term_dir / "accepted_variants.tsv").write_text(
        "source_term\tvariant_hu\tdomain\noverfitting\ttúlilleszkedés\tml\noverfitting\ttúltanulás\tml\n",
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
        + "\n".join(style_rows)
        + "\n",
        encoding="utf-8",
    )
    cfg = {"terminology_dir": str(term_dir), "terminology_domain": "ml"}
    hints = segment_rule_hints(
        "Each neural layer adds a bias and ReLU prevents overfitting and is computed by the loss.",
        cfg,
    )
    assert hints["dnt"] == [{"term": "ReLU", "hyphenate_suffix": True, "article": "az"}]
    assert hints["false_friends"] == [{"term": "bias", "avoid": "elfogultság", "use": "torzítás"}]
    assert hints["domain_rules"] == [
        {"term": "bias", "use": "eltolási paraméter", "context_keywords": ["layer", "neural"]}
    ]
    assert hints["accepted_variants"] == [
        {"term": "overfitting", "allow": ["túlilleszkedés", "túltanulás"]}
    ]
    assert len(hints["style_rules"]) == 5
    assert hints["style_rules"][0]["trigger"] == "is computed by"
    no_context = segment_rule_hints("Bias affects fairness and ReLU helps.", cfg)
    assert no_context["false_friends"] == []
    assert no_context["domain_rules"] == []
    assert [entry["term"] for entry in no_context["dnt"]] == ["ReLU"]
    assert segment_rule_hints("This is a prelude.", cfg)["dnt"] == []
    assert terminology_hints({"terminology_dir": str(term_dir), "domain": "finance"}) == {
        "widget": "eszterga"
    }


def test_translate_injects_matched_kb_rules_into_worker_payload(
    tmp_path: Path, project: Path, write_model
):
    captured: list[dict[str, object]] = []

    def translator(segment: dict[str, object], glossary=None) -> str:
        captured.append(dict(segment))
        return "A ReLU a rétegben kiszámítható."

    tmp = tmp_path
    write_model(project, texts=["ReLU bias is computed by the layer."])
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
    assert result["passed"]
    assert len(captured) == 1
    kb_rules = captured[0]["kb_rules"]
    assert kb_rules["dnt"][0]["term"] == "ReLU"
    assert kb_rules["dnt"][0]["hyphenate_suffix"]
    assert kb_rules["false_friends"][0]["use"] == "torzítás"
    assert kb_rules["style_rules"][0]["prefer"] == "kiszámítható"


def test_translate_provider_payload_includes_segment_kb_rules():
    from pipeline.llm import build_provider_callables

    captured: list[dict[str, object]] = []

    def transport(payload: dict[str, object]) -> dict[str, object]:
        captured.append(dict(payload))
        return {
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
        }

    providers = build_provider_callables(
        {
            "llm_model": "fake-model",
            "llm_provider": "openai",
            "llm_api": "chat",
            "llm_transport": transport,
        }
    )
    providers["translator"](
        {
            "source_text": "ReLU bias is computed by the layer.",
            "kb_rules": {
                "dnt": ["ReLU"],
                "false_friends": [{"term": "bias", "avoid": "elfogultság", "use": "torzítás"}],
                "style_rules": [],
            },
        },
        {},
    )
    assert "kb_rules" in str(captured[0]["messages"][0]["content"])
    user_payload = json.loads(str(captured[0]["messages"][1]["content"]))
    assert user_payload["kb_rules"]["dnt"] == ["ReLU"]
    assert user_payload["kb_rules"]["false_friends"][0]["avoid"] == "elfogultság"


def test_exact_project_bitext_skips_retranslation_and_proofreading(
    tmp_path: Path, project: Path, write_model
):
    from translate.proofread_implementation import proofread

    tmp = tmp_path
    write_model(project, texts=["Exact sentence stays."])
    committed = project / "project/artifacts/translate"
    committed.mkdir(parents=True, exist_ok=True)
    write_json(
        committed / "translation.json",
        {
            "schema_version": 1,
            "lock_id": "previous-model",
            "page_count": 1,
            "source_language": "en",
            "target_language": "hu",
            "glossary": {},
            "segments": [
                {
                    "segment_id": "p1_b1",
                    "page": 1,
                    "kind": "paragraph",
                    "section": "Methods",
                    "source_text": "Exact sentence stays.",
                    "target_text": "A pontos mondat marad.",
                    "classification": "translatable",
                }
            ],
        },
    )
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
    assert res["passed"]
    seg = res["doc"]["segments"][0]
    assert seg["target_text"] == "A pontos mondat marad."
    assert seg.get("bitext_reused")
    assert calls == []
    proof = proofread(project, tmp / "staged_proof", cfg, translation_path=res["trans_path"])
    assert proof["passed"]
    assert proof["doc"]["segments"][0]["target_text"] == "A pontos mondat marad."
    assert calls == []


def test_project_review_proposal_overrides_committed_bitext(
    tmp_path: Path, project: Path, write_model, write_review
):
    tmp = tmp_path
    write_model(project, texts=["Exact sentence stays."])
    committed = project / "project/artifacts/translate"
    committed.mkdir(parents=True, exist_ok=True)
    write_json(
        committed / "translation.json",
        {
            "schema_version": 1,
            "lock_id": "abc123",
            "page_count": 1,
            "source_language": "en",
            "target_language": "hu",
            "glossary": {},
            "segments": [
                {
                    "segment_id": "p1_b1",
                    "page": 1,
                    "kind": "paragraph",
                    "section": "Methods",
                    "source_text": "Exact sentence stays.",
                    "target_text": "A régi mondat.",
                    "classification": "translatable",
                }
            ],
        },
    )
    review_dir = project / "project/review"
    review_dir.mkdir(parents=True, exist_ok=True)
    write_review(
        review_dir / "translate_human_review.tsv",
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "Methods",
                "source_text": "Exact sentence stays.",
                "target_text": "A régi mondat.",
                "proposed_target_text": "A pontos mondat marad.",
            }
        ],
        "translate",
        {"p1_b1": ("needs_review", "style")},
    )
    assert (
        translate(
            project,
            tmp / "staged",
            {
                "mock_mode": True,
                "kb_dir": str(tmp / "kb"),
                "terminology_dir": str(tmp / "terminology"),
                "review_tsv_path": str(review_dir / "translate_human_review.tsv"),
                "translator": lambda seg, g=None: "WRONG",
                "max_repair_attempts": 0,
            },
        )["doc"]["segments"][0]["target_text"]
        == "A pontos mondat marad."
    )


def test_auto_learn_promotes_only_after_three_zero_defect_escalations(
    tmp_path: Path, project: Path, write_model, kb_env
):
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

    tmp = tmp_path
    write_model(project, texts=sources)
    term_dir = tmp / "terminology"
    term_dir.mkdir()
    kb_dir = kb_env.kb_dir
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
        "rule_distiller": FakeRuleDistiller(
            [
                {
                    "type": "glossary",
                    "src_term": "widget",
                    "preferred_hu": "kütyü",
                    "confidence": 0.95,
                }
            ]
        ),
    }
    result = translate(project, out_dir, cfg)
    assert result["passed"]
    assert result["auto_learn"] == {
        "status": "auto_promote",
        "promoted": 1,
        "staged": 2,
        "wins_seen": 3,
    }
    assert result["escalation_rate"] == 1.0
    ctx = json.loads((out_dir / "context.json").read_text(encoding="utf-8"))
    assert ctx["auto_learn"] == result["auto_learn"]
    assert ctx["escalation_rate"] == 1.0
    assert "rule_distillation" in ctx
    glossary = (term_dir / "glossary.tsv").read_text(encoding="utf-8")
    assert "widget\tkütyü\tml" in glossary
    assert "A kütyü kicsi" not in glossary
    assert "A widget kicsi" not in glossary
    assert (kb_dir / "rule_candidates.json").is_file()
    assert json.loads((kb_dir / "rule_candidates.json").read_text(encoding="utf-8")) == {}


def test_auto_learn_accumulates_candidate_across_multi_file_pages(
    tmp_path: Path, project: Path, kb_env
):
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
        return {
            "passed": False,
            "score": 0.2,
            "issues": [{"category": "terminology", "severity": "major", "message": "term"}],
        }

    tmp = tmp_path
    model_path = project / "project/artifacts/ingest/document_model.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    pages = []
    for page_no, text in enumerate(sources, start=1):
        pages.append(
            {
                "page": page_no,
                "width": 595.0,
                "height": 842.0,
                "source_file": f"file_{page_no}.md",
                "source_index": page_no,
                "source_page": 1,
                "objects": [
                    {
                        "id": f"p{page_no}_b1",
                        "kind": "paragraph",
                        "section": "Methods",
                        "text": text,
                        "reading_order": 1,
                    }
                ],
            }
        )
    write_json(
        model_path,
        {
            "schema_version": 1,
            "source_sha256": "multihash",
            "source_format": "multi",
            "page_count": 3,
            "pages": pages,
            "source_files": [
                {"filename": f"file_{i}.md", "page_start": i, "page_count": 1} for i in range(1, 4)
            ],
        },
    )
    term_dir = tmp / "terminology"
    term_dir.mkdir()
    kb_dir = kb_env.kb_dir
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
        "rule_distiller": FakeRuleDistiller(
            [
                {
                    "type": "glossary",
                    "src_term": "widget",
                    "preferred_hu": "kütyü",
                    "confidence": 0.95,
                }
            ]
        ),
    }
    result = translate(project, out_dir, cfg)
    assert result["passed"]
    assert result["auto_learn"]["promoted"] == 1
    glossary = (term_dir / "glossary.tsv").read_text(encoding="utf-8")
    assert "widget\tkütyü\tml" in glossary


def test_auto_learn_stage_only_keeps_rules_out_of_tsv(tmp_path: Path, project: Path, kb_env):

    class SilentDistiller:
        def __call__(self, payload: dict[str, object]) -> str:
            return json.dumps(
                {
                    "rules": [
                        {
                            "type": "glossary",
                            "src_term": "widget",
                            "preferred_hu": "kütyü",
                            "confidence": 0.95,
                        }
                    ]
                }
            )

    tmp = tmp_path
    kb_dir = kb_env.kb_dir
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
    assert result == {"status": "stage_only", "promoted": 0, "staged": 3, "wins_seen": 3}
    assert not (term_dir / "glossary.tsv").exists()
    candidates_text = (kb_dir / "rule_candidates.json").read_text(encoding="utf-8")
    candidates = json.loads(candidates_text)
    assert len(candidates) == 1
    entry = next(iter(candidates.values()))
    assert entry["source"] == "auto_escalation"
    assert entry["src_term"] == "widget"
    assert entry["confirm_count"] == 3
    assert "The widget is small." not in candidates_text
    assert "A kütyü kicsi." not in candidates_text


def test_auto_learn_stages_variant_rules_for_hitl_only(tmp_path: Path, project: Path, kb_env):

    class VariantDistiller:
        def __call__(self, payload: dict[str, object]) -> str:
            return json.dumps(
                {
                    "rules": [
                        {
                            "type": "variant",
                            "src_term": "widget",
                            "preferred_hu": "szerkezet",
                            "confidence": 0.95,
                        }
                    ]
                }
            )

    tmp = tmp_path
    kb_dir = kb_env.kb_dir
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
    assert result == {"status": "auto_promote", "promoted": 0, "staged": 3, "wins_seen": 3}
    assert not (term_dir / "accepted_variants.tsv").exists()
    candidates = json.loads((kb_dir / "rule_candidates.json").read_text(encoding="utf-8"))
    entry = next(iter(candidates.values()))
    assert entry["hitl_required"]
    assert entry["rule_type"] == "variant"
    assert entry["source"] == "auto_escalation"
    from pipeline.kb import KBPaths
    from pipeline.rule_candidates import approve_rule_candidate

    kb = KBPaths.resolve(kb_dir=kb_dir, terminology_dir=term_dir)
    assert approve_rule_candidate(kb.kb_dir, entry["rule_key"], terminology_dir=kb.terminology_dir)
    assert "widget\tszerkezet\tml" in (term_dir / "accepted_variants.tsv").read_text(
        encoding="utf-8"
    )


def test_auto_learn_rejects_partial_escalation_fixes(
    tmp_path: Path, project: Path, write_model, kb_env
):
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

    tmp = tmp_path
    write_model(project, texts=sources)
    term_dir = tmp / "terminology"
    term_dir.mkdir()
    kb_dir = kb_env.kb_dir
    out_dir = project / "project/artifacts/translate"
    out_dir.mkdir(parents=True)
    result = translate(
        project,
        out_dir,
        {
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
            "rule_distiller": FakeRuleDistiller(
                [
                    {
                        "type": "glossary",
                        "src_term": "widget",
                        "preferred_hu": "kütyü",
                        "confidence": 0.95,
                    }
                ]
            ),
        },
    )
    assert result["auto_learn"]["promoted"] == 0
    assert result["auto_learn"]["staged"] == 0
    assert result["auto_learn"]["wins_seen"] == 0
    assert not (kb_dir / "rule_candidates.json").exists()


def test_auto_escalation_never_overwrites_existing_human_rules(
    tmp_path: Path, project: Path, kb_env
):
    tmp = tmp_path
    kb_dir = kb_env.kb_dir
    term_dir = tmp / "terminology"
    term_dir.mkdir()
    (term_dir / "glossary.tsv").write_text(
        "source_term\tcanonical_hu\tdomain\nbias\telfogultság\tml\n", encoding="utf-8"
    )
    cfg = {
        "mock_mode": True,
        "kb_dir": str(kb_dir),
        "terminology_dir": str(term_dir),
        "rule_distiller": FakeRuleDistiller(
            [
                {
                    "type": "glossary",
                    "src_term": "bias",
                    "preferred_hu": "torzítás",
                    "confidence": 0.95,
                }
            ]
        ),
        "auto_learn_mode": "auto_promote",
        "auto_learn_promotion_threshold": 3,
    }
    wins = [
        (f"p1_b{i}", "The bias is large.", "Az elfogultság nagy.", "A torzítás nagy.")
        for i in range(1, 4)
    ]
    result = _distill_escalation_wins(project, cfg, wins)
    assert result["promoted"] == 0
    glossary = (term_dir / "glossary.tsv").read_text(encoding="utf-8")
    assert "bias\telfogultság\tml" in glossary
    assert "torzítás" not in glossary
    assert json.loads((kb_dir / "rule_candidates.json").read_text(encoding="utf-8")) == {}
    (term_dir / "false_friends.tsv").write_text(
        "source_term\tforbidden_hu\tpreferred_hu\tcontext_keywords\tdomain\nbias\telfogultság\ttorzítás\t\tml\n",
        encoding="utf-8",
    )
    auto_gate = record_candidate_rules(
        kb_dir,
        [
            RuleProposal(
                rule_type="false_friend",
                src_term="bias",
                forbidden_hu="elfogultság",
                preferred_hu="más",
                domain="ml",
            )
        ],
        segment_id="esc:p1_b1",
        project_id="proj",
        auto_promote_threshold=1,
        terminology_dir=term_dir,
        source="auto_escalation",
    )
    assert auto_gate["promoted"] == []
    false_friends = (term_dir / "false_friends.tsv").read_text(encoding="utf-8")
    assert "bias\telfogultság\ttorzítás" in false_friends
    assert "\tmás\t" not in false_friends
    human_gate = record_candidate_rules(
        term_dir.parent / "human_kb",
        [RuleProposal(rule_type="glossary", src_term="bias", preferred_hu="torzítás", domain="ml")],
        segment_id="p1_b1",
        project_id="proj",
        auto_promote_threshold=1,
        terminology_dir=term_dir,
        source="human_edit",
    )
    assert len(human_gate["promoted"]) == 1
    assert "bias\ttorzítás\tml" in (term_dir / "glossary.tsv").read_text(encoding="utf-8")
