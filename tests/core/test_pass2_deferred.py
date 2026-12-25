from __future__ import annotations

from pathlib import Path

import pytest

from core.errors import BudgetExceededError
from pipeline.pre_translation import (
    analyze_segments,
    check_protected_and_glossary,
    extract_named_entities,
)
from pipeline.semantic_qa import evaluate_semantic_qa
from core.budget import aggregate_api_usage, record_api_call
from core.execution import invoke_tracked_callable


def _sample_segments():
    return [
        {
            "segment_id": "seg_1",
            "page": 1,
            "section": "Introduction",
            "source_text": "See ISO 27001 and $E = mc^2$ at https://example.com [1] for GPU acceleration.",
        },
        {
            "segment_id": "seg_2",
            "page": 2,
            "section": "Methods",
            "source_text": "Deep Learning models use `cudaMalloc` on NVIDIA Quadro hardware (Smith, 2020).",
        },
    ]


def test_pre_translation_analysis_extracts_protected_ner_glossary_and_context():
    segs = _sample_segments()
    analysis = analyze_segments(
        segs,
        glossary={"acceleration": "gyorsítás", "hardware": "hardver"},
        source_language="en",
        target_language="hu",
    )
    assert analysis["source_language"] == "en"
    assert analysis["target_language"] == "hu"
    assert "ISO 27001" in analysis["named_entities"]
    assert "GPU" in analysis["named_entities"]
    # Generic title-case topic phrases are not named entities.
    assert "Deep Learning" not in analysis["named_entities"]

    s1 = analysis["segments"][0]
    tokens = {t["token"] for t in s1["protected_tokens"]}
    assert "$E = mc^2$" in tokens
    assert "https://example.com" in tokens
    assert "[1]" in tokens
    assert s1["glossary_hits"] == {"acceleration": "gyorsítás"}
    assert s1["adjacent_context"]["next_segment_id"] == "seg_2"
    assert s1["adjacent_context"]["cross_page_continuation"] is True

    s2 = analysis["segments"][1]
    tokens2 = {t["token"] for t in s2["protected_tokens"]}
    assert "`cudaMalloc`" in tokens2
    assert "(Smith, 2020)" in tokens2
    assert s2["adjacent_context"]["prev_segment_id"] == "seg_1"


def test_generic_title_phrases_are_not_named_entities():
    entities = set(extract_named_entities(
        "The Language Models, Image Models, Deep Learning, The Basics and "
        "The Advanced parts use PyTorch. Rasool Fakoor and Hugging Face contributed."
    ))
    for phrase in (
        "Language Models", "Image Models", "Deep Learning",
        "The Basics", "The Advanced",
    ):
        assert phrase not in entities
    assert "Rasool Fakoor" in entities
    assert "Hugging Face" in entities
    # Headings/titles skip Title Case proper-noun matching entirely.
    assert extract_named_entities("About This Book", kind="heading2") == []
    assert extract_named_entities("The Standard Imports", kind="heading3") == []
    assert extract_named_entities("Since July 2026", kind="paragraph") == []
    assert "Rasool Fakoor" in extract_named_entities("Rasool Fakoor contributed.", kind="paragraph")


def test_protected_and_glossary_validation_with_decision_override():
    segs = [
        {
            "segment_id": "seg_1",
            "source_text": "GPU acceleration uses $x + 1$ [1].",
            "target_text": "GPU gyorsítás $x + 1$ [1] használatával.",
        }
    ]
    assert check_protected_and_glossary(segs, glossary={"acceleration": "gyorsítás"}) == []

    # Missing protected math token and glossary term
    bad = [
        {
            "segment_id": "seg_1",
            "source_text": "GPU acceleration uses $x + 1$ [1].",
            "target_text": "GPU sebesség [1] használatával.",
        }
    ]
    issues = check_protected_and_glossary(bad, glossary={"acceleration": "gyorsítás"})
    codes = {i["code"] for i in issues}
    assert "protected_token_missing" in codes
    assert "glossary_term_missing" in codes

    # Human decision overrides glossary requirement, but still enforces protected tokens
    issues_with_decision = check_protected_and_glossary(
        bad,
        glossary={"acceleration": "gyorsítás"},
        decisions={"seg_1": "GPU sebesség [1] használatával."},
    )
    codes_dec = {i["code"] for i in issues_with_decision}
    assert "protected_token_missing" in codes_dec
    assert "glossary_term_missing" not in codes_dec


def test_usage_tracker_aggregation_and_budget_ceiling(tmp_path: Path):
    def fake_translator(seg, glossary):
        return {
            "text": f"HU: {seg['source_text']}",
            "usage": {
                "provider": "openrouter",
                "model": "deepseek/deepseek-v4.1-flash",
                "input_tokens": 100,
                "output_tokens": 50,
                "cost_usd": 0.0025,
                "cache_hit": False,
            },
        }

    cfg = {"run_id": "run-1", "budget_usd": 0.01}
    out = invoke_tracked_callable(
        fake_translator,
        {"source_text": "Hello"},
        {},
        project=tmp_path,
        phase="translate",
        config=cfg,
    )
    assert out == "HU: Hello"

    record_api_call(
        tmp_path,
        phase="translate",
        run_id="run-1",
        provider="openrouter",
        model="deepseek/deepseek-v4.1-flash",
        input_tokens=80,
        output_tokens=20,
        cost_usd=0.0015,
        cache_hit=True,
        budget_usd=0.01,
    )

    usage = aggregate_api_usage(tmp_path, run_id="run-1")
    assert usage["provider_calls"] == 2
    assert usage["cache_hits"] == 1
    assert usage["input_tokens"] == 180
    assert usage["output_tokens"] == 70
    assert usage["total_tokens"] == 250
    assert usage["total_cost_usd"] == pytest.approx(0.004)
    assert "translate" in usage["by_phase"]
    assert "openrouter" in usage["by_provider"]

    # Exceeding budget ceiling raises BudgetExceededError
    with pytest.raises(BudgetExceededError):
        record_api_call(
            tmp_path,
            phase="translate",
            run_id="run-1",
            provider="openrouter",
            cost_usd=0.02,
            budget_usd=0.01,
        )


def test_semantic_qa_and_reverse_translation(tmp_path: Path):
    segs = [
        {
            "segment_id": "seg_1",
            "source_text": "The neural network trains on GPU clusters efficiently.",
            "target_text": "A neurális hálózat hatékonyan tanul GPU fürtökön.",
        }
    ]

    # Good reverse translation passes
    good_rev = lambda tgt, src_l, tgt_l: {
        "text": "The neural network learns efficiently on GPU clusters.",
        "usage": {"provider": "mock", "input_tokens": 20, "output_tokens": 20, "cost_usd": 0.0001},
    }
    res_ok = evaluate_semantic_qa(
        segs,
        source_language="en",
        target_language="hu",
        config={"run_id": "r2", "reverse_translator": good_rev, "semantic_similarity_threshold": 0.4},
        project=tmp_path,
        phase="translate",
    )
    assert res_ok["passed"] is True
    assert len(res_ok["reverse_checked"]) == 1
    assert aggregate_api_usage(tmp_path, run_id="r2")["provider_calls"] == 1

    # Bad reverse translation fails
    bad_rev = lambda tgt, src_l, tgt_l: "Completely unrelated banana recipe."
    res_bad = evaluate_semantic_qa(
        segs,
        source_language="en",
        target_language="hu",
        config={"run_id": "r2", "reverse_translator": bad_rev, "semantic_similarity_threshold": 0.4},
        project=tmp_path,
        phase="translate",
    )
    assert res_bad["passed"] is False
    assert any(i["code"] == "reverse_translation_mismatch" for i in res_bad["issues"])

    # Truncation heuristic flags severe truncation
    truncated = [
        {
            "segment_id": "seg_2",
            "source_text": "This is a sufficiently long technical sentence explaining distributed GPU memory.",
            "target_text": "Rövid.",
        }
    ]
    res_trunc = evaluate_semantic_qa(
        truncated,
        source_language="en",
        target_language="hu",
        config={},
    )
    assert res_trunc["passed"] is False
    assert any(i["code"] == "semantic_length_truncation" for i in res_trunc["issues"])
