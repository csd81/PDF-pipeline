# ruff: noqa: ARG001, ARG002, ARG005, PLR0915, PLR2004
from __future__ import annotations
import csv
import functools
import pytest
import json
from pathlib import Path
from unittest.mock import patch
import pymupdf
from core.execution import run_bounded
from pipeline.cli import build_config, build_parser
from pipeline.llm import build_provider_callables
from pipeline.orchestrator import PhaseOrchestrator
from pipeline.pre_translation import mask_protected
from pipeline.review_tsv import review_tsv_path
from pipeline.semantic_qa import evaluate_semantic_qa
from pipeline.state import phase_config_fingerprint
from translate.escalation import _segment_issues
from translate.implementation import _ensure_translation_review
from translate.prose_groups import (
    assemble_prose_groups,
    parse_tagged_translation,
    translate_prose_groups,
)
from translate.validator import proofread_val_validate, translation_val_validate


def test_skipped_segment_breaks_prose_group():
    first = {"page": 1, "kind": "paragraph", "source_text": "Start of"}
    last = {**first, "source_text": "another paragraph."}
    pending = [(0, first), (2, last)]
    assert assemble_prose_groups(pending) == [[pending[0]], [pending[1]]]


def test_batch_preserves_all_constraints_and_outer_context(tmp_path):
    pending = [
        (
            i,
            {
                "page": 1,
                "kind": "paragraph",
                "source_text": f"{term} {i}",
                "glossary_hits": {term: target},
                "named_entities": [term],
                "protected_tokens": [{"kind": "number", "token": str(i)}],
                "adjacent_context": {"prev_segment_id": i - 1, "next_segment_id": i + 1},
            },
        )
        for i, (term, target) in enumerate([("model", "modell"), ("layer", "réteg")])
    ]
    calls = []

    def translate(segment, glossary):
        calls.append(segment)
        return segment["source_text"]

    targets = [None, None]
    translate_prose_groups(pending, targets, translate, {}, tmp_path, {})
    (batch,) = calls
    assert batch["glossary_hits"] == {"model": "modell", "layer": "réteg"}
    assert batch["named_entities"] == ["model", "layer"]
    assert [t["token"] for t in batch["protected_tokens"] if t["kind"] == "number"] == ["0", "1"]
    assert batch["adjacent_context"]["prev_segment_id"] == -1
    assert batch["adjacent_context"]["next_segment_id"] == 2
    assert targets == ["model 0", "layer 1"]


def test_prose_translation_reports_group_progress(tmp_path):
    pending = [
        (0, {"page": 1, "kind": "paragraph", "source_text": "First one."}),
        (1, {"page": 2, "kind": "paragraph", "source_text": "Second two."}),
    ]

    def translate(segment, glossary):
        return f"HU: {segment['source_text']}"

    progress_events = []
    targets = [None, None]
    translate_prose_groups(
        pending,
        targets,
        translate,
        {},
        tmp_path,
        {"provider_max_workers": 2},
        progress=progress_events.append,
    )
    assert progress_events[0] == "Prose translation started: 2 segment(s) in 2 group(s)"
    assert any(("1/2 group(s), 1/2 segment(s) done" in line for line in progress_events))
    assert any(("2/2 group(s), 2/2 segment(s) done" in line for line in progress_events))
    assert targets == ["HU: First one.", "HU: Second two."]


@pytest.mark.parametrize(
    "text",
    [
        "[[SEG0]]ok[[/SEG0]][[/SEG1]]",
        "[[SEG0]][[SEG1]]nested[[/SEG1]][[/SEG0]]",
        "[[SEG0]]  [[/SEG0]]",
        "[[SEG00]]wrong[[/SEG00]]",
    ],
)
def test_invalid_tags_trigger_segment_fallback(text):
    assert parse_tagged_translation(text, 1) is None


def test_valid_tags_are_returned_in_segment_order():
    assert parse_tagged_translation("[[SEG1]]b[[/SEG1]] [[SEG0]]a[[/SEG0]]", 2) == ["a", "b"]


def test_fingerprints_distinguish_paths_and_partials():
    assert phase_config_fingerprint(
        "ingest", {"source_pdf": Path("a.pdf")}
    ) != phase_config_fingerprint("ingest", {"source_pdf": Path("b.pdf")})

    def translator(seg, glossary, a=None):
        return a

    assert phase_config_fingerprint(
        "translate", {"translator": functools.partial(translator, a="old")}
    ) != phase_config_fingerprint(
        "translate", {"translator": functools.partial(translator, a="new")}
    )


def test_translator_callable_change_invalidates_resume(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42",
            "bbox": [36, 36, 500, 100],
        }
    ]

    def translator_original(seg, glossary):
        return "Eredeti érték 42"

    def translator_updated(seg, glossary):
        return "Új érték 42"

    pdf = sample_pdf
    base = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": regions},
    }
    cfg1 = {**base, "translator": translator_original}
    assert PhaseOrchestrator(project, config=cfg1).run().status == "complete"
    cfg2 = {**base, "translator": translator_updated}
    rerun = PhaseOrchestrator(project, config=cfg2, resume=True).run()
    assert rerun.status == "complete", rerun.to_dict()
    by_phase = {r.phase: r.skipped for r in rerun.records}
    assert by_phase["ingest"]
    assert not by_phase["translate"]
    assert "Új érték 42" in (project / "results/target.md").read_text(encoding="utf-8")


def test_translate_batches_label_translations(project: Path):
    from translate.figure_implementation import translate_images

    p5_dir = project / "project/artifacts/ingest"
    p6_dir = project / "project/artifacts/translate"
    p5_dir.mkdir(parents=True)
    p6_dir.mkdir(parents=True)
    (p5_dir / "document_model.json").write_text(
        json.dumps(
            {
                "source_sha256": "L1",
                "page_count": 2,
                "pages": [
                    {
                        "page": 1,
                        "width": 500,
                        "height": 700,
                        "assets": [],
                        "objects": [
                            {
                                "id": "p1_f1",
                                "kind": "figure",
                                "text": "Fig 1",
                                "bbox": [30, 30, 300, 300],
                                "labels": [
                                    {
                                        "label_id": "p1_f1_l1",
                                        "text": "Input",
                                        "bbox": [40, 40, 120, 70],
                                    },
                                    {
                                        "label_id": "p1_f1_l2",
                                        "text": "Output",
                                        "bbox": [140, 40, 220, 70],
                                    },
                                ],
                            }
                        ],
                    },
                    {
                        "page": 2,
                        "width": 500,
                        "height": 700,
                        "assets": [],
                        "objects": [
                            {
                                "id": "p2_f1",
                                "kind": "figure",
                                "text": "Fig 2",
                                "bbox": [30, 30, 300, 300],
                                "labels": [
                                    {
                                        "label_id": "p2_f1_l1",
                                        "text": "Loss",
                                        "bbox": [40, 40, 120, 70],
                                    }
                                ],
                            }
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (p6_dir / "context.json").write_text(json.dumps({"glossary": {}}), encoding="utf-8")
    out_dir = project / "staging"
    out_dir.mkdir()
    cfg = {
        "provider_max_workers": 4,
        "figure_translator": lambda lbl, g: "HU " + lbl["source_text"],
    }
    batch_sizes: list[int] = []
    real_run_bounded = run_bounded

    def spy_run_bounded(func, items, max_workers=None):
        batch_sizes.append(len(items))
        return real_run_bounded(func, items, max_workers)

    with patch(
        "translate.figure_implementation.run_bounded", side_effect=spy_run_bounded
    ) as bounded:
        res = translate_images(project, out_dir, cfg)
    assert res["passed"]
    assert bounded.call_count == 1
    assert batch_sizes == [3]
    assert res["doc"]["lock_id"] == "L1"
    assert res["doc"]["figures"]["p1_f1"]["labels"][0]["target_text"] == "HU Input"


def test_cli_strong_model_and_review_tsv_flags():
    args = build_parser().parse_args(
        [
            "run",
            "x.pdf",
            "--model",
            "weak-model",
            "--strong-model",
            "strong-model",
            "--review-tsv",
            "review.tsv",
            "--strong-provider",
            "openrouter",
            "--strong-api-key-env",
            "OTHER_KEY",
        ]
    )
    cfg = build_config(args)
    assert cfg["llm_strong_model"] == "strong-model"
    assert cfg["llm_strong_provider"] == "openrouter"
    assert cfg["llm_strong_base_url"] == "https://openrouter.ai/api/v1"
    assert cfg["llm_strong_api_key_env"] == "OTHER_KEY"
    assert cfg["review_tsv_path"] == "review.tsv"
    providers = build_provider_callables(cfg)
    assert "escalation_translator" in providers
    assert callable(providers["escalation_translator"])


def test_structural_en_caption_style_cross_ref_matches_hungarian():
    from quality.checks import _structural_segment_issues

    issues = _structural_segment_issues(
        "p9_r10",
        "1. Figure: Structure of a neural network (Source: IBM) [4]",
        "1. ábra: Egy neurális hálózat felépítése (Forrás: IBM) [4]",
    )
    assert issues == []


def test_p6_failed_strong_fallback_does_not_mutate_decisions_json(
    tmp_path: Path, minimal_pdf: bytes
):
    root = tmp_path
    project = root / "proj"
    pdf = root / "sample.pdf"
    pdf.write_bytes(minimal_pdf)
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "The error increases as the temperature rises.",
            "bbox": [36, 36, 500, 100],
        }
    ]

    def weak(seg, glossary=None):
        return {"text": "A hiba csökken, ahogy a hőmérséklet emelkedik.", "usage": {}}

    def strong(seg, glossary=None):
        strong_calls.append(seg)
        return {"text": "A hiba csökken.", "usage": {}}

    def judge(seg):
        return {
            "passed": True,
            "score": 0.2,
            "issues": [{"category": "polarity", "severity": "major", "message": "wrong direction"}],
        }

    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": regions},
        "translator": weak,
        "escalation_translator": strong,
        "semantic_evaluator": judge,
        "semantic_evaluate_all": True,
        "human_review_fallback": "strong",
        "max_repair_attempts": 0,
    }
    strong_calls: list[dict[str, object]] = []
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "validation_failed"
    assert res.failed_phase == "translate"
    assert len(strong_calls) == 1
    assert not (project / "decisions.json").exists()


def test_p6_sentence_assembly_maps_translation_back_to_tagged_segments(tmp_path: Path):
    from translate.translation_implementation import _translate_prose_groups

    pending = [
        (
            0,
            {
                "segment_id": "p1_b1",
                "page": 1,
                "kind": "paragraph",
                "source_text": "This sentence starts on page one and",
                "bbox": [36, 760, 500, 775],
            },
        ),
        (
            1,
            {
                "segment_id": "p2_b1",
                "page": 2,
                "kind": "paragraph",
                "source_text": "continues on page two with value 42.",
                "bbox": [36, 40, 500, 55],
            },
        ),
        (
            2,
            {
                "segment_id": "p2_b2",
                "page": 2,
                "kind": "paragraph",
                "source_text": "Another sentence 7.",
                "bbox": [36, 100, 500, 115],
            },
        ),
    ]
    seen_sources = []

    def translator(seg, glossary):
        source = str(seg.get("source_text") or "")
        seen_sources.append(source)
        if "[[SEG0]]" in source:
            return (
                source.replace("This sentence starts", "Ez a mondat kezdődik")
                .replace("continues on page two", "folytatódik a kettes oldalon")
                .replace("Another sentence", "Egy másik mondat")
            )
        return source.replace("Another sentence", "Egy másik mondat")

    targets: list[str | None] = [None, None, None]
    _translate_prose_groups(pending, targets, translator, {}, tmp_path, {"provider_max_workers": 2})
    assert len(seen_sources) == 2
    tagged = [source for source in seen_sources if "[[SEG0]]" in source]
    assert len(tagged) == 1
    assert "[[SEG1]]" in tagged[0]
    assert "Ez a mondat kezdődik" in targets[0]
    assert "folytatódik a kettes oldalon" in targets[1]
    assert "[[SEG" not in targets[0]
    assert "[[SEG" not in targets[1]
    assert targets[2] == "Egy másik mondat 7."


def test_p6_sentence_assembly_falls_back_to_individual_when_tags_missing(tmp_path: Path):
    from translate.translation_implementation import _translate_prose_groups

    pending = [
        (
            0,
            {
                "segment_id": "a",
                "page": 1,
                "kind": "paragraph",
                "source_text": "First fragment of",
                "bbox": [36, 36, 500, 50],
            },
        ),
        (
            1,
            {
                "segment_id": "b",
                "page": 1,
                "kind": "paragraph",
                "source_text": "the same sentence.",
                "bbox": [36, 55, 500, 69],
            },
        ),
    ]
    calls = []

    def translator(seg, glossary):
        calls.append(str(seg.get("source_text") or ""))
        return f"HU:{seg.get('segment_id') or ''!s}"

    targets: list[str | None] = [None, None]
    _translate_prose_groups(pending, targets, translator, {}, tmp_path, {"provider_max_workers": 2})
    assert len(calls) == 3
    assert targets == ["HU:a", "HU:b"]


def test_structural_subfigure_ref_with_dot_letter_matches():
    from quality.checks import _structural_segment_issues

    issues = _structural_segment_issues(
        "s1", "See Figure 1a for details.", "Lásd az 1.a ábrát a részletekért."
    )
    assert issues == []


def test_translate_does_not_read_sentence_memory(
    tmp_path: Path, project: Path, kb_env, write_model
):
    from translate.translation_implementation import translate

    write_model(
        project,
        sha="abc123",
        pages=[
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
                    }
                ],
            }
        ],
    )
    kb_dir = kb_env.kb_dir
    kb_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = translate(
        project, out_dir, {"mock_mode": True, "kb_dir": str(kb_dir), "max_repair_attempts": 0}
    )
    assert result["passed"]


def test_prose_group_payload_uses_rules_not_sentence_examples(tmp_path: Path):
    from translate.prose_groups import translate_prose_groups

    pending = [
        (0, {"segment_id": "s1", "page": 1, "kind": "paragraph", "source_text": "First part of"}),
        (1, {"segment_id": "s2", "page": 1, "kind": "paragraph", "source_text": "the sentence."}),
    ]
    seen: list[dict[str, object]] = []

    def fake_translate(seg, glossary):
        seen.append(dict(seg))
        return "[[SEG0]]Első rész[[/SEG0]] [[SEG1]]a mondatból.[[/SEG1]]"

    targets: list[str | None] = [None, None]
    translate_prose_groups(pending, targets, fake_translate, {}, tmp_path, {})
    assert len(seen) == 1


def test_openai_responses_preserves_reasoning_effort_in_provider_callables():
    from pipeline.llm import build_provider_callables

    seen_payloads: list[dict[str, object]] = []

    def fake_transport(payload: dict[str, object]) -> dict[str, object]:
        seen_payloads.append(dict(payload))
        return {
            "status": "completed",
            "output": [{"content": [{"type": "output_text", "text": "Fordítás"}]}],
            "usage": {"input_tokens": 5, "output_tokens": 3},
        }

    providers = build_provider_callables(
        {
            "llm_provider": "openai",
            "llm_api": "responses",
            "llm_model": "gpt-5-mini",
            "llm_effort": "low",
            "llm_transport": fake_transport,
        }
    )
    providers["translator"]({"source_text": "Hello"}, {})
    assert seen_payloads[0].get("reasoning") == {"effort": "low"}


def test_extract_protected_tokens_handles_escaped_dollar_in_display_math():
    from pipeline.pre_translation import extract_protected_tokens

    tokens = extract_protected_tokens("Total is $$\\text{USD } \\$5 + x$$ here.")
    math_tokens = [t for t in tokens if t["kind"] == "math_display"]
    assert len(math_tokens) == 1
    assert math_tokens[0]["token"] == "$$\\text{USD } \\$5 + x$$"
    assert [t for t in tokens if t["kind"] == "math_inline"] == []


def test_translate_copies_source_asset_without_rendering(tmp_path: Path):
    from core.io_utils import sha256_bytes
    from translate.figure_implementation import translate_images

    root = tmp_path
    project = root / "proj"
    p1_assets = project / "project/artifacts/ingest/assets"
    p6_dir = project / "project/artifacts/translate"
    for d in (p1_assets, p6_dir):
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
        json.dumps(
            {
                "pages": [
                    {
                        "page": 1,
                        "rotation": 90,
                        "origin": [0.0, 0.0],
                        "origin_normalized": True,
                        "blocks": [
                            {
                                "id": "p1_b_protrude",
                                "text": "Protruding text",
                                "bbox": [120, 100, 165, 120],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (project / "project/artifacts/ingest/document_model.json").write_text(
        json.dumps(
            {
                "source_sha256": "L1",
                "page_count": 1,
                "pages": [
                    {
                        "page": 1,
                        "width": 500.0,
                        "height": 700.0,
                        "assets": [
                            {
                                "id": "p1_img1",
                                "kind": "image",
                                "source_phase": "ingest",
                                "source_file": f"{digest[:16]}.png",
                                "sha256": digest,
                                "bbox": [50.0, 50.0, 150.0, 250.0],
                            }
                        ],
                        "objects": [
                            {
                                "id": "p1_f1",
                                "kind": "figure",
                                "text": "Fig 1",
                                "bbox": [50.0, 50.0, 150.0, 250.0],
                                "labels": [
                                    {
                                        "label_id": "p1_f1_l1",
                                        "text": "Signal",
                                        "bbox": [60.0, 70.0, 140.0, 95.0],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (p6_dir / "context.json").write_text(json.dumps({"glossary": {}}), encoding="utf-8")
    out_dir = project / "p7_out"
    out_dir.mkdir()
    res = translate_images(project, out_dir, {"mock_mode": True})
    assert res["passed"], res
    assert res["doc"]["lock_id"] == "L1"
    copied = out_dir / "figures/p1_f1.png"
    assert copied.is_file()
    assert copied.read_bytes() == raw_png_bytes


def test_hungarian_stem_lengthening_and_plural_english_glossary_matching():
    from quality.morphology import DeterministicHungarianAnalyzer, strip_hungarian_suffixes
    from quality.terminology import TerminologyValidator
    from quality.terminology_kb import FalseFriendEntry, GlossaryEntry, TerminologyKnowledgeBase

    assert strip_hungarian_suffixes("rátával") == "rát"
    assert strip_hungarian_suffixes("hibát") == "hib"
    assert strip_hungarian_suffixes("korszakában") == "korsz"
    kb = TerminologyKnowledgeBase(
        glossary=(
            GlossaryEntry("learning rate", "tanulási ráta", "ml"),
            GlossaryEntry("neural network", "neurális hálózat", "ml"),
        ),
        false_friends=(
            FalseFriendEntry(
                "bias",
                "elfogultság",
                "eltolási paraméter",
                context_keywords=("neural", "layer"),
                domain="ml",
            ),
        ),
    )
    validator = TerminologyValidator(kb, analyzer=DeterministicHungarianAnalyzer(), domain="ml")
    ok_issues = validator.validate_segment(
        "s1",
        "We train neural networks with a small learning rate.",
        "Kis tanulási rátával tanítjuk a neurális hálózatokat.",
    )
    assert ok_issues == ()
    miss_issues = validator.validate_segment(
        "s2", "Deep neural networks generalize well.", "A mély modellek jól általánosítanak."
    )
    assert {i.rule_id for i in miss_issues} == {"TERM_GLOSSARY_MISS"}
    distant_ctx = validator.validate_segment(
        "s3",
        "Historical dataset bias leads to unfair hiring outcomes in practice. "
        + "This socio-technical auditing observation applies broadly across institutions. " * 2
        + "Separately, each neural layer applies an activation.",
        "A történeti adathalmazok elfogultsága igazságtalan felvételi eredményekhez vezet a gyakorlatban. "  # noqa: E501
        + "Ez a társadalmi-technikai auditálási megfigyelés széles körben érvényes az intézményekben. "  # noqa: E501
        * 2
        + "Külön, minden egyes réteg aktivációt alkalmaz.",
    )
    assert "TERM_FALSE_FRIEND" not in {i.rule_id for i in distant_ctx}


def test_override_bypasses_glossary_but_keeps_numeric_and_protected_checks() -> None:
    from pipeline.validator_api import validate_candidate_text

    source = "The learning rate is 0.01."
    target = "A sebesség 0,01."
    glossary = {"learning rate": "tanulási sebesség"}
    normal = validate_candidate_text(
        segment_id="s1",
        source_text=source,
        candidate_text=target,
        source_language="en",
        target_language="hu",
        glossary=glossary,
    )
    assert "TERM_GLOSSARY_MISS" in {i["code"] for i in normal["issues"]}
    override = validate_candidate_text(
        segment_id="s1",
        source_text=source,
        candidate_text=target,
        source_language="en",
        target_language="hu",
        glossary=glossary,
        is_override=True,
    )
    assert override["passed"] is True
    bad_override = validate_candidate_text(
        segment_id="s1",
        source_text=source,
        candidate_text="A sebesség 0,02.",
        source_language="en",
        target_language="hu",
        glossary=glossary,
        is_override=True,
    )
    assert "STRUCT_NUMBER_UNIT_MISMATCH" in {i["code"] for i in bad_override["issues"]}


def test_untranslated_source_copy_is_flagged_for_hu_by_default() -> None:
    text = "The neural network trains on GPU clusters efficiently."
    result = evaluate_semantic_qa(
        [{"segment_id": "s1", "source_text": text, "target_text": text}],
        source_language="en",
        target_language="hu",
        config={},
    )
    assert result["passed"] is False
    assert "untranslated_source_copy" in {i["code"] for i in result["issues"]}


def test_protected_spans_are_masked_before_numeric_equality() -> None:
    source = "Use $x_2$ here and see [1]."
    target = "Használd $x_3$ itt és lásd [1]."
    assert mask_protected(source) != source
    issues = _segment_issues(
        {"segment_id": "s1", "source_text": source},
        target,
        glossary={},
        decisions={},
        config={},
        source_lang="en",
        target_lang="hu",
    )
    assert "numeric_mismatch" not in {i.get("code") for i in issues}
    res = {
        "passed": True,
        "rich": {"segments": [{"segment_id": "s1"}]},
        "doc": {
            "source_language": "en",
            "target_language": "hu",
            "segments": [{"segment_id": "s1", "source_text": source, "target_text": target}],
        },
        "decisions": {},
    }
    report = translation_val_validate(res, {})
    assert "numeric_mismatch" not in {i.get("code") for i in report["issues"]}
    proof_res = {
        "passed": True,
        "doc": res["doc"],
        "trans": {"segments": [{"segment_id": "s1", "source_text": source, "target_text": target}]},
        "decisions": {},
    }
    proof_report = proofread_val_validate(proof_res, {})
    assert "numeric_mismatch" not in {i.get("code") for i in proof_report["issues"]}
    assert "proofread_numeric_regression" not in {i.get("code") for i in proof_report["issues"]}


def test_ensure_translation_review_overwrites_stale_tsv_unless_preserved(
    tmp_path: Path, write_review
) -> None:

    project = tmp_path / "project"
    tsv = review_tsv_path(project)
    write_review(
        tsv,
        [
            {
                "segment_id": "stale",
                "page": 1,
                "section": "",
                "source_text": "Old source.",
                "target_text": "Old target.",
            }
        ],
        "translate",
        {"stale": ("needs_review", "OLD")},
    )
    p6_res = {
        "doc": {
            "segments": [
                {
                    "segment_id": "s1",
                    "page": 1,
                    "section": "",
                    "source_text": "New source.",
                    "target_text": "New draft.",
                }
            ]
        }
    }
    v_t = {"passed": False, "issues": [{"code": "NEW_CODE", "id": "s1"}]}
    q_t = {"passed": True, "issues": []}
    _ensure_translation_review(project, p6_res, v_t, q_t, config={}, preserve_review=False)
    with tsv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["alignment_id"] for row in rows] == ["s1:s1"]
    assert "NEW_CODE" in rows[0]["review_comment"]
    write_review(
        tsv,
        [
            {
                "segment_id": "kept",
                "page": 1,
                "section": "",
                "source_text": "Kept source.",
                "target_text": "Kept target.",
            }
        ],
        "translate",
        {"kept": ("needs_review", "KEPT")},
    )
    _ensure_translation_review(project, p6_res, v_t, q_t, config={}, preserve_review=True)
    with tsv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["alignment_id"] for row in rows] == ["kept:s1"]
