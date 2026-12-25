"""Regression tests for audit findings A-G."""
from __future__ import annotations

from pathlib import Path

import pytest

from core.io_utils import write_json
from core.llm_transport import build_chat_completions_payload
from export.reflow_latex import _flow_column_items
from pipeline import cli
from pipeline.redraft import redraft_item
from pipeline.review_export import assemble_export_document
from pipeline.review_store import ReviewStore
from pipeline.semantic_qa import evaluate_semantic_qa
from translate.proofread_implementation import proofread
from translate.translation_implementation import _assemble_translated


def test_table_structure_preserved_when_decision_matches_flattened_table(tmp_path: Path) -> None:
    seg = {
        "segment_id": "p1_t1",
        "page": 1,
        "kind": "table",
        "source_text": "A B",
        "table": {"rows": [["A", "B"]]},
    }
    table_targets = {0: {"rows": [["Első", "Második"]]}}
    decisions = {"p1_t1": "Első Második"}

    assembled = _assemble_translated(
        [(seg, {}, seg)], ["Első Második"], table_targets, decisions=decisions,
    )
    assert assembled[0].get("target_table") == {"rows": [["Első", "Második"]]}

    overridden = _assemble_translated(
        [(seg, {}, seg)], ["Egyedi szöveg"], table_targets,
        decisions={"p1_t1": "Egyedi szöveg"},
    )
    assert "target_table" not in overridden[0]

    trans_dir = tmp_path / "project" / "artifacts" / "translate"
    ingest_dir = tmp_path / "project" / "artifacts" / "ingest"
    write_json(trans_dir / "translation.json", {"lock_id": "l1", "segments": assembled})
    write_json(ingest_dir / "document_model.json", {
        "pages": [{"page": 1, "width": 595.0, "height": 842.0, "objects": [{
            "id": "p1_t1", "kind": "table", "text": "A B", "table": {"rows": [["A", "B"]]},
        }]}],
    })
    write_json(tmp_path / "decisions.json", decisions)

    proof_res = proofread(tmp_path, trans_dir, {"mock_mode": True})
    assert proof_res["doc"]["segments"][0].get("target_table") == {
        "rows": [["Első", "Második"]],
    }

    export_doc, _segs, _drafts = assemble_export_document(tmp_path, decisions)
    assert export_doc["pages"][0]["objects"][0].get("target_table") == {
        "rows": [["Első", "Második"]],
    }


def test_redraft_item_fails_closed_without_project() -> None:
    store = ReviewStore(None)
    with pytest.raises(ValueError, match="No workspace loaded"):
        redraft_item(store, "p1_b1:s1", lambda seg, g=None: "ok")


def test_semantic_qa_checks_terminology_and_fluency_subscores() -> None:
    res = evaluate_semantic_qa(
        [{
            "segment_id": "s1",
            "source_text": "The gradient vanishes.",
            "target_text": "A gradiens eltűnik.",
        }],
        source_language="en",
        target_language="hu",
        config={
            "semantic_evaluator": lambda _seg: {
                "adequacy": 0.95,
                "completeness": 0.95,
                "terminology": 0.10,
                "fluency": 0.90,
                "issues": [],
            },
            "semantic_evaluator_threshold": 0.7,
            "semantic_evaluate_all": True,
        },
    )
    assert res["passed"] is False
    assert any(i["code"] == "semantic_evaluator_mismatch" for i in res["issues"])


def test_chat_payload_propagates_resolved_service_tier() -> None:
    settings = {
        "provider": "openai",
        "model": "gpt-6-luna",
        "service_tier": "flex",
        "effort": "",
    }
    payload = build_chat_completions_payload(
        [{"role": "user", "content": "hi"}], settings, {},
    )
    assert payload.get("service_tier") == "flex"


def test_reflow_column_rejects_unbreakable_long_word() -> None:
    class _FakeFont:
        def text_length(self, text: str, fontsize: float = 8.0) -> float:
            return len(text) * fontsize * 0.6

    items = [{
        "id": "p1_b1", "kind": "paragraph",
        "target_text": "Supercalifragilisticexpialidocious",
    }]
    assert _flow_column_items(items, [(10.0, 500.0)], 10.0, 12.0, _FakeFont(), 6.0) is None


def test_cli_first_page_overrides_settings_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings_file = tmp_path / "settings.json"
    write_json(settings_file, {"pages": "1-5", "model": ""})
    monkeypatch.setenv("PIPELINE_SETTINGS_FILE", str(settings_file))

    parser = cli.build_parser()
    doc = tmp_path / "sample.md"
    doc.write_text("# Title\n\nBody.\n", encoding="utf-8")
    args = parser.parse_args(["run", str(doc), "--first-page"])
    cfg = cli.build_config(args)
    assert cfg["pages"] == [1]

    explicit = parser.parse_args(["run", str(doc), "--pages", "1-3"])
    assert cli.build_config(explicit)["pages"] == [1, 2, 3]


def test_cli_attach_providers_normalizes_strong_model_only_config(tmp_path: Path) -> None:
    cfg: dict[str, object] = {"llm_strong_model": "gpt-6.1-sol"}
    cli._attach_providers(cfg, tmp_path)
    assert cfg.get("llm_model") == "gpt-6.1-sol"
    assert callable(cfg.get("translator"))
