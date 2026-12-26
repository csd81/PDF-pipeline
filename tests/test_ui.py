# ruff: noqa: ARG001, ARG002, ARG005, PLR0915, PLR2004
from __future__ import annotations
import io
import json
import time
from pathlib import Path
from unittest.mock import patch
import pytest
from core.budget import aggregate_api_usage
from core.docx_export import export_docx
from core.io_utils import read_json
from core.multiformat_ingest import ingest_to_document_model
from docx import Document
from pipeline.decisions import load_decisions
from pipeline.kb import KBPaths, promote_from_mapping
from pipeline.redraft import propagate_fixes, redraft_item
from pipeline.review_export import finalize_and_export
from pipeline.review_store import ReviewStore
from pipeline.rule_candidates import record_candidate_rules
from pipeline.validator_api import validate_candidate_text
from quality.checks import quality_hard_issues
from quality.morphology import DeterministicHungarianAnalyzer


def test_store_roundtrip_and_pipeline_decisions_compatibility(
    tmp_path: Path, project: Path, setup_project
):
    tsv_path = setup_project(project)
    store = ReviewStore(
        project,
        kb_paths=KBPaths.resolve(kb_dir=tmp_path / "kb", terminology_dir=tmp_path / "terminology"),
    )
    queue = store.get_queue()
    assert queue["total"] == 2
    assert queue["pending"] == 2
    assert queue["resolved"] == 0
    assert queue["issue_counts"]["numeric_mismatch"] == 1
    item = store.get_item("p1_b1:s1")
    assert item is not None
    assert item is not None
    assert item["has_page_snapshot"]
    assert len(item["candidates"]) == 2
    assert item["candidates"][1]["label"] == "Strong Model"
    assert "16 GB" in item["context"]["next_source"]
    fixed = "A tanulási ráta növelése csökkenti a varianciát $x \\in \\mathbb{R}^d$ esetén."
    updated = store.save_proposal("p1_b1:s1", fixed)
    assert updated["resolved"]
    assert updated["proposed_target_text"] == fixed
    decisions = load_decisions(project, {"review_tsv_path": str(tsv_path)})
    assert decisions["p1_b1"] == fixed
    assert "p1_b2" not in decisions
    exported = store.export_decisions_json()
    assert exported["exported_segments"] == 1
    dec_data = json.loads((project / "decisions.json").read_text(encoding="utf-8"))
    assert dec_data["p1_b1"] == fixed


def test_live_validator_catches_and_clears_defects():
    bad = validate_candidate_text(
        segment_id="p1_b2",
        source_text="The model uses 16 GB of memory with $x^2$.",
        candidate_text="A modell 32 GB memóriát használ.",
    )
    assert not bad["passed"]
    assert not bad["checks"]["numbers"]
    assert not bad["checks"]["protected"]
    good = validate_candidate_text(
        segment_id="p1_b2",
        source_text="The model uses 16 GB of memory with $x^2$.",
        candidate_text="A modell 16 GB memóriát használ $x^2$ mellett.",
    )
    assert good["passed"], good
    assert all(good["checks"].values())


def test_http_server_endpoints(tmp_path: Path, project: Path, ui_client_factory, setup_project):
    setup_project(project)
    client, server = ui_client_factory(
        project, kb_dir=tmp_path / "kb", terminology_dir=tmp_path / "terminology"
    )
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Translation QA Review Workbench" in resp.text
    queue = client.get("/api/queue").json()
    assert queue["total"] == 2
    item = client.get("/api/item/p1_b2:s1").json()
    assert item["primary_segment_id"] == "p1_b2"
    val_bad = client.post(
        "/api/validate",
        json={"alignment_id": "p1_b2:s1", "draft_text": "A modell 32 GB memóriát használ."},
    ).json()
    assert not val_bad["passed"]
    val_ok = client.post(
        "/api/validate",
        json={"alignment_id": "p1_b2:s1", "draft_text": "A modell 16 GB memóriát használ."},
    ).json()
    assert val_ok["passed"]
    saved = client.post(
        "/api/save",
        json={
            "alignment_id": "p1_b2:s1",
            "proposed_target_text": "A modell 16 GB memóriát használ.",
        },
    ).json()
    assert saved["saved"]
    assert saved["stats"]["resolved"] == 1
    resp = client.get("/api/page/1")
    assert resp.headers["Content-Type"] == "image/png"
    assert resp.content.startswith(b"\x89PNG")
    resp = client.get("/api/page/..%2Fsecret")
    assert resp.status_code == 400


def test_paragraph_candidates_are_projected_to_selected_review_sentence(
    tmp_path: Path, project: Path, write_review, kb_env
):
    review_dir = project / "project" / "review"
    translate_dir = project / "project" / "artifacts" / "translate"
    review_dir.mkdir(parents=True, exist_ok=True)
    translate_dir.mkdir(parents=True, exist_ok=True)
    segments = [
        {
            "segment_id": "p1_b1",
            "page": 1,
            "section": "Methods",
            "source_text": "First sentence stays. Second sentence stays.",
            "target_text": "Az első mondat marad. A második mondat marad.",
            "glossary_hits": {},
        }
    ]
    (translate_dir / "translation.json").write_text(
        json.dumps(
            {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {},
                "segments": segments,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_review(
        review_dir / "translate_human_review.tsv",
        segments,
        "translate",
        {"p1_b1": ("needs_review", "style")},
    )
    (review_dir / "translate_candidates.json").write_text(
        json.dumps(
            {
                "p1_b1": [
                    {"label": "Worker Draft", "text": "Az első vázlat. A második vázlat."},
                    {"label": "Strong Model", "text": "Az első javítás. A második javítás."},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store = ReviewStore(project, kb_paths=kb_env.paths)
    first = store.get_item("p1_b1:s1")
    second = store.get_item("p1_b1:s2")
    assert first is not None and second is not None
    first_texts = {c["label"]: c["text"] for c in first["candidates"]}
    second_texts = {c["label"]: c["text"] for c in second["candidates"]}
    assert first_texts["Worker Draft"] == "Az első vázlat."
    assert first_texts["Strong Model"] == "Az első javítás."
    assert second_texts["Worker Draft"] == "A második vázlat."
    assert second_texts["Strong Model"] == "A második javítás."


def test_translate_emits_candidates_for_diff_viewer(tmp_path: Path, project: Path, write_model):
    from translate.translation_implementation import translate

    write_model(
        project,
        sha="deadbeef",
        pages=[
            {
                "page": 1,
                "width": 595,
                "height": 842,
                "objects": [
                    {
                        "id": "p1_b1",
                        "kind": "paragraph",
                        "section": "Results",
                        "text": "The error increases by 15%.",
                        "bbox": [36, 36, 500, 100],
                        "reading_order": 1,
                    }
                ],
            }
        ],
    )
    out_dir = project / "staging_p6"
    out_dir.mkdir(parents=True, exist_ok=True)

    def weak_worker(seg: dict[str, object], glossary=None) -> str:
        return "A hiba 25%-kal csökken."

    def repair_worker(seg: dict[str, object], glossary=None) -> str:
        return "A hiba 15%-kal csökken."

    def strong_worker(seg: dict[str, object], glossary=None) -> str:
        return "A hiba 15%-kal nő (alternatív)."

    def strict_judge(seg: dict[str, object]) -> dict[str, object]:
        return {
            "passed": False,
            "score": 0.3,
            "issues": [{"category": "polarity", "severity": "major", "message": "check polarity"}],
        }

    translate(
        project,
        out_dir,
        {
            "mock_mode": True,
            "translator": weak_worker,
            "repair_translator": repair_worker,
            "escalation_translator": strong_worker,
            "semantic_evaluator": strict_judge,
            "semantic_evaluate_all": True,
            "max_repair_attempts": 1,
        },
    )

    cand_path = project / "project" / "review" / "translate_candidates.json"
    assert cand_path.is_file()
    raw_cands = json.loads(cand_path.read_text(encoding="utf-8"))
    assert "p1_b1" in raw_cands
    labels = [c["label"] for c in raw_cands["p1_b1"]]
    assert labels == ["Worker Draft", "Repair #1", "Strong Model"]

    # Verify ReviewStore automatically feeds all candidates into the diff viewer
    store = ReviewStore(
        project,
        kb_paths=KBPaths.resolve(kb_dir=tmp_path / "kb", terminology_dir=tmp_path / "terminology"),
    )
    item = store.get_item("p1_b1:s1")
    assert item is not None
    texts = {c["text"] for c in item["candidates"]}
    assert "A hiba 25%-kal csökken." in texts
    assert "A hiba 15%-kal csökken." in texts
    assert "A hiba 15%-kal nő (alternatív)." in texts


def test_knowledge_db_promotion_and_auto_logging(
    tmp_path: Path, project: Path, ui_client_factory, setup_project
):
    from pipeline.kb import KBPaths, promote_from_mapping
    from quality.terminology_kb import TerminologyKnowledgeBase

    setup_project(project)
    term_dir = tmp_path / "terminology"
    kb = KBPaths.resolve(kb_dir=tmp_path / "kb", terminology_dir=term_dir)
    r1 = promote_from_mapping(
        {
            "kind": "glossary",
            "source_term": "attention head",
            "preferred_hu": "figyelmi fej",
            "domain": "ml",
        },
        kb_dir=kb.kb_dir,
        terminology_dir=kb.terminology_dir,
    )
    assert r1["action"] == "added"
    r2 = promote_from_mapping(
        {
            "kind": "variant",
            "source_term": "loss function",
            "preferred_hu": "költségfüggvény",
            "domain": "ml",
        },
        kb_dir=kb.kb_dir,
        terminology_dir=kb.terminology_dir,
    )
    assert r2["action"] == "added"
    r3 = promote_from_mapping(
        {
            "kind": "false_friend",
            "source_term": "bias",
            "forbidden_hu": "elfogultság",
            "preferred_hu": "torzítás",
            "context_keywords": "variance,estimator",
            "domain": "ml",
        },
        kb_dir=kb.kb_dir,
        terminology_dir=kb.terminology_dir,
    )
    assert r3["action"] == "added"
    loaded = TerminologyKnowledgeBase.from_directory(term_dir)
    assert len(loaded.glossary) == 1
    assert loaded.glossary[0].canonical_hu == "figyelmi fej"
    assert len(loaded.accepted_variants) == 1
    assert len(loaded.false_friends) == 1
    assert loaded.false_friends[0].context_keywords == ("variance", "estimator")
    client, server = ui_client_factory(project, kb_dir=tmp_path / "kb", terminology_dir=term_dir)

    def post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
        return client.post(path, json=payload).json()

    post_json(
        "/api/save",
        {"alignment_id": "p1_b2:s1", "proposed_target_text": "A modell 16 GB memóriát használ."},
    )
    promo = post_json(
        "/api/promote",
        {"kind": "glossary", "source_term": "token", "canonical_hu": "token", "domain": "ml"},
    )
    assert promo["action"] == "added"
    assert promo["stats"]["counts"]["glossary"] == 2
    assert "learned_examples" not in promo["stats"]["counts"]


def test_live_revalidation_and_redraft_with_updated_kb(
    tmp_path: Path, project: Path, ui_client_factory, setup_project
):
    setup_project(project)
    term_dir = tmp_path / "terminology"
    seen_payloads: list[dict[str, object]] = []

    def fake_translator(seg: dict[str, object], glossary=None) -> str:
        seen_payloads.append(dict(seg))
        return "A modell 16 GB memória használatával működik."

    client, server = ui_client_factory(
        project, kb_dir=tmp_path / "kb", terminology_dir=term_dir, translator_fn=fake_translator
    )

    def post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
        return client.post(path, json=payload).json()

    post_json(
        "/api/save",
        {
            "alignment_id": "p1_b1:s1",
            "proposed_target_text": "A tanulási ráta növelése csökkenti a varianciát $x \\in \\mathbb{R}^d$ esetén.",  # noqa: E501
        },
    )
    promo = post_json(
        "/api/promote",
        {"kind": "glossary", "source_term": "memory", "canonical_hu": "memória", "domain": "ml"},
    )
    assert "revalidation" in promo
    assert promo["revalidation"]["checked"] == 1
    redraft = post_json("/api/redraft", {"alignment_id": "p1_b2:s1"})
    assert redraft["redrafted"]
    assert redraft["validation"]["passed"]
    assert any((c["label"] == "Live Redraft (KB)" for c in redraft["item"]["candidates"]))
    assert len(seen_payloads) == 1


def test_propagate_fixes_redrafts_similar_pending_sentences_in_parallel(
    tmp_path: Path, project: Path, ui_client_factory, write_review
):
    review_dir = project / "project" / "review"
    p6_dir = project / "project" / "artifacts" / "translate"
    review_dir.mkdir(parents=True, exist_ok=True)
    p6_dir.mkdir(parents=True, exist_ok=True)
    segments = [
        {
            "segment_id": "p1_b1",
            "page": 1,
            "section": "Methods",
            "source_text": "Regularization reduces variance with small bias.",
            "target_text": "A regularizáció kis elfogultsággal csökkenti a varianciát.",
            "glossary_hits": {},
        },
        {
            "segment_id": "p2_b1",
            "page": 2,
            "section": "Results",
            "source_text": "L2 regularization reduces variance with small bias.",
            "target_text": "Az L2 regularizáció kis elfogultsággal csökkenti a varianciát.",
            "glossary_hits": {},
        },
        {
            "segment_id": "p3_b1",
            "page": 3,
            "section": "Appendix",
            "source_text": "The hardware uses 16 GB of memory.",
            "target_text": "A hardver 16 GB memóriát használ.",
            "glossary_hits": {},
        },
    ]
    tsv_path = review_dir / "translate_human_review.tsv"
    write_review(
        tsv_path,
        segments,
        "translate",
        {
            "p1_b1": ("needs_review", "false_friend"),
            "p2_b1": ("needs_review", "false_friend"),
            "p3_b1": ("needs_review", "check"),
        },
    )
    (p6_dir / "translation.json").write_text(
        json.dumps(
            {"source_language": "en", "target_language": "hu", "glossary": {}, "segments": segments}
        ),
        encoding="utf-8",
    )
    term_dir = tmp_path / "terminology"
    called_ids: list[str] = []

    def fake_translator(seg: dict[str, object], glossary=None) -> str:
        called_ids.append(str(seg.get("segment_id") or ""))
        return "Az L2 regularizáció kis torzítással csökkenti a varianciát."

    client, server = ui_client_factory(
        project,
        tsv_path=tsv_path,
        kb_dir=tmp_path / "kb",
        terminology_dir=term_dir,
        translator_fn=fake_translator,
    )

    def post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
        return client.post(path, json=payload).json()

    post_json(
        "/api/save",
        {
            "alignment_id": "p1_b1:s1",
            "proposed_target_text": "A regularizáció kis torzítással csökkenti a varianciát.",
        },
    )
    prop = post_json(
        "/api/propagate",
        {
            "alignment_id": "p1_b1:s1",
            "source_term": "bias",
            "forbidden_hu": "elfogultság",
            "auto_apply_clean": True,
        },
    )
    assert prop["affected_ids"] == ["p2_b1:s1"]
    assert prop["redrafted_count"] == 1
    assert prop["clean_count"] == 1
    assert prop["auto_applied_count"] == 1
    assert called_ids == ["p2_b1"]
    p2 = server.store.get_item("p2_b1:s1")
    assert p2 is not None
    assert p2["resolved"]
    assert any((c["label"] == "Propagated Fix (KB)" for c in p2["candidates"]))


def test_default_provider_is_gpt_6_luna_on_flex_tier():
    from pipeline.cli import build_parser as build_cli_parser
    from pipeline.llm import build_provider_config
    from ui.server import build_parser as build_review_parser

    cli_args = build_cli_parser().parse_args(["run", "x.pdf"])
    review_args = build_review_parser().parse_args(["."])
    for args in (cli_args, review_args):
        cfg = build_provider_config(args)
        assert cfg.get("llm_model") == "gpt-6-luna"
        assert cfg.get("llm_provider") == "openai"
        assert cfg.get("llm_api") == "responses"
        assert cfg.get("llm_api_key_env") == "OPENAI_API_KEY"
        assert cfg.get("llm_service_tier") == "flex"
    mock_args = build_cli_parser().parse_args(["run", "x.pdf", "--mock-mode"])
    assert build_provider_config(mock_args) == {}
    review_mock_args = build_review_parser().parse_args([".", "--mock-mode"])
    assert build_provider_config(review_mock_args) == {}


def test_save_auto_distills_rules_without_storing_sentence_pairs(
    tmp_path: Path, project: Path, ui_client_factory, kb_env, setup_project
):

    class FakeDistiller:
        def __call__(self, payload: dict[str, object]) -> str:
            return json.dumps(
                {
                    "rules": [
                        {
                            "type": "glossary",
                            "src_term": "learning rate",
                            "preferred_hu": "tanulási ráta",
                            "confidence": 0.95,
                        }
                    ]
                }
            )

    setup_project(project)
    kb_dir = kb_env.kb_dir
    client, server = ui_client_factory(
        project,
        kb_dir=kb_dir,
        pipeline_config={"rule_distiller": FakeDistiller(), "terminology_domain": "ml"},
    )

    def post(path: str, payload: dict[str, object]) -> dict[str, object]:
        return client.post(path, json=payload).json()

    first = post(
        "/api/save",
        {
            "alignment_id": "p1_b1:s1",
            "proposed_target_text": "A tanulási ráta növelése csökkenti a varianciát.",
        },
    )
    assert len(first["rule_candidates"]["staged"]) == 1
    assert first["rule_candidates"]["promoted"] == []
    assert (kb_dir / "rule_candidates.json").is_file()
    listing = client.get("/api/rule-candidates").json()
    assert len(listing["candidates"]) == 1
    assert listing["candidates"][0]["src_term"] == "learning rate"
    second = post(
        "/api/save",
        {"alignment_id": "p1_b2:s1", "proposed_target_text": "A modell 16 GB memóriát használ."},
    )
    assert len(second["rule_candidates"]["promoted"]) == 1
    glossary = (kb_dir / "terminology" / "glossary.tsv").read_text(encoding="utf-8")
    assert "learning rate\ttanulási ráta" in glossary


def test_save_survives_distiller_budget_error_and_exposes_candidate_chips(
    tmp_path: Path, project: Path, ui_client_factory, setup_project
):
    from core.errors import BudgetExceededError

    class BudgetDistiller:
        def __call__(self, payload: dict[str, object]) -> str:
            raise BudgetExceededError("budget limit reached")

    tsv_path = setup_project(project)
    client, server = ui_client_factory(
        project, kb_dir=tmp_path / "kb", pipeline_config={"rule_distiller": BudgetDistiller()}
    )
    html = client.get("/").text
    assert 'id="candidateDrawer"' in html
    assert "renderCandidateDrawer" in html
    assert "formatCandidateLabel" in html
    assert "toggleCandidateDrawer" in html
    assert "loadRuleCandidates" in html
    assert "actCandidate" in html
    assert "openPromo('domain_rule')" in html
    assert "openPromo('dnt')" in html
    assert "openPromo('style')" in html
    proposal = "A modell 16 GB memóriát használ."
    resp = client.post(
        "/api/save", json={"alignment_id": "p1_b2:s1", "proposed_target_text": proposal}
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["saved"]
    assert payload["rule_candidates"]["error"] == "budget_exceeded"
    assert payload["rule_candidates"]["staged"] == []
    assert proposal in tsv_path.read_text(encoding="utf-8")


def test_rule_candidate_approve_revalidates_and_returns_queue_stats(
    tmp_path: Path, project: Path, ui_client_factory, setup_project
):
    from pipeline.rule_distiller import RuleProposal

    setup_project(project)
    client, server = ui_client_factory(
        project, kb_dir=tmp_path / "kb", pipeline_config={"mock_mode": True}
    )
    kb = server.store.kb_paths
    gate = record_candidate_rules(
        kb.kb_dir,
        [
            RuleProposal(
                rule_type="glossary",
                src_term="learning rate",
                preferred_hu="tanulási ráta",
                domain="ml",
            )
        ],
        segment_id="p1_b1:s1",
        project_id=project.name,
        terminology_dir=kb.terminology_dir,
    )
    rule_key = gate["staged"][0]["rule_key"]
    payload = client.post("/api/rule-candidates/approve", json={"rule_key": rule_key}).json()
    assert payload["approved"]
    assert "revalidation" in payload
    assert "queue_stats" in payload
    assert "glossary" in payload["stats"]["counts"]


def test_open_project_by_folder_name_and_path_and_folder_drop_markup(
    tmp_path: Path, ui_client_factory, setup_project
):
    workspaces = tmp_path / "workspaces"
    workspace = workspaces / "existing_project"
    setup_project(workspace)
    client, server = ui_client_factory(None, kb_dir=tmp_path / "kb", workspaces_dir=workspaces)
    html = client.get("/").text
    assert 'id="openProjectBtn"' in html
    assert 'id="folderInput"' in html
    assert "webkitdirectory" in html
    assert "/api/open-project" in html
    assert "webkitGetAsEntry" in html

    def post(path: str, payload: dict[str, object]) -> dict[str, object]:
        return client.post(path, json=payload).json()

    idle = client.get("/api/queue").json()
    assert not idle["workspace_loaded"]
    opened = post("/api/open-project", {"folder_name": "existing_project"})
    assert opened["opened"]
    assert opened["workspace_loaded"]
    assert opened["project"] == str(workspace.resolve())
    queue = client.get("/api/queue").json()
    assert queue["workspace_loaded"]
    assert queue["total"] == 2
    closed = post("/api/close-project", {})
    assert closed["closed"]
    assert not closed["workspace_loaded"]
    reopened = post("/api/open-project", {"path": str(workspace)})
    assert reopened["opened"]
    assert reopened["project"] == str(workspace.resolve())
    missing = client.post("/api/open-project", json={"folder_name": "missing_project"})
    assert missing.status_code == 404


def test_save_and_close_project_endpoint_saves_draft_exports_and_unloads(
    tmp_path: Path, project: Path, ui_client_factory, setup_project
):
    tsv_path = setup_project(project)
    client, server = ui_client_factory(
        project, kb_dir=tmp_path / "kb", terminology_dir=tmp_path / "terminology"
    )
    html = client.get("/").text
    assert "Save &amp; Close Project" in html
    assert "/api/close-project" in html
    proposal = "A modell 16 GB memóriát használ."
    payload = client.post(
        "/api/close-project", json={"alignment_id": "p1_b2:s1", "proposed_target_text": proposal}
    ).json()
    assert payload["closed"]
    assert payload["saved"]
    assert not payload["workspace_loaded"]
    assert payload["previous_project"] == str(project.resolve())
    assert proposal in tsv_path.read_text(encoding="utf-8")
    decisions = json.loads((project / "decisions.json").read_text(encoding="utf-8"))
    assert decisions.get("p1_b2") == proposal
    queue = client.get("/api/queue").json()
    assert not queue["workspace_loaded"]
    assert queue["tsv_path"] == ""
    assert queue["items"] == []
    assert server.store.project is None


def test_multisentence_review_marks_clean_sibling_and_partial_fix_exports(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from pipeline.decisions import load_decisions
    from pipeline.review_store import ReviewStore
    from pipeline.review_tsv import review_tsv_path

    tsv = review_tsv_path(project)
    tsv.parent.mkdir(parents=True, exist_ok=True)
    seg = {
        "segment_id": "p1_b1",
        "page": 1,
        "section": "Methods",
        "source_text": "The model uses 16 GB of memory. The model has 2 layers.",
        "target_text": "A modell 16 GB memóriát használ. A modell 5 réteget használ.",
        "glossary_hits": {},
    }
    write_review(
        tsv,
        [seg],
        "translate",
        {"p1_b1": ("needs_review", "semantic_evaluator_issue")},
        source_language="en",
        target_language="hu",
    )
    import csv

    with tsv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    by_id = {row["alignment_id"]: row for row in rows}
    assert by_id["p1_b1:s1"]["qa_status"] == "passed"
    assert by_id["p1_b1:s1"]["review_comment"] == ""
    assert by_id["p1_b1:s2"]["qa_status"] == "needs_review"
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb_env.paths)
    store.save_proposal("p1_b1:s2", "A modell 2 réteget használ.")
    expected = "A modell 16 GB memóriát használ. A modell 2 réteget használ."
    decisions = load_decisions(project, {"review_tsv_path": str(tsv)})
    assert decisions["p1_b1"] == expected
    export = store.export_decisions_json()
    assert export["exported_segments"] == 1
    assert json.loads((project / "decisions.json").read_text(encoding="utf-8"))["p1_b1"] == expected


def test_revalidate_pending_filters_sentence_glossary_and_clears_status(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from pipeline.review_store import ReviewStore
    from pipeline.review_tsv import review_tsv_path

    tsv = review_tsv_path(project)
    tsv.parent.mkdir(parents=True, exist_ok=True)
    translate_dir = project / "project" / "artifacts" / "translate"
    translate_dir.mkdir(parents=True, exist_ok=True)
    (translate_dir / "translation.json").write_text(
        json.dumps(
            {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {},
                "segments": [
                    {
                        "segment_id": "p1_b1",
                        "page": 1,
                        "section": "Methods",
                        "source_text": "First sentence mentions bias. Second sentence is clean.",
                        "target_text": "Az első mondat elfogultságot említ. A második mondat tiszta.",  # noqa: E501
                        "glossary_hits": {"bias": "torzítás", "second": "második"},
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_review(
        tsv,
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "Methods",
                "source_text": "Second sentence is clean.",
                "target_text": "A második mondat tiszta.",
                "glossary_hits": {"bias": "torzítás", "second": "második"},
            }
        ],
        "translate",
        {"p1_b1": ("needs_review", "numeric_mismatch")},
    )
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb_env.paths)
    captured: dict[str, object] = {}

    def fake_validate(**kwargs):
        captured["glossary"] = kwargs.get("glossary")
        return {"passed": True, "issues": []}

    with patch("pipeline.review_store.validate_candidate_text", side_effect=fake_validate):
        res = store.revalidate_pending(mark_clean_resolved=True)
    assert res["now_clean_ids"] == ["p1_b1:s1"]
    assert captured["glossary"] == {"second": "második"}
    rows = store.read_rows()
    assert rows[0]["qa_status"] == "passed"
    assert rows[0]["review_comment"] == ""
    assert rows[0]["proposed_target_text"] == "A második mondat tiszta."


def test_close_project_clears_active_job_and_ui_surfaces_rule_error(
    tmp_path: Path, ui_client_factory
):
    tmp = tmp_path
    _, server = ui_client_factory(None, kb_dir=tmp / "kb", workspaces_dir=tmp / "workspaces")
    server.active_job_id = "jobstillshown"
    server.close_workspace()
    assert server.active_job_id == ""
    html = (Path(__file__).resolve().parents[1] / "ui/static/index.html").read_text(
        encoding="utf-8"
    )
    assert "rule learning skipped" in html


def test_review_tsv_joins_all_sentence_proposals_per_segment(tmp_path: Path):
    from pipeline.decisions import load_decisions
    from pipeline.review_tsv import REVIEW_TSV_COLUMNS

    header = "\t".join(REVIEW_TSV_COLUMNS)
    rows = [
        [
            "p1_b1:s1",
            "p1_b1",
            "1",
            "Methods",
            "First sentence.",
            "Első mondat.",
            "translate",
            "needs_review",
            "semantic_evaluator_issue",
            "Első mondat javítva.",
        ],
        [
            "p1_b1:s2",
            "p1_b1",
            "1",
            "Methods",
            "Second sentence.",
            "Második mondat.",
            "translate",
            "needs_review",
            "semantic_evaluator_issue",
            "Második mondat javítva.",
        ],
        [
            "p2_b1:s1",
            "p2_b1",
            "2",
            "Methods",
            "Partial.",
            "Részleges.",
            "translate",
            "needs_review",
            "semantic_evaluator_issue",
            "Részleges javítás.",
        ],
        [
            "p2_b1:s2",
            "p2_b1",
            "2",
            "Methods",
            "Unedited.",
            "Szerkesztetlen.",
            "translate",
            "needs_review",
            "semantic_evaluator_issue",
            "",
        ],
    ]
    project = tmp_path
    tsv = project / "reviewed.tsv"
    tsv.write_text(
        "\n".join(("\t".join(row) for row in [header.split("\t"), *rows])) + "\n", encoding="utf-8"
    )
    (project / "decisions.json").write_text(
        json.dumps({"p1_b1": "Első mondat. Második mondat."}), encoding="utf-8"
    )
    decisions = load_decisions(project, {"review_tsv_path": str(tsv)})
    assert decisions["p1_b1"] == "Első mondat javítva. Második mondat javítva."
    assert "p2_b1" not in decisions


def test_review_server_request_snapshots_store_across_workspace_switch(
    tmp_path: Path, ui_client_factory
):

    def make_project(name: str, count: int) -> tuple[Path, Path]:
        project = tmp / name
        review_dir = project / "project" / "review"
        review_dir.mkdir(parents=True, exist_ok=True)
        tsv = review_dir / "translate_human_review.tsv"
        header = "alignment_id\tsource_object_ids\tpage\tsection\tsource_text\ttarget_text\tstage\tqa_status\treview_comment\tproposed_target_text"  # noqa: E501
        rows = [
            header,
            *[
                f"s{i}:s1\ts{i}\t1\t\tSource {i}\tTarget {i}\ttranslate\tneeds_review\tcheck\t"
                for i in range(1, count + 1)
            ],
        ]
        tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return (project, tsv)

    tmp = tmp_path
    proj_a, tsv_a = make_project("a", 2)
    proj_b, tsv_b = make_project("b", 1)
    client, server = ui_client_factory(
        proj_a, tsv_path=tsv_a, kb_dir=tmp / "kb", workspaces_dir=tmp / "workspaces"
    )
    old_store = server.store
    original_save = old_store.save_proposal
    switched = {"done": False}

    def save_and_switch(alignment_id: str, proposed: str) -> dict[str, object]:
        result = original_save(alignment_id, proposed)
        if not switched["done"]:
            switched["done"] = True
            server.switch_workspace(proj_b, tsv_b)
        return result

    old_store.save_proposal = save_and_switch
    payload = client.post(
        "/api/save", json={"alignment_id": "s1:s1", "proposed_target_text": "Javított."}
    ).json()
    assert switched["done"]
    assert payload["stats"]["total"] == 2
    assert server.store.project == proj_b.resolve()


def test_upload_job_reports_phase_failure_detail_and_discards_stale_tsv(tmp_path: Path):
    from types import SimpleNamespace
    from ui.job_runner import UploadJobRunner

    class FakeUuid:
        hex = "jobfixed01"

    tmp = tmp_path
    workspaces = tmp / "workspaces"
    runner = UploadJobRunner(workspaces, base_config={"mock_mode": True})
    stale_tsv = workspaces / "doc_jobfixed01" / "project" / "review" / "translate_human_review.tsv"
    stale_tsv.parent.mkdir(parents=True, exist_ok=True)
    stale_tsv.write_text("stale\n", encoding="utf-8")

    class FakeFailedOrchestrator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run(self) -> object:
            return SimpleNamespace(
                passed=False,
                failed_phase="translate",
                status="validation_failed",
                records=[
                    SimpleNamespace(
                        phase="translate", issues=[{"code": "translation_provider_missing"}]
                    )
                ],
                results=[],
            )

    with (
        patch("pipeline.workspaces.uuid.uuid4", return_value=FakeUuid()),
        patch("ui.job_runner.PhaseOrchestrator", FakeFailedOrchestrator),
    ):
        job = runner.submit_upload("doc.md", b"# Title\n\nHello world.")
        deadline = time.monotonic() + 5.0
        final = runner.get_job(job["job_id"])
        while (
            time.monotonic() < deadline
            and final is not None
            and (final["status"] in {"queued", "ingesting", "translating"})
        ):
            time.sleep(0.02)
            final = runner.get_job(job["job_id"])
    assert final is not None
    assert final is not None
    assert final["status"] == "failed"
    assert final["stage"] == "Failed at translate"
    assert "translation_provider_missing" in final["error"]
    failure_log = "\n".join(final.get("logs") or [])
    assert "Saved doc.md" in failure_log
    assert "Failed at translate" in failure_log
    assert "translation_provider_missing" in failure_log
    assert not stale_tsv.exists()

    class FakeOrchestrator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run(self) -> object:
            return SimpleNamespace(
                passed=False,
                failed_phase="ingest",
                status="validation_failed",
                records=[SimpleNamespace(phase="ingest", issues=[{"code": "PDF_ENCRYPTED"}])],
                results=[],
            )

    class FakePdfUuid:
        hex = "jobfixed02"

    pdf_runner = UploadJobRunner(tmp / "pdf_workspaces", base_config={"mock_mode": True})
    with (
        patch("pipeline.workspaces.uuid.uuid4", return_value=FakePdfUuid()),
        patch("ui.job_runner.PhaseOrchestrator", FakeOrchestrator),
    ):
        pdf_job = pdf_runner.submit_upload("doc.pdf", b"%PDF-1.4\n")
        deadline = time.monotonic() + 5.0
        pdf_final = pdf_runner.get_job(pdf_job["job_id"])
        while (
            time.monotonic() < deadline
            and pdf_final is not None
            and (pdf_final["status"] in {"queued", "ingesting", "translating"})
        ):
            time.sleep(0.02)
            pdf_final = pdf_runner.get_job(pdf_job["job_id"])
    assert pdf_final is not None
    assert pdf_final is not None
    assert pdf_final["status"] == "failed"
    assert pdf_final["stage"] == "Failed at ingest"
    assert "PDF_ENCRYPTED" in pdf_final["error"]


def test_review_redraft_uses_rules_only_not_sentence_memory(tmp_path: Path, project: Path, kb_env):
    from pipeline.review_store import ReviewStore
    from pipeline.review_tsv import REVIEW_TSV_COLUMNS

    review_dir = project / "project" / "review"
    review_dir.mkdir(parents=True)
    tsv = review_dir / "translate_human_review.tsv"
    header = "\t".join(REVIEW_TSV_COLUMNS)
    row = [
        "p1_b1:s1",
        "p1_b1",
        "1",
        "Methods",
        "Regularization reduces variance at the cost of a small bias.",
        "A regularizáció kis elfogultsággal csökkenti a varianciát.",
        "translate",
        "needs_review",
        "false_friend",
        "",
    ]
    tsv.write_text(header + "\n" + "\t".join(row) + "\n", encoding="utf-8")
    kb = kb_env.paths
    promote_from_mapping(
        {"kind": "glossary", "source_term": "bias", "preferred_hu": "torzítás", "domain": "ml"},
        kb_dir=kb.kb_dir,
        terminology_dir=kb.terminology_dir,
    )
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb)
    captured: dict[str, object] = {}

    def fake_translator(segment: dict[str, object], glossary: object = None) -> str:
        captured["segment"] = dict(segment)
        captured["glossary"] = dict(glossary or {})
        return "A regularizáció kis torzítás árán csökkenti a varianciát."

    redraft_item(store, "p1_b1:s1", fake_translator)
    segment = captured["segment"]
    assert isinstance(segment, dict)
    assert captured["glossary"].get("bias") == "torzítás"


def test_review_export_decisions_sort_sentences_and_map_multi_source_ids(
    tmp_path: Path, project: Path, kb_env
):
    from pipeline.review_store import ReviewStore
    from pipeline.review_tsv import REVIEW_TSV_COLUMNS

    review_dir = project / "project" / "review"
    review_dir.mkdir(parents=True)
    tsv = review_dir / "translate_human_review.tsv"
    rows = [
        [
            "p1_b1:s2",
            "p1_b1",
            "1",
            "",
            "Second.",
            "Második.",
            "translate",
            "needs_review",
            "check",
            "Második javítva.",
        ],
        [
            "p1_b1:s1",
            "p1_b1",
            "1",
            "",
            "First.",
            "Első.",
            "translate",
            "needs_review",
            "check",
            "Első javítva.",
        ],
        [
            "p2_b1:s1",
            "p2_b1,p2_b2",
            "2",
            "",
            "Shared.",
            "Közös.",
            "translate",
            "needs_review",
            "check",
            "Közös javítva.",
        ],
    ]
    tsv.write_text(
        "\t".join(REVIEW_TSV_COLUMNS) + "\n" + "\n".join(("\t".join(r) for r in rows)) + "\n",
        encoding="utf-8",
    )
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb_env.paths)
    store.export_decisions_json()
    decisions = json.loads((project / "decisions.json").read_text(encoding="utf-8"))
    assert decisions["p1_b1"] == "Első javítva. Második javítva."
    assert decisions["p2_b1"] == "Közös javítva."
    assert decisions["p2_b2"] == "Közös javítva."
    out_of_order = tmp_path / "out_of_order.tsv"
    header = "\t".join(REVIEW_TSV_COLUMNS)
    out_of_order.write_text(
        "\n".join(
            [
                header,
                "p1_b1:s2\tp1_b1\t1\tMethods\tSecond sentence.\tMásodik mondat.\ttranslate\tneeds_review\tsemantic_evaluator_issue\tMásodik mondat javítva.",  # noqa: E501
                "p1_b1:s1\tp1_b1\t1\tMethods\tFirst sentence.\tElső mondat.\ttranslate\tneeds_review\tsemantic_evaluator_issue\tElső mondat javítva.",  # noqa: E501
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_decisions(project, {"review_tsv_path": str(out_of_order)})
    assert loaded["p1_b1"] == "Első mondat javítva. Második mondat javítva."


def test_review_finalize_does_not_write_sentence_memory(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from core.io_utils import write_json
    from pipeline.review_store import ReviewStore

    review_dir = project / "project" / "review"
    ingest_dir = project / "project" / "artifacts" / "ingest"
    translate_dir = project / "project" / "artifacts" / "translate"
    for directory in (review_dir, ingest_dir, translate_dir):
        directory.mkdir(parents=True)
    (ingest_dir / "source.md").write_text("Beta.\n", encoding="utf-8")
    write_json(
        translate_dir / "translation.json",
        {
            "source_language": "en",
            "target_language": "hu",
            "glossary": {},
            "segments": [
                {
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "S",
                    "source_text": "Beta.",
                    "target_text": "Beta rossz.",
                    "glossary_hits": {},
                }
            ],
        },
    )
    tsv_path = review_dir / "translate_human_review.tsv"
    write_review(
        tsv_path,
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "S",
                "source_text": "Beta.",
                "target_text": "Beta rossz.",
                "proposed_target_text": "Beta helyes.",
            }
        ],
        "translate",
        {"p1_b1": ("needs_review", "polarity")},
    )
    store = ReviewStore(project, tsv_path=tsv_path, kb_paths=kb_env.paths)
    result = finalize_and_export(store)
    assert result["exported"]
    assert result["approved_segments"] == 1


def test_review_redraft_and_propagate_use_tracked_callable_logging(
    tmp_path: Path, project: Path, kb_env
):
    from pipeline.review_store import ReviewStore
    from pipeline.review_tsv import REVIEW_TSV_COLUMNS

    review_dir = project / "project" / "review"
    review_dir.mkdir(parents=True)
    tsv = review_dir / "translate_human_review.tsv"
    rows = [
        [
            "p1_b1:s1",
            "p1_b1",
            "1",
            "Methods",
            "Regularization reduces variance.",
            "A regularizáció növeli a varianciát.",
            "translate",
            "needs_review",
            "polarity",
            "",
        ],
        [
            "p2_b1:s1",
            "p2_b1",
            "2",
            "Methods",
            "Regularization reduces variance greatly.",
            "A regularizáció nagymértékben növeli a varianciát.",
            "translate",
            "needs_review",
            "polarity",
            "",
        ],
    ]
    tsv.write_text(
        "\t".join(REVIEW_TSV_COLUMNS) + "\n" + "\n".join(("\t".join(row) for row in rows)) + "\n",
        encoding="utf-8",
    )
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb_env.paths)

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

    redraft_item(
        store, "p1_b1:s1", fake_translator, config={"run_id": "review-tracked", "budget_usd": 10.0}
    )
    usage = aggregate_api_usage(project, run_id="review-tracked")
    assert usage["provider_calls"] == 1
    assert usage["input_tokens"] == 12
    assert usage["output_tokens"] == 7
    assert usage["by_phase"]["review_redraft"]["calls"] == 1
    prop = propagate_fixes(
        store,
        source_alignment_id="p1_b1:s1",
        translator_fn=fake_translator,
        config={"run_id": "prop-tracked", "budget_usd": 10.0},
    )
    assert prop["redrafted_count"] == 1
    prop_usage = aggregate_api_usage(project, run_id="prop-tracked")
    assert prop_usage["by_phase"]["review_redraft"]["calls"] == 1


def test_review_server_cli_exposes_strong_and_provider_options(tmp_path: Path, ui_client_factory):
    from pipeline.llm import build_provider_config
    from ui.server import build_parser as build_review_parser

    args = build_review_parser().parse_args(
        [
            ".",
            "--model",
            "worker-model",
            "--provider",
            "openai",
            "--base-url",
            "http://localhost:9000/v1",
            "--api-key-env",
            "MY_KEY",
            "--api",
            "responses",
            "--service-tier",
            "default",
            "--effort",
            "high",
            "--strong-model",
            "strong-model",
            "--strong-provider",
            "openrouter",
            "--strong-api-key-env",
            "STRONG_KEY",
            "--strong-api",
            "chat",
        ]
    )
    cfg = build_provider_config(args)
    assert cfg["llm_model"] == "worker-model"
    assert cfg["llm_provider"] == "openai"
    assert cfg["llm_base_url"] == "http://localhost:9000/v1"
    assert cfg["llm_api_key_env"] == "MY_KEY"
    assert cfg["llm_api"] == "responses"
    assert cfg["llm_service_tier"] == "default"
    assert cfg["llm_effort"] == "high"
    assert cfg["llm_strong_model"] == "strong-model"
    assert cfg["llm_strong_provider"] == "openrouter"
    assert cfg["llm_strong_base_url"] == "https://openrouter.ai/api/v1"
    assert cfg["llm_strong_api_key_env"] == "STRONG_KEY"
    assert cfg["llm_strong_api"] == "chat"
    tmp = tmp_path
    _, server = ui_client_factory(tmp / "proj", kb_dir=tmp / "kb", pipeline_config=cfg)
    assert server.pipeline_config["kb_dir"] == str(tmp / "kb")
    assert server.pipeline_config["llm_strong_model"] == "strong-model"
    assert server.pipeline_config["llm_api_key_env"] == "MY_KEY"
    assert server.job_runner._base_config["llm_strong_model"] == "strong-model"


def test_promote_auto_resolves_clean_pending_row_for_finalize_export(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from core.io_utils import write_json
    from pipeline.kb import promote_from_mapping
    from pipeline.review_store import ReviewStore

    review_dir = project / "project" / "review"
    ingest_dir = project / "project" / "artifacts" / "ingest"
    translate_dir = project / "project" / "artifacts" / "translate"
    for d in (review_dir, ingest_dir, translate_dir):
        d.mkdir(parents=True)
    (ingest_dir / "source.md").write_text("The learning rate is 0.01.\n", encoding="utf-8")
    seg = {
        "segment_id": "p1_b1",
        "page": 1,
        "section": "S",
        "source_text": "The learning rate is 0.01.",
        "target_text": "A tanulási sebesség 0,01.",
        "glossary_hits": {},
    }
    write_json(
        translate_dir / "translation.json",
        {"source_language": "en", "target_language": "hu", "glossary": {}, "segments": [seg]},
    )
    tsv = review_dir / "translate_human_review.tsv"
    write_review(tsv, [seg], "translate", {"p1_b1": ("needs_review", "TERM_GLOSSARY_MISS")})
    kb = kb_env.paths
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb)
    promote_from_mapping(
        {
            "kind": "variant",
            "source_term": "learning rate",
            "preferred_hu": "tanulási sebesség",
            "domain": "ml",
        },
        kb_dir=kb.kb_dir,
        terminology_dir=kb.terminology_dir,
    )
    reval = store.revalidate_pending(mark_clean_resolved=True)
    assert reval["now_clean_ids"] == ["p1_b1:s1"]
    exp = finalize_and_export(store, pipeline_config={"mock_mode": True})
    assert exp["exported"]
    assert (project / "results" / "summary.json").is_file()
    assert (project / "results" / "summary.md").is_file()
    assert "summary.json" in {f["name"] for f in exp["files"]}


def test_mock_studio_upload_ignores_placeholder_translation_fidelity_issues(
    tmp_path: Path, project: Path, ui_client_factory
):
    import base64

    source = b"# Draft\n\nSee Fig. 1 and equation (9). Non-linear units are not zero.\n"
    tmp = tmp_path
    client, server = ui_client_factory(
        project, kb_dir=tmp / "kb", workspaces_dir=tmp / "workspaces"
    )
    job = client.post(
        "/api/upload",
        json={"filename": "draft.md", "content_base64": base64.b64encode(source).decode("ascii")},
    ).json()
    deadline = time.monotonic() + 10.0
    final = job
    while time.monotonic() < deadline:
        final = client.get(f"/api/job/{job['job_id']}").json()
        if final["status"] in {"ready_for_review", "failed"}:
            break
        time.sleep(0.05)
    assert final["status"] == "ready_for_review", final
    assert Path(final["tsv_path"]).is_file()
    logs = "\n".join(final.get("logs") or [])
    assert "ingest: starting" in logs
    assert "Reading digital MD document" in logs
    assert "ingest: passed" in logs
    assert "translate: starting" in logs
    assert "translate: Loading source segments" in logs
    assert "Ready for review" in logs


def test_review_server_idle_startup_has_no_default_tsv(tmp_path: Path, ui_client_factory):
    client, srv = ui_client_factory(None)
    assert srv.store.project is None
    assert srv.store.tsv_path is None
    assert not (tmp_path / "workspaces" / "default").exists()
    payload = client.get("/api/queue").json()
    assert not payload["workspace_loaded"]
    assert payload["tsv_path"] == ""
    assert payload["items"] == []


def test_promote_does_not_auto_resolve_semantic_failures(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from pipeline.kb import promote_from_mapping
    from pipeline.review_store import ReviewStore

    review_dir = project / "project" / "review"
    review_dir.mkdir(parents=True)
    tsv = review_dir / "translate_human_review.tsv"
    seg = {
        "segment_id": "p1_b1",
        "page": 1,
        "section": "Methods",
        "source_text": "Increasing regularization decreases variance.",
        "target_text": "A regularizáció növelése növeli a varianciát.",
    }
    write_review(tsv, [seg], "translate", {"p1_b1": ("needs_review", "semantic_evaluator_issue")})
    kb = kb_env.paths
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb)
    promote_from_mapping(
        {
            "kind": "glossary",
            "source_term": "variance",
            "preferred_hu": "variancia",
            "domain": "ml",
        },
        kb_dir=kb.kb_dir,
        terminology_dir=kb.terminology_dir,
    )
    reval = store.revalidate_pending(mark_clean_resolved=True)
    assert reval["now_clean_ids"] == []
    assert reval["still_failing_count"] == 1
    rows = store.read_rows()
    assert rows[0]["proposed_target_text"] == ""


def test_review_download_json_has_utf8_mime_and_security_headers(
    tmp_path: Path, project: Path, ui_client_factory
):
    tmp = tmp_path
    (project / "results").mkdir(parents=True)
    (project / "results" / "summary.json").write_text('{"ok": true}', encoding="utf-8")
    client, srv = ui_client_factory(project, kb_dir=tmp / "kb")
    resp = client.get("/api/download/summary.json")
    assert resp.status_code == 200
    assert resp.headers.get("Content-Type") == "application/json; charset=utf-8"
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("Cache-Control") == "no-store"
    assert resp.content == b'{"ok": true}'


def test_finalize_digital_export_blocks_deterministic_qa_regression(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from core.io_utils import write_json
    from pipeline.review_store import ReviewStore

    review_dir = project / "project" / "review"
    p3_dir = project / "project" / "artifacts" / "ingest"
    p6_dir = project / "project" / "artifacts" / "translate"
    for directory in (review_dir, p3_dir, p6_dir):
        directory.mkdir(parents=True)
    (p3_dir / "source.md").write_text("The model uses 16 GB of memory.\n", encoding="utf-8")
    write_json(
        p6_dir / "translation.json",
        {
            "source_language": "en",
            "target_language": "hu",
            "glossary": {},
            "segments": [
                {
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "The model uses 16 GB of memory.",
                    "target_text": "A modell 32 GB memóriát használ.",
                    "glossary_hits": {},
                }
            ],
        },
    )
    tsv_path = review_dir / "translate_human_review.tsv"
    write_review(
        tsv_path,
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "Methods",
                "source_text": "The model uses 16 GB of memory.",
                "target_text": "A modell 32 GB memóriát használ.",
                "proposed_target_text": "A modell 32 GB memóriát használ.",
                "glossary_hits": {},
            }
        ],
        "translate",
        {"p1_b1": ("needs_review", "numeric_mismatch")},
    )
    store = ReviewStore(project, tsv_path=tsv_path, kb_paths=kb_env.paths)
    with pytest.raises(ValueError) as ctx:
        finalize_and_export(store)
    message = str(ctx.value)
    assert "deterministic QA" in message
    assert "p1_b1" in message
    assert "STRUCT_NUMBER_UNIT_MISMATCH" in message
    assert not (project / "results" / "target.docx").exists()
    assert not (project / "results").exists()


def test_review_server_rejects_invalid_utf8_and_bad_integer_params(
    tmp_path: Path, ui_client_factory
):
    client, _srv = ui_client_factory(None, translator_fn=lambda *_a, **_k: "Fordítás")

    def post_expect_400(path: str, data: bytes) -> dict[str, object]:
        resp = client.post(path, content=data, headers={"Content-Type": "application/json"})
        assert resp.status_code == 400, path
        return resp.json()

    utf8_err = post_expect_400("/api/save", b"\xff\xfe")
    assert "UTF-8" in str(utf8_err.get("error") or "")
    propagate_err = post_expect_400(
        "/api/propagate", json.dumps({"alignment_id": "x", "max_items": ["bad"]}).encode("utf-8")
    )
    assert "max_items" in str(propagate_err.get("error") or "")


def test_export_decisions_json_removes_cleared_proposals(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from pipeline.review_store import ReviewStore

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
                "source_text": "Src.",
                "target_text": "Draft.",
            }
        ],
        "translate",
        {"p1_b1": ("needs_review", "check")},
    )
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb_env.paths)
    store.save_proposal("p1_b1:s1", "Javított.")
    store.export_decisions_json()
    assert read_json(project / "decisions.json").get("p1_b1") == "Javított."
    store.save_proposal("p1_b1:s1", "")
    store.export_decisions_json()
    assert "p1_b1" not in read_json(project / "decisions.json")


def test_finalize_human_override_bypasses_glossary_but_keeps_numeric_gates(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from core.io_utils import write_json
    from pipeline.review_store import ReviewStore

    review_dir = project / "project" / "review"
    p3_dir = project / "project" / "artifacts" / "ingest"
    p6_dir = project / "project" / "artifacts" / "translate"
    for directory in (review_dir, p3_dir, p6_dir):
        directory.mkdir(parents=True)
    source = "The learning rate is 0.01."
    target = "A sebesség 0,01."
    (p3_dir / "source.md").write_text(source + "\n", encoding="utf-8")
    write_json(
        p6_dir / "translation.json",
        {
            "source_language": "en",
            "target_language": "hu",
            "glossary": {"learning rate": "tanulási sebesség"},
            "segments": [
                {
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "S",
                    "source_text": source,
                    "target_text": target,
                    "glossary_hits": {},
                }
            ],
        },
    )
    glossary = {"learning rate": "tanulási sebesség"}
    tsv = review_dir / "translate_human_review.tsv"
    bad_target = "A sebesség 0,02."
    write_review(
        tsv,
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "S",
                "source_text": source,
                "target_text": target,
                "proposed_target_text": bad_target,
                "glossary_hits": {},
            }
        ],
        "translate",
        {"p1_b1": ("needs_review", "TERM_GLOSSARY_MISS")},
    )
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb_env.paths)
    with pytest.raises(ValueError) as ctx:
        finalize_and_export(store, pipeline_config={"glossary": glossary})
    assert "STRUCT_NUMBER_UNIT_MISMATCH" in str(ctx.value)
    assert not (project / "results").exists()


def test_headless_propagate_forwards_fixes_and_auto_applies_clean(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from pipeline.redraft import propagate_fixes
    from pipeline.review_store import ReviewStore

    review_dir = project / "project" / "review"
    p6_dir = project / "project" / "artifacts" / "translate"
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
    tsv = review_dir / "translate_human_review.tsv"
    write_review(
        tsv,
        segments,
        "translate",
        {"p1_b1": ("needs_review", "false_friend"), "p2_b1": ("needs_review", "false_friend")},
    )
    (p6_dir / "translation.json").write_text(
        json.dumps(
            {"source_language": "en", "target_language": "hu", "glossary": {}, "segments": segments}
        ),
        encoding="utf-8",
    )
    kb = kb_env.paths
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb)

    def translator(seg, g=None):
        return "Az L2 regularizáció kis torzítással csökkenti a varianciát."

    propagate_fixes(
        store,
        source_alignment_id="p1_b1:s1",
        source_term="bias",
        translator_fn=translator,
        auto_apply_clean=True,
        config={"source_language": "en", "target_language": "hu"},
    )
    updated_tsv = tsv.read_text(encoding="utf-8")
    assert "Az L2 regularizáció kis torzítással csökkenti a varianciát." in updated_tsv


def test_headless_promote_adds_rules_and_revalidates_workspace(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from pipeline.kb import promote_from_mapping
    from pipeline.review_store import ReviewStore
    from quality.terminology_kb import TerminologyKnowledgeBase

    kb_dir = kb_env.kb_dir
    review_dir = project / "project" / "review"
    review_dir.mkdir(parents=True)
    tsv = review_dir / "translate_human_review.tsv"
    write_review(
        tsv,
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "Methods",
                "source_text": "The learning rate is 0.01.",
                "target_text": "A tanulási sebesség 0,01.",
            }
        ],
        "translate",
        {"p1_b1": ("needs_review", "TERM_GLOSSARY_MISS")},
    )
    kb = kb_env.paths
    promote_from_mapping(
        {
            "kind": "variant",
            "source_term": "learning rate",
            "target_term": "tanulási sebesség",
            "domain": "ml",
        },
        kb_dir=kb.kb_dir,
        terminology_dir=kb.terminology_dir,
    )
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb)
    store.revalidate_pending(mark_clean_resolved=True)
    assert (
        "A tanulási sebesség 0,01."
        in tsv.read_text(encoding="utf-8").splitlines()[1].split("\t")[-1]
    )
    promote_from_mapping(
        {
            "kind": "false_friend",
            "source_term": "bias",
            "forbidden_term": "elfogultság",
            "target_term": "torzítás",
            "context_keywords": "variance,estimator",
            "domain": "ml",
        },
        kb_dir=kb.kb_dir,
        terminology_dir=kb.terminology_dir,
    )
    kb_obj = TerminologyKnowledgeBase.from_directory(kb_dir / "terminology")
    assert any(
        (
            ff.source_term == "bias"
            and ff.forbidden_hu == "elfogultság"
            and (ff.preferred_hu == "torzítás")
            for ff in kb_obj.false_friends
        )
    )


def test_headless_redraft_uses_kb_and_auto_applies_clean(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from pipeline.redraft import redraft_item
    from pipeline.review_store import ReviewStore

    review_dir = project / "project" / "review"
    review_dir.mkdir(parents=True)
    tsv = review_dir / "translate_human_review.tsv"
    write_review(
        tsv,
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "Methods",
                "source_text": "The model uses 16 GB of memory.",
                "target_text": "A modell 32 GB memóriát használ.",
            }
        ],
        "translate",
        {"p1_b1": ("needs_review", "numeric_mismatch")},
    )
    kb = kb_env.paths
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb)

    def translator(seg, g=None):
        return "A modell 16 GB memóriát használ."

    redraft_res = redraft_item(
        store, "p1_b1:s1", translator, config={"source_language": "en", "target_language": "hu"}
    )
    assert redraft_res["validation"]["passed"]
    store.save_proposal("p1_b1:s1", redraft_res["text"])
    saved_line = tsv.read_text(encoding="utf-8").splitlines()[1]
    assert saved_line.endswith("\tA modell 16 GB memóriát használ.")
    cand_path = review_dir / "translate_candidates.json"
    assert cand_path.is_file()
    cands = json.loads(cand_path.read_text(encoding="utf-8"))
    assert cands["p1_b1:s1"][0]["label"] == "Live Redraft (KB)"


def test_headless_queue_and_show_inspect_tsv_and_candidates(
    tmp_path: Path, project: Path, write_review, kb_env
):
    from pipeline.review_store import ReviewStore

    review_dir = project / "project" / "review"
    review_dir.mkdir(parents=True)
    tsv = review_dir / "translate_human_review.tsv"
    write_review(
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
        "translate",
        {"p1_b1": ("needs_review", "numeric_mismatch"), "p1_b2": ("passed", "")},
    )
    (review_dir / "translate_candidates.json").write_text(
        json.dumps(
            {"p1_b1:s1": [{"label": "Strong Model", "text": "A modell 16 GB memóriát használ."}]}
        ),
        encoding="utf-8",
    )
    store = ReviewStore(project, tsv_path=tsv, kb_paths=kb_env.paths)
    q = store.get_queue()
    pending = [item for item in q["items"] if not item["resolved"]]
    assert q["total"] == 2
    assert q["pending"] == 1
    assert len(pending) == 1
    assert pending[0]["alignment_id"] == "p1_b1:s1"
    item = store.get_item("p1_b1:s1")
    assert item is not None
    assert item["alignment_id"] == "p1_b1:s1"
    assert len(item["candidates"]) == 2


def test_cli_end_to_end_headless_docx_review_and_export_lifecycle(tmp_path: Path, kb_env):
    import contextlib
    from pipeline.cli import main as cli_main

    tmp = tmp_path
    kb_dir = kb_env.kb_dir
    workspaces = tmp / "workspaces"
    docx_path = tmp / "ws_docx.docx"
    document = Document()
    document.add_paragraph("The model uses 16 GB of memory.")
    document.save(docx_path)
    buf_run = io.StringIO()
    with (
        patch(
            "pipeline.cli.build_provider_callables",
            return_value={"translator": lambda seg, g=None: "A modell 32 GB memóriát használ."},
        ),
        contextlib.redirect_stdout(buf_run),
    ):
        rc_run = cli_main(
            [
                "run",
                str(docx_path),
                "--workspaces-dir",
                str(workspaces),
                "--kb-dir",
                str(kb_dir),
                "--model",
                "fake-model",
                "--json",
            ]
        )
    assert rc_run == 1
    project = Path(json.loads(buf_run.getvalue().strip().splitlines()[-1])["project"])
    assert project.parent == workspaces.resolve()
    assert (project / "uploads" / "ws_docx.docx").is_file()
    from pipeline.review_store import ReviewStore, default_review_tsv
    from pipeline.validator_api import validate_candidate_text

    kb = kb_env.paths
    store = ReviewStore(project, tsv_path=default_review_tsv(project), kb_paths=kb)
    item = store.get_item("p1_b1:s1")
    assert item is not None

    def validate(text: str) -> dict[str, object]:
        return validate_candidate_text(
            segment_id=item["primary_segment_id"],
            source_text=item["source_text"],
            candidate_text=text,
            source_language=item["source_language"],
            target_language=item["target_language"],
            glossary=item["glossary_hits"],
            terminology_dir=kb.terminology_dir,
        )

    assert not validate("A modell 32 GB memóriát használ.")["passed"]
    assert validate("A modell 16 GB memóriát használ.")["passed"]
    store.save_proposal("p1_b1:s1", "A modell 16 GB memóriát használ.")
    store.export_decisions_json()
    assert (project / "decisions.json").is_file()
    assert cli_main(["finalize", str(project), "--kb-dir", str(kb_dir), "--mock-mode"]) == 0
    assert (project / "results" / "target.docx").is_file()
    assert (project / "results" / "target.md").is_file()


def test_cli_export_passes_archived_source_pdf_for_pdf_workspace(
    tmp_path: Path, minimal_pdf: bytes, write_review
):
    from pipeline.cli import main as cli_main

    tmp = tmp_path
    project = tmp / "ws_pdf"
    p1_dir = project / "project" / "artifacts" / "ingest"
    p5_dir = p1_dir
    review_dir = project / "project" / "review"
    for d in (p1_dir, review_dir):
        d.mkdir(parents=True)
    archived_pdf = p1_dir / "source.pdf"
    archived_pdf.write_bytes(minimal_pdf)
    (p5_dir / "source_lock.json").write_text("{}", encoding="utf-8")
    tsv = review_dir / "translate_human_review.tsv"
    write_review(
        tsv,
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "Methods",
                "source_text": "Original value 42.",
                "target_text": "Eredeti érték 42.",
                "proposed_target_text": "Eredeti érték 42.",
            }
        ],
        "translate",
        {"p1_b1": ("passed", "")},
    )
    captured_cfg: dict[str, object] = {}

    def fake_finalize(store, *, pipeline_config=None):
        captured_cfg.update(pipeline_config or {})
        return {
            "exported": True,
            "mode": "full_pipeline",
            "results_dir": str(project / "results"),
            "approved_segments": 1,
            "files": [],
        }

    with patch("pipeline.cli.finalize_and_export", fake_finalize):
        rc = cli_main(
            ["finalize", str(project), "--kb-dir", str(tmp / "kb"), "--mock-mode", "--json"]
        )
    assert rc == 0
    assert captured_cfg.get("source_pdf") == str(archived_pdf.resolve())


def test_cli_headless_md_txt_docx_mock_run_exports_and_export_only(tmp_path: Path):
    import contextlib
    from pipeline.cli import main as cli_main

    tmp = tmp_path
    samples = tmp / "samples"
    samples.mkdir()
    workspaces = tmp / "workspaces"
    md = samples / "notes_md.md"
    md.write_text("# Notes\n\nRegularization reduces variance.\n", encoding="utf-8")
    txt = samples / "notes_txt.txt"
    txt.write_text("The model uses 16 GB of memory.\n", encoding="utf-8")
    docx = samples / "notes_docx.docx"
    document = Document()
    document.add_paragraph("Dropout reduces overfitting.")
    document.save(docx)
    kb = tmp / "kb"
    for source in (md, txt, docx):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "run",
                    str(source),
                    "--workspaces-dir",
                    str(workspaces),
                    "--kb-dir",
                    str(kb),
                    "--mock-mode",
                    "--json",
                ]
            )
        assert rc == 0, source
        project = Path(json.loads(buf.getvalue().strip().splitlines()[-1])["project"])
        assert project.parent == workspaces.resolve()
        assert not source.with_suffix("").exists()
        assert (project / "uploads" / source.name).is_file()
        for name in ("target.md", "source.md", "target.docx", "final_approved.tsv"):
            assert (project / "results" / name).is_file(), (source, name)


def test_docx_export_roundtrips_through_multiformat_ingest(tmp_path: Path):
    docx_path = tmp_path / "target.docx"
    doc = {
        "pages": [
            {
                "page": 1,
                "objects": [
                    {
                        "id": "p1_b1",
                        "kind": "title",
                        "text": "Title",
                        "target_text": "Mély tanulás",
                    },
                    {
                        "id": "p1_b2",
                        "kind": "heading1",
                        "text": "Methods",
                        "target_text": "Módszerek",
                    },
                    {
                        "id": "p1_b3",
                        "kind": "paragraph",
                        "text": "Regularization reduces variance.",
                        "target_text": "A regularizáció csökkenti a varianciát.",
                    },
                    {
                        "id": "p1_b4",
                        "kind": "table",
                        "text": "Metric Value",
                        "target_text": "Metrika Érték",
                        "target_table": {"rows": [["Metrika", "Érték"], ["Veszteség", "0,12"]]},
                    },
                ],
            }
        ]
    }
    export_docx(doc, docx_path)
    assert docx_path.is_file()
    assert docx_path.read_bytes().startswith(b"PK")
    reingested = ingest_to_document_model(docx_path)
    objs = reingested["pages"][0]["objects"]
    assert [o["kind"] for o in objs] == ["title", "heading", "paragraph", "table"]
    assert objs[0]["text"] == "Mély tanulás"
    assert objs[2]["text"] == "A regularizáció csökkenti a varianciát."
    assert objs[3]["table"]["rows"] == [["Metrika", "Érték"], ["Veszteség", "0,12"]]


def test_deterministic_hungarian_analyzer_and_quality_checks():
    analyzer = DeterministicHungarianAnalyzer()
    assert analyzer.available
    assert analyzer.analyze("A tanulási sebesség 0,01.")
    bad = [
        {
            "segment_id": "s1",
            "source_text": "The learning rate is 0.01.",
            "target_text": "A tanulási sebesség 0,01.",
        }
    ]
    issues = quality_hard_issues(bad, {})
    assert "TERM_GLOSSARY_MISS" in {i["code"] for i in issues}


def test_http_finalize_export_and_download_deliverables(
    tmp_path: Path, project: Path, ui_client_factory, write_review
):
    kb_dir = tmp_path / "central_kb"
    review_dir = project / "project" / "review"
    p3_dir = project / "project" / "artifacts" / "ingest"
    p6_dir = project / "project" / "artifacts" / "translate"
    review_dir.mkdir(parents=True, exist_ok=True)
    p3_dir.mkdir(parents=True, exist_ok=True)
    p6_dir.mkdir(parents=True, exist_ok=True)
    (p3_dir / "source.md").write_text(
        "# Introduction\n\nRegularization reduces variance.\n", encoding="utf-8"
    )
    segments = [
        {
            "segment_id": "p1_b1",
            "page": 1,
            "section": "Introduction",
            "source_text": "Introduction",
            "target_text": "Bevezetés",
            "proposed_target_text": "Bevezetés",
            "glossary_hits": {},
        },
        {
            "segment_id": "p1_b2",
            "page": 1,
            "section": "Introduction",
            "source_text": "Regularization reduces variance.",
            "target_text": "A regularizáció növeli a varianciát.",
            "glossary_hits": {},
        },
    ]
    tsv_path = review_dir / "translate_human_review.tsv"
    write_review(
        tsv_path,
        segments,
        "translate",
        {"p1_b1": ("passed", ""), "p1_b2": ("needs_review", "polarity")},
    )
    (p6_dir / "translation.json").write_text(
        json.dumps(
            {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {},
                "segments": segments,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    client, server = ui_client_factory(project, tsv_path=tsv_path, kb_dir=kb_dir)

    def post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
        return client.post(path, json=payload).json()

    post_json(
        "/api/save",
        {
            "alignment_id": "p1_b2:s1",
            "proposed_target_text": "A regularizáció csökkenti a varianciát.",
        },
    )
    exp = post_json("/api/export", {})
    assert exp["exported"]
    assert exp["mode"] == "pipeline"
    names = {f["name"] for f in exp["files"]}
    assert {"target.docx", "target.md", "source.md", "final_approved.tsv"} <= names
    resp = client.get("/api/download/target.docx")
    assert resp.status_code == 200
    assert resp.content.startswith(b"PK")
    resp = client.get("/api/download/target.md")
    assert "Bevezetés" in resp.text
    assert "A regularizáció csökkenti a varianciát." in resp.text
    resp = client.get("/api/download/..%2Fdecisions.json")
    assert resp.status_code == 400
    assert exp["approved_segments"] == 2


def test_finalize_blocks_pending_rows_and_locks_only_approved_segments(
    tmp_path: Path, seed_export_workspace
):
    project, tsv_path, kb_dir = seed_export_workspace(tmp_path)
    store = ReviewStore(project, tsv_path=tsv_path, kb_paths=KBPaths.resolve(kb_dir=kb_dir))
    with pytest.raises(ValueError):
        finalize_and_export(store)
    assert not (project / "results" / "target.docx").exists()
    store.save_proposal("p1_b2:s1", "Beta helyes.")
    result = finalize_and_export(store)
    assert result["exported"]
    assert result["approved_segments"] == 2


def test_finalize_full_pipeline_failure_fails_closed(tmp_path: Path, seed_export_workspace):
    project, tsv_path, kb_dir = seed_export_workspace(tmp_path, with_lock=True)
    store = ReviewStore(project, tsv_path=tsv_path, kb_paths=KBPaths.resolve(kb_dir=kb_dir))
    store.save_proposal("p1_b2:s1", "Beta helyes.")
    (project / "project" / "artifacts" / "ingest" / "source.md").unlink()
    with pytest.raises(RuntimeError) as ctx:
        finalize_and_export(store, pipeline_config={"mock_mode": True})
    assert "ingest" in str(ctx.value)
    assert not (project / "results" / "target.docx").exists()
