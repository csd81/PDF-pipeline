"""Unit and HTTP integration tests for the zero-dependency ui package."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest

from pipeline.decisions import load_decisions
from pipeline.review_tsv import write_review_tsv
from ui.knowledge_db import KnowledgeDB
from ui.server import create_server
from ui.store import ReviewStore
from ui.validator_api import validate_candidate_text

PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _setup_project(project: Path) -> Path:
    review_dir = project / "project" / "review"
    p6_dir = project / "project" / "artifacts" / "translate"
    snap_dir = project / "project" / "artifacts" / "ingest" / "snapshots"
    review_dir.mkdir(parents=True, exist_ok=True)
    p6_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    segments = [
        {
            "segment_id": "p1_b1",
            "page": 1,
            "section": "Methods",
            "source_text": "Increasing the learning rate decreases variance for $x \\in \\mathbb{R}^d$.",
            "target_text": "A tanulási ráta növelése növeli a varianciát $x \\in \\mathbb{R}^d$ esetén.",
            "glossary_hits": {"learning rate": "tanulási ráta", "variance": "variancia"},
        },
        {
            "segment_id": "p1_b2",
            "page": 1,
            "section": "Methods",
            "source_text": "The model uses 16 GB of memory.",
            "target_text": "A modell 32 GB memóriát használ.",
            "glossary_hits": {},
        },
    ]
    tsv_path = review_dir / "translate_human_review.tsv"
    write_review_tsv(
        tsv_path,
        segments,
        "translate",
        {
            "p1_b1": ("needs_review", "semantic_evaluator_issue"),
            "p1_b2": ("needs_review", "numeric_mismatch"),
        },
    )
    (p6_dir / "translation.json").write_text(
        json.dumps(
            {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {"learning rate": "tanulási ráta", "variance": "variancia"},
                "segments": segments,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (review_dir / "translate_candidates.json").write_text(
        json.dumps(
            {
                "p1_b1:s1": [
                    {
                        "label": "Strong Model",
                        "text": "A tanulási ráta növelése csökkenti a varianciát $x \\in \\mathbb{R}^d$ esetén.",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (snap_dir / "page_001.png").write_bytes(PNG_1X1)
    return tsv_path


class TestReviewUI(unittest.TestCase):
    def test_store_roundtrip_and_pipeline_decisions_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "proj"
            tsv_path = _setup_project(project)
            store = ReviewStore(
                project,
                knowledge_db=KnowledgeDB(
                    kb_dir=Path(tmp) / "kb",
                    terminology_dir=Path(tmp) / "terminology",
                    learned_jsonl=Path(tmp) / "learned.jsonl",
                ),
            )

            queue = store.get_queue()
            self.assertEqual(queue["total"], 2)
            self.assertEqual(queue["pending"], 2)
            self.assertEqual(queue["resolved"], 0)
            self.assertEqual(queue["issue_counts"]["numeric_mismatch"], 1)

            item = store.get_item("p1_b1:s1")
            self.assertIsNotNone(item)
            assert item is not None
            self.assertTrue(item["has_page_snapshot"])
            self.assertEqual(len(item["candidates"]), 2)
            self.assertEqual(item["candidates"][1]["label"], "Strong Model")
            self.assertIn("16 GB", item["context"]["next_source"])

            fixed = "A tanulási ráta növelése csökkenti a varianciát $x \\in \\mathbb{R}^d$ esetén."
            updated = store.save_proposal("p1_b1:s1", fixed)
            self.assertTrue(updated["resolved"])
            self.assertEqual(updated["proposed_target_text"], fixed)

            # Verify pipeline.decisions.load_decisions ingests the saved TSV override directly
            decisions = load_decisions(project, {"review_tsv_path": str(tsv_path)})
            self.assertEqual(decisions["p1_b1"], fixed)
            self.assertNotIn("p1_b2", decisions)

            # Verify decisions.json export
            exported = store.export_decisions_json()
            self.assertEqual(exported["exported_segments"], 1)
            dec_data = json.loads((project / "decisions.json").read_text(encoding="utf-8"))
            self.assertEqual(dec_data["p1_b1"], fixed)

    def test_live_validator_catches_and_clears_defects(self) -> None:
        bad = validate_candidate_text(
            segment_id="p1_b2",
            source_text="The model uses 16 GB of memory with $x^2$.",
            candidate_text="A modell 32 GB memóriát használ.",
        )
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["checks"]["numbers"])
        self.assertFalse(bad["checks"]["protected"])

        good = validate_candidate_text(
            segment_id="p1_b2",
            source_text="The model uses 16 GB of memory with $x^2$.",
            candidate_text="A modell 16 GB memóriát használ $x^2$ mellett.",
        )
        self.assertTrue(good["passed"], good)
        self.assertTrue(all(good["checks"].values()))

    def test_http_server_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "proj"
            _setup_project(project)
            server = create_server(
                project,
                kb_dir=Path(tmp) / "kb",
                terminology_dir=Path(tmp) / "terminology",
                learned_jsonl=Path(tmp) / "learned.jsonl",
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                # 1. GET /
                with urlrequest.urlopen(f"{base}/") as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    self.assertIn("Translation QA Review Workbench", html)

                # 2. GET /api/queue
                with urlrequest.urlopen(f"{base}/api/queue") as resp:
                    queue = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(queue["total"], 2)

                # 3. GET /api/item/p1_b2:s1
                with urlrequest.urlopen(f"{base}/api/item/p1_b2:s1") as resp:
                    item = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(item["primary_segment_id"], "p1_b2")

                # 4. POST /api/validate (bad then good)
                def post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
                    req = urlrequest.Request(
                        f"{base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlrequest.urlopen(req) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                val_bad = post_json(
                    "/api/validate",
                    {"alignment_id": "p1_b2:s1", "draft_text": "A modell 32 GB memóriát használ."},
                )
                self.assertFalse(val_bad["passed"])

                val_ok = post_json(
                    "/api/validate",
                    {"alignment_id": "p1_b2:s1", "draft_text": "A modell 16 GB memóriát használ."},
                )
                self.assertTrue(val_ok["passed"])

                # 5. POST /api/save
                saved = post_json(
                    "/api/save",
                    {
                        "alignment_id": "p1_b2:s1",
                        "proposed_target_text": "A modell 16 GB memóriát használ.",
                    },
                )
                self.assertTrue(saved["saved"])
                self.assertEqual(saved["stats"]["resolved"], 1)

                # 6. GET /api/page/1
                with urlrequest.urlopen(f"{base}/api/page/1") as resp:
                    self.assertEqual(resp.headers["Content-Type"], "image/png")
                    self.assertTrue(resp.read().startswith(b"\x89PNG"))

                # 7. Invalid page number -> 400
                with self.assertRaises(urlerror.HTTPError) as ctx:
                    urlrequest.urlopen(f"{base}/api/page/../secret")
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)



    def test_paragraph_candidates_are_projected_to_selected_review_sentence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "proj"
            review_dir = project / "project" / "review"
            translate_dir = project / "project" / "artifacts" / "translate"
            review_dir.mkdir(parents=True, exist_ok=True)
            translate_dir.mkdir(parents=True, exist_ok=True)
            segments = [{
                "segment_id": "p1_b1",
                "page": 1,
                "section": "Methods",
                "source_text": "First sentence stays. Second sentence stays.",
                "target_text": "Az első mondat marad. A második mondat marad.",
                "glossary_hits": {},
            }]
            (translate_dir / "translation.json").write_text(
                json.dumps({
                    "source_language": "en", "target_language": "hu",
                    "glossary": {}, "segments": segments,
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            write_review_tsv(
                review_dir / "translate_human_review.tsv",
                segments,
                "translate",
                {"p1_b1": ("needs_review", "style")},
            )
            (review_dir / "translate_candidates.json").write_text(
                json.dumps({
                    "p1_b1": [
                        {"label": "Worker Draft", "text": "Az első vázlat. A második vázlat."},
                        {"label": "Strong Model", "text": "Az első javítás. A második javítás."},
                    ]
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            store = ReviewStore(
                project,
                knowledge_db=KnowledgeDB(kb_dir=Path(tmp) / "kb"),
            )
            first = store.get_item("p1_b1:s1")
            second = store.get_item("p1_b1:s2")
            assert first is not None and second is not None
            first_texts = {c["label"]: c["text"] for c in first["candidates"]}
            second_texts = {c["label"]: c["text"] for c in second["candidates"]}
            self.assertEqual(first_texts["Worker Draft"], "Az első vázlat.")
            self.assertEqual(first_texts["Strong Model"], "Az első javítás.")
            self.assertEqual(second_texts["Worker Draft"], "A második vázlat.")
            self.assertEqual(second_texts["Strong Model"], "A második javítás.")

    def test_translate_emits_candidates_for_diff_viewer(self) -> None:
        from translate.translation_implementation import translate

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "proj"
            p3_dir = project / "project" / "artifacts" / "ingest"
            p3_dir.mkdir(parents=True, exist_ok=True)
            (p3_dir / "document_model.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "source_sha256": "deadbeef",
                    "page_count": 1,
                    "pages": [{
                        "page": 1,
                        "width": 595,
                        "height": 842,
                        "objects": [{
                            "id": "p1_b1",
                            "kind": "paragraph",
                            "section": "Results",
                            "text": "The error increases by 15%.",
                            "bbox": [36, 36, 500, 100],
                            "reading_order": 1,
                        }],
                    }],
                }),
                encoding="utf-8",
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
            self.assertTrue(cand_path.is_file())
            raw_cands = json.loads(cand_path.read_text(encoding="utf-8"))
            self.assertIn("p1_b1", raw_cands)
            labels = [c["label"] for c in raw_cands["p1_b1"]]
            self.assertEqual(labels, ["Worker Draft", "Repair #1", "Strong Model"])

            # Verify ReviewStore automatically feeds all candidates into the diff viewer
            store = ReviewStore(
                project,
                knowledge_db=KnowledgeDB(
                    kb_dir=Path(tmp) / "kb",
                    terminology_dir=Path(tmp) / "terminology",
                    learned_jsonl=Path(tmp) / "learned.jsonl",
                ),
            )
            item = store.get_item("p1_b1:s1")
            self.assertIsNotNone(item)
            assert item is not None
            texts = {c["text"] for c in item["candidates"]}
            self.assertIn("A hiba 25%-kal csökken.", texts)
            self.assertIn("A hiba 15%-kal csökken.", texts)
            self.assertIn("A hiba 15%-kal nő (alternatív).", texts)



    def test_knowledge_db_promotion_and_auto_logging(self) -> None:
        from quality import TerminologyKnowledgeBase
        from ui.knowledge_db import KnowledgeDB

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "proj"
            _setup_project(project)
            term_dir = tmp_path / "terminology"
            learned = tmp_path / "learned_v1.jsonl"
            kb = KnowledgeDB(kb_dir=tmp_path / "kb", terminology_dir=term_dir, learned_jsonl=learned)

            # 1. Promote glossary, variant, and false friend
            r1 = kb.promote_glossary("attention head", "figyelmi fej", domain="ml")
            self.assertEqual(r1["action"], "added")
            r2 = kb.promote_variant("loss function", "költségfüggvény", domain="ml")
            self.assertEqual(r2["action"], "added")
            r3 = kb.promote_false_friend(
                "bias", "elfogultság", "torzítás", context_keywords="variance,estimator", domain="ml"
            )
            self.assertEqual(r3["action"], "added")

            # Verify core TerminologyKnowledgeBase loads the promoted TSVs cleanly
            loaded = TerminologyKnowledgeBase.from_directory(term_dir)
            self.assertEqual(len(loaded.glossary), 1)
            self.assertEqual(loaded.glossary[0].canonical_hu, "figyelmi fej")
            self.assertEqual(len(loaded.accepted_variants), 1)
            self.assertEqual(len(loaded.false_friends), 1)
            self.assertEqual(loaded.false_friends[0].context_keywords, ("variance", "estimator"))

            # 2. HTTP /api/save auto-logs to learned_v1.jsonl and /api/promote works live
            server = create_server(
                project,
                kb_dir=tmp_path / "kb",
                terminology_dir=term_dir,
                learned_jsonl=learned,
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                def post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
                    req = urlrequest.Request(
                        f"{base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlrequest.urlopen(req) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                post_json(
                    "/api/save",
                    {
                        "alignment_id": "p1_b2:s1",
                        "proposed_target_text": "A modell 16 GB memóriát használ.",
                    },
                )
                self.assertFalse(learned.exists())

                promo = post_json(
                    "/api/promote",
                    {"kind": "glossary", "source_term": "token", "canonical_hu": "token", "domain": "ml"},
                )
                self.assertEqual(promo["action"], "added")
                self.assertEqual(promo["stats"]["counts"]["glossary"], 2)
                self.assertNotIn("learned_examples", promo["stats"]["counts"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)



    def test_live_revalidation_and_redraft_with_updated_kb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "proj"
            _setup_project(project)
            term_dir = tmp_path / "terminology"
            learned = tmp_path / "learned_v1.jsonl"

            seen_payloads: list[dict[str, object]] = []

            def fake_translator(seg: dict[str, object], glossary=None) -> str:
                seen_payloads.append(dict(seg))
                return "A modell 16 GB memória használatával működik."

            server = create_server(
                project,
                kb_dir=tmp_path / "kb",
                terminology_dir=term_dir,
                learned_jsonl=learned,
                translator_fn=fake_translator,
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                def post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
                    req = urlrequest.Request(
                        f"{base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlrequest.urlopen(req) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                # 1. Save p1_b1 -> immediately logs into learned_v1.jsonl
                post_json(
                    "/api/save",
                    {
                        "alignment_id": "p1_b1:s1",
                        "proposed_target_text": "A tanulási ráta növelése csökkenti a varianciát $x \\in \\mathbb{R}^d$ esetén.",
                    },
                )

                # 2. Promote a term -> returns live revalidation summary for remaining pending rows
                promo = post_json(
                    "/api/promote",
                    {"kind": "glossary", "source_term": "memory", "canonical_hu": "memória", "domain": "ml"},
                )
                self.assertIn("revalidation", promo)
                self.assertEqual(promo["revalidation"]["checked"], 1)  # only p1_b2 is still pending

                # 3. Call /api/redraft on p1_b2 -> new candidate added & validated
                redraft = post_json("/api/redraft", {"alignment_id": "p1_b2:s1"})
                self.assertTrue(redraft["redrafted"])
                self.assertTrue(redraft["validation"]["passed"])
                self.assertTrue(
                    any(c["label"] == "Live Redraft (KB)" for c in redraft["item"]["candidates"])
                )
                self.assertEqual(len(seen_payloads), 1)
                self.assertNotIn("few_shot_examples", seen_payloads[0])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)



    def test_propagate_fixes_redrafts_similar_pending_sentences_in_parallel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "proj"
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
            write_review_tsv(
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
                json.dumps({"source_language": "en", "target_language": "hu", "glossary": {}, "segments": segments}),
                encoding="utf-8",
            )

            term_dir = tmp_path / "terminology"
            learned = tmp_path / "learned_v1.jsonl"
            called_ids: list[str] = []

            def fake_translator(seg: dict[str, object], glossary=None) -> str:
                called_ids.append(str(seg.get("segment_id") or ""))
                return "Az L2 regularizáció kis torzítással csökkenti a varianciát."

            server = create_server(
                project,
                tsv_path=tsv_path,
                kb_dir=tmp_path / "kb",
                terminology_dir=term_dir,
                learned_jsonl=learned,
                translator_fn=fake_translator,
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                def post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
                    req = urlrequest.Request(
                        f"{base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlrequest.urlopen(req) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                # Fix Page 1 and propagate to similar pending sentences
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
                self.assertEqual(prop["affected_ids"], ["p2_b1:s1"])
                self.assertEqual(prop["redrafted_count"], 1)
                self.assertEqual(prop["clean_count"], 1)
                self.assertEqual(prop["auto_applied_count"], 1)
                self.assertEqual(called_ids, ["p2_b1"])  # p3_b1 was untouched

                # Verify p2_b1 got the propagated fix candidate and was auto-saved
                p2 = server.store.get_item("p2_b1:s1")
                assert p2 is not None
                self.assertTrue(p2["resolved"])
                self.assertTrue(
                    any(c["label"] == "Propagated Fix (KB)" for c in p2["candidates"])
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


class ReviewStudioCloseAndDefaultsTests(unittest.TestCase):
    def test_default_provider_is_gpt_6_luna_on_flex_tier(self) -> None:
        from pipeline.cli import build_parser as build_cli_parser
        from pipeline.llm import build_provider_config
        from ui.server import build_parser as build_review_parser

        cli_args = build_cli_parser().parse_args(["run", "x.pdf"])
        review_args = build_review_parser().parse_args(["."])
        for args in (cli_args, review_args):
            cfg = build_provider_config(args)
            self.assertEqual(cfg.get("llm_model"), "gpt-6-luna")
            self.assertEqual(cfg.get("llm_provider"), "openai")
            self.assertEqual(cfg.get("llm_api"), "responses")
            self.assertEqual(cfg.get("llm_api_key_env"), "OPENAI_API_KEY")
            self.assertEqual(cfg.get("llm_service_tier"), "flex")

        mock_args = build_cli_parser().parse_args(["run", "x.pdf", "--mock-mode"])
        self.assertEqual(build_provider_config(mock_args), {})
        review_mock_args = build_review_parser().parse_args([".", "--mock-mode"])
        self.assertEqual(build_provider_config(review_mock_args), {})

    def test_save_auto_distills_rules_without_storing_sentence_pairs(self) -> None:
        class FakeDistiller:
            def __call__(self, payload: dict[str, object]) -> str:
                return json.dumps({"rules": [{
                    "type": "glossary",
                    "src_term": "learning rate",
                    "preferred_hu": "tanulási ráta",
                    "confidence": 0.95,
                }]})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "proj"
            _setup_project(project)
            kb_dir = tmp_path / "kb"
            server = create_server(
                project,
                kb_dir=kb_dir,
                pipeline_config={
                    "rule_distiller": FakeDistiller(),
                    "terminology_domain": "ml",
                },
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(
                target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True
            )
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                def post(path: str, payload: dict[str, object]) -> dict[str, object]:
                    req = urlrequest.Request(
                        f"{base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlrequest.urlopen(req) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                first = post("/api/save", {
                    "alignment_id": "p1_b1:s1",
                    "proposed_target_text": "A tanulási ráta növelése csökkenti a varianciát.",
                })
                self.assertEqual(len(first["rule_candidates"]["staged"]), 1)
                self.assertEqual(first["rule_candidates"]["promoted"], [])
                self.assertTrue((kb_dir / "rule_candidates.json").is_file())
                self.assertFalse((kb_dir / "memory.jsonl").exists())

                with urlrequest.urlopen(f"{base}/api/rule-candidates") as resp:
                    listing = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(listing["candidates"]), 1)
                self.assertEqual(listing["candidates"][0]["src_term"], "learning rate")

                second = post("/api/save", {
                    "alignment_id": "p1_b2:s1",
                    "proposed_target_text": "A modell 16 GB memóriát használ.",
                })
                self.assertEqual(len(second["rule_candidates"]["promoted"]), 1)
                glossary = (kb_dir / "terminology" / "glossary.tsv").read_text(encoding="utf-8")
                self.assertIn("learning rate\ttanulási ráta", glossary)
                self.assertFalse((kb_dir / "memory.jsonl").exists())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_save_survives_distiller_budget_error_and_exposes_candidate_chips(self) -> None:
        from core.errors import BudgetExceededError

        class BudgetDistiller:
            def __call__(self, payload: dict[str, object]) -> str:
                raise BudgetExceededError("budget limit reached")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "proj"
            tsv_path = _setup_project(project)
            server = create_server(
                project,
                kb_dir=tmp_path / "kb",
                pipeline_config={"rule_distiller": BudgetDistiller()},
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(
                target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True
            )
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlrequest.urlopen(f"{base}/") as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn('id="candidateDrawer"', html)
                self.assertIn("renderCandidateDrawer", html)
                self.assertIn("formatCandidateLabel", html)
                self.assertIn("toggleCandidateDrawer", html)
                self.assertIn("loadRuleCandidates", html)
                self.assertIn("actCandidate", html)
                self.assertIn("openPromo('domain_rule')", html)
                self.assertIn("openPromo('dnt')", html)
                self.assertIn("openPromo('style')", html)

                proposal = "A modell 16 GB memóriát használ."
                req = urlrequest.Request(
                    f"{base}/api/save",
                    data=json.dumps({
                        "alignment_id": "p1_b2:s1",
                        "proposed_target_text": proposal,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(payload["saved"])
                self.assertEqual(payload["rule_candidates"]["error"], "budget_exceeded")
                self.assertEqual(payload["rule_candidates"]["staged"], [])
                self.assertIn(proposal, tsv_path.read_text(encoding="utf-8"))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_rule_candidate_approve_revalidates_and_returns_queue_stats(self) -> None:
        from pipeline.rule_distiller import RuleProposal

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "proj"
            _setup_project(project)
            server = create_server(
                project,
                kb_dir=tmp_path / "kb",
                pipeline_config={"mock_mode": True},
                host="127.0.0.1",
                port=0,
            )
            kb = server.store.knowledge_db
            gate = kb.record_candidate_rules(
                [RuleProposal(
                    rule_type="glossary", src_term="learning rate",
                    preferred_hu="tanulási ráta", domain="ml",
                )],
                segment_id="p1_b1:s1",
                project_id=project.name,
            )
            rule_key = gate["staged"][0]["rule_key"]
            thread = threading.Thread(
                target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True
            )
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                req = urlrequest.Request(
                    f"{base}/api/rule-candidates/approve",
                    data=json.dumps({"rule_key": rule_key}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(payload["approved"])
                self.assertIn("revalidation", payload)
                self.assertIn("queue_stats", payload)
                self.assertIn("glossary", payload["stats"]["counts"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_open_project_by_folder_name_and_path_and_folder_drop_markup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            workspaces = tmp_path / "workspaces"
            workspace = workspaces / "existing_project"
            _setup_project(workspace)
            server = create_server(
                None,
                kb_dir=tmp_path / "kb",
                workspaces_dir=workspaces,
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(
                target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True
            )
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlrequest.urlopen(f"{base}/") as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn('id="openProjectBtn"', html)
                self.assertIn('id="folderInput"', html)
                self.assertIn("webkitdirectory", html)
                self.assertIn("/api/open-project", html)
                self.assertIn("webkitGetAsEntry", html)

                def post(path: str, payload: dict[str, object]) -> dict[str, object]:
                    req = urlrequest.Request(
                        f"{base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlrequest.urlopen(req) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                with urlrequest.urlopen(f"{base}/api/queue") as resp:
                    idle = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(idle["workspace_loaded"])

                opened = post("/api/open-project", {"folder_name": "existing_project"})
                self.assertTrue(opened["opened"])
                self.assertTrue(opened["workspace_loaded"])
                self.assertEqual(opened["project"], str(workspace.resolve()))
                with urlrequest.urlopen(f"{base}/api/queue") as resp:
                    queue = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(queue["workspace_loaded"])
                self.assertEqual(queue["total"], 2)

                closed = post("/api/close-project", {})
                self.assertTrue(closed["closed"])
                self.assertFalse(closed["workspace_loaded"])

                reopened = post("/api/open-project", {"path": str(workspace)})
                self.assertTrue(reopened["opened"])
                self.assertEqual(reopened["project"], str(workspace.resolve()))

                req = urlrequest.Request(
                    f"{base}/api/open-project",
                    data=json.dumps({"folder_name": "missing_project"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urlerror.HTTPError) as ctx:
                    urlrequest.urlopen(req)
                self.assertEqual(ctx.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_save_and_close_project_endpoint_saves_draft_exports_and_unloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "proj"
            tsv_path = _setup_project(project)
            server = create_server(
                project,
                kb_dir=Path(tmp) / "kb",
                terminology_dir=Path(tmp) / "terminology",
                learned_jsonl=Path(tmp) / "learned.jsonl",
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(
                target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True
            )
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlrequest.urlopen(f"{base}/") as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn("Save &amp; Close Project", html)
                self.assertIn("/api/close-project", html)

                proposal = "A modell 16 GB memóriát használ."
                req = urlrequest.Request(
                    f"{base}/api/close-project",
                    data=json.dumps({
                        "alignment_id": "p1_b2:s1",
                        "proposed_target_text": proposal,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(payload["closed"])
                self.assertTrue(payload["saved"])
                self.assertFalse(payload["workspace_loaded"])
                self.assertEqual(payload["previous_project"], str(project.resolve()))

                self.assertIn(proposal, tsv_path.read_text(encoding="utf-8"))
                decisions = json.loads((project / "decisions.json").read_text(encoding="utf-8"))
                self.assertEqual(decisions.get("p1_b2"), proposal)

                with urlrequest.urlopen(f"{base}/api/queue") as resp:
                    queue = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(queue["workspace_loaded"])
                self.assertEqual(queue["tsv_path"], "")
                self.assertEqual(queue["items"], [])
                self.assertIsNone(server.store.project)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
