"""Unit and HTTP integration tests for Finalize & Export, zero-dep DOCX export, and cached HuSpaCy QA."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest

from p0_core.docx_export import export_docx
from p0_core.knowledge_home import KnowledgeStore, resolve_knowledge_db_path
from p0_core.multiformat_ingest import ingest_to_document_model
from p0_core.quality_adapter import quality_hard_issues, resolve_hungarian_analyzer
from p0_core.review_tsv import write_review_tsv
from review_ui.knowledge_db import KnowledgeDB
from review_ui.server import create_server
from review_ui.store import ReviewStore


class TestStudioExportAndAnalyzer(unittest.TestCase):
    def test_docx_export_roundtrips_through_multiformat_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docx_path = Path(tmp) / "target.docx"
            doc = {
                "pages": [{
                    "page": 1,
                    "objects": [
                        {"id": "p1_b1", "kind": "title", "text": "Title", "target_text": "Mély tanulás"},
                        {"id": "p1_b2", "kind": "heading1", "text": "Methods", "target_text": "Módszerek"},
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
                }],
            }
            export_docx(doc, docx_path)
            self.assertTrue(docx_path.is_file())
            self.assertTrue(docx_path.read_bytes().startswith(b"PK"))

            # Round-trip back through our zero-dep DOCX ingestor
            reingested = ingest_to_document_model(docx_path)
            objs = reingested["pages"][0]["objects"]
            self.assertEqual([o["kind"] for o in objs], ["title", "heading", "paragraph", "table"])
            self.assertEqual(objs[0]["text"], "Mély tanulás")
            self.assertEqual(objs[2]["text"], "A regularizáció csökkenti a varianciát.")
            self.assertEqual(objs[3]["table"]["rows"], [["Metrika", "Érték"], ["Veszteség", "0,12"]])

    def test_production_hungarian_analyzer_resolver_and_caching(self) -> None:
        a1, id1 = resolve_hungarian_analyzer("deterministic")
        a2, _id2 = resolve_hungarian_analyzer("deterministic")
        self.assertEqual(id1, "deterministic")
        self.assertIs(a1, a2)  # lru_cache returns the exact same instance

        auto_a, auto_id = resolve_hungarian_analyzer("auto")
        self.assertTrue(auto_a.available)
        self.assertTrue(auto_id == "deterministic" or auto_id.startswith("huspacy:"))

        with self.assertRaises(ValueError):
            resolve_hungarian_analyzer("unknown_backend")

        # Verify quality_hard_issues honors hungarian_analyzer config
        bad = [{
            "segment_id": "s1",
            "source_text": "The learning rate is 0.01.",
            "target_text": "A tanulási sebesség 0,01.",
        }]
        issues = quality_hard_issues(bad, {"hungarian_analyzer": "deterministic"})
        self.assertIn("TERM_GLOSSARY_MISS", {i["code"] for i in issues})

    def test_http_finalize_export_and_download_deliverables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "proj"
            kb_dir = tmp_path / "central_kb"
            review_dir = project / "project" / "review"
            p3_dir = project / "project" / "artifacts" / "p3_document"
            p6_dir = project / "project" / "artifacts" / "p6_translate"
            review_dir.mkdir(parents=True, exist_ok=True)
            p3_dir.mkdir(parents=True, exist_ok=True)
            p6_dir.mkdir(parents=True, exist_ok=True)

            (p3_dir / "document_model.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "pages": [{
                        "page": 1,
                        "width": 595.0,
                        "height": 842.0,
                        "objects": [
                            {"id": "p1_b1", "kind": "title", "text": "Introduction", "bbox": [36, 36, 500, 60]},
                            {
                                "id": "p1_b2",
                                "kind": "paragraph",
                                "text": "Regularization reduces variance.",
                                "bbox": [36, 70, 500, 110],
                            },
                        ],
                    }],
                }),
                encoding="utf-8",
            )
            segments = [
                {
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Introduction",
                    "source_text": "Introduction",
                    "target_text": "Bevezetés",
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
            tsv_path = review_dir / "p6_translate_human_review.tsv"
            write_review_tsv(
                tsv_path,
                segments,
                "p6_translate",
                {"p1_b1": ("passed", ""), "p1_b2": ("needs_review", "polarity")},
            )
            (p6_dir / "translation.json").write_text(
                json.dumps({
                    "source_language": "en",
                    "target_language": "hu",
                    "glossary": {},
                    "segments": segments,
                }, ensure_ascii=False),
                encoding="utf-8",
            )

            server = create_server(
                project,
                tsv_path=tsv_path,
                kb_dir=kb_dir,
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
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

                # 1. Human fixes p1_b2
                post_json(
                    "/api/save",
                    {
                        "alignment_id": "p1_b2:s1",
                        "proposed_target_text": "A regularizáció csökkenti a varianciát.",
                    },
                )

                # 2. One-click Finalize & Export
                exp = post_json("/api/export", {})
                self.assertTrue(exp["exported"])
                self.assertEqual(exp["mode"], "digital_direct")
                names = {f["name"] for f in exp["files"]}
                self.assertTrue({"target.docx", "target.md", "source.md", "final_approved.tsv"} <= names)

                # 3. Download target.docx and target.md via HTTP
                with urlrequest.urlopen(f"{base}/api/download/target.docx") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertTrue(resp.read().startswith(b"PK"))

                with urlrequest.urlopen(f"{base}/api/download/target.md") as resp:
                    md_text = resp.read().decode("utf-8")
                    self.assertIn("Bevezetés", md_text)
                    self.assertIn("A regularizáció csökkenti a varianciát.", md_text)

                # 4. Path traversal attempt is rejected with 400
                try:
                    urlrequest.urlopen(f"{base}/api/download/..%2Fdecisions.json")
                    self.fail("Expected HTTP 400 for path traversal")
                except urlerror.HTTPError as exc:
                    self.assertEqual(exc.code, 400)
                    exc.close()

                # 5. Approved segments were locked into central SQLite FTS5 KB
                stats = KnowledgeStore(resolve_knowledge_db_path({"kb_dir": str(kb_dir)})).stats()
                self.assertGreaterEqual(stats["by_tier"]["tier_1_human"], 2)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def _seed_export_workspace(self, root: Path, *, with_lock: bool = False) -> tuple[Path, Path, Path]:
        project = root / "proj"
        kb_dir = root / "central_kb"
        review_dir = project / "project" / "review"
        p3_dir = project / "project" / "artifacts" / "p3_document"
        p6_dir = project / "project" / "artifacts" / "p6_translate"
        p5_dir = project / "project" / "artifacts" / "p5_verify"
        for directory in (review_dir, p3_dir, p6_dir, p5_dir):
            directory.mkdir(parents=True, exist_ok=True)
        (p3_dir / "document_model.json").write_text(
            json.dumps({
                "schema_version": 1,
                "pages": [{
                    "page": 1,
                    "width": 595.0,
                    "height": 842.0,
                    "objects": [
                        {"id": "p1_b1", "kind": "paragraph", "text": "Alpha."},
                        {"id": "p1_b2", "kind": "paragraph", "text": "Beta."},
                        {"id": "p1_b3", "kind": "paragraph", "text": "Gamma."},
                    ],
                }],
            }),
            encoding="utf-8",
        )
        segments = [
            {"segment_id": "p1_b1", "page": 1, "section": "S", "source_text": "Alpha.", "target_text": "Alfa.", "glossary_hits": {}},
            {"segment_id": "p1_b2", "page": 1, "section": "S", "source_text": "Beta.", "target_text": "Beta rossz.", "glossary_hits": {}},
            {"segment_id": "p1_b3", "page": 1, "section": "S", "source_text": "Gamma.", "target_text": "Gamma piszkozat.", "glossary_hits": {}},
        ]
        (p6_dir / "translation.json").write_text(
            json.dumps({
                "source_language": "en",
                "target_language": "hu",
                "glossary": {},
                "segments": segments,
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        tsv_path = review_dir / "p6_translate_human_review.tsv"
        write_review_tsv(
            tsv_path,
            segments[:2],
            "p6_translate",
            {"p1_b1": ("passed", ""), "p1_b2": ("needs_review", "polarity")},
        )
        if with_lock:
            (p5_dir / "source_lock.json").write_text("{}", encoding="utf-8")
        return project, tsv_path, kb_dir

    def test_finalize_blocks_pending_rows_and_locks_only_approved_segments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, tsv_path, kb_dir = self._seed_export_workspace(Path(tmp))
            store = ReviewStore(
                project,
                tsv_path=tsv_path,
                knowledge_db=KnowledgeDB(kb_dir=kb_dir),
            )
            with self.assertRaises(ValueError):
                store.finalize_and_export()
            self.assertFalse((project / "results" / "target.docx").exists())
            store_db = resolve_knowledge_db_path({"kb_dir": str(kb_dir)})
            self.assertEqual(KnowledgeStore(store_db).stats()["by_tier"]["tier_1_human"], 0)

            store.save_proposal("p1_b2:s1", "Beta helyes.")
            result = store.finalize_and_export()
            self.assertTrue(result["exported"])
            self.assertEqual(KnowledgeStore(store_db).stats()["by_tier"]["tier_1_human"], 2)

    def test_finalize_full_pipeline_failure_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, tsv_path, kb_dir = self._seed_export_workspace(Path(tmp), with_lock=True)
            store = ReviewStore(
                project,
                tsv_path=tsv_path,
                knowledge_db=KnowledgeDB(kb_dir=kb_dir),
            )
            store.save_proposal("p1_b2:s1", "Beta helyes.")
            store_db = resolve_knowledge_db_path({"kb_dir": str(kb_dir)})
            tier1_before = KnowledgeStore(store_db).stats()["by_tier"]["tier_1_human"]
            with self.assertRaises(RuntimeError) as ctx:
                store.finalize_and_export(pipeline_config={"mock_mode": True})
            self.assertIn("p1_extract", str(ctx.exception))
            self.assertFalse((project / "results" / "target.docx").exists())
            self.assertEqual(
                KnowledgeStore(store_db).stats()["by_tier"]["tier_1_human"],
                tier1_before,
            )


if __name__ == "__main__":
    unittest.main()
