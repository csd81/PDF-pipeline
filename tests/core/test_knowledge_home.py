"""Unit and integration tests for centralized kb/ (JSONL memory + global TSVs)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.knowledge_home import (
    KnowledgeStore,
    ensure_kb_home,
    resolve_central_terminology_dir,
    resolve_knowledge_db_path,
)
from core.learned_memory import retrieve_central_few_shot
from core.terminology_loader import load_knowledge_base
from ui.knowledge_db import KnowledgeDB


class TestKnowledgeHome(unittest.TestCase):
    def test_bootstrap_seeds_global_tsvs_and_persists_across_projects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kb_root = Path(tmp) / "central_kb"
            home = ensure_kb_home(kb_root)
            term_dir = home / "terminology"
            self.assertTrue((term_dir / "glossary.tsv").is_file())
            self.assertTrue((term_dir / "false_friends.tsv").is_file())

            # Project A promotes a new term and records a human-edited example
            kdb_a = KnowledgeDB(kb_dir=kb_root)
            kdb_a.promote_glossary("attention head", "figyelmi fej", domain="ml")
            kdb_a.record_learned_example(
                alignment_id="p1_b1:s1",
                source_en="Regularization reduces variance at the cost of a small bias.",
                draft_hu="A regularizáció csökkenti a varianciát, kis elfogultsággal.",
                approved_hu="A regularizáció csökkenti a varianciát, kis torzítás árán.",
                project_id="project_alpha",
                domain="ml",
            )

            # Project B (completely separate workspace) reads from the same central kb_root
            cfg_b = {"kb_dir": str(kb_root)}
            self.assertEqual(resolve_central_terminology_dir(cfg_b), term_dir.resolve())
            loaded_kb = load_knowledge_base(cfg_b)
            self.assertTrue(
                any(
                    e.source_term == "attention head" and e.canonical_hu == "figyelmi fej"
                    for e in loaded_kb.glossary
                )
            )

            # JSONL memory retrieval returns Project A's fix with contrastive rejected_draft
            hits = retrieve_central_few_shot(
                "L2 regularization reduces model variance with small bias.",
                cfg_b,
                domain="ml",
                max_examples=2,
            )
            self.assertEqual(len(hits), 1)
            self.assertIn("torzítás", hits[0]["approved_target"])
            self.assertIn("elfogultsággal", hits[0]["rejected_draft"])

            stats = KnowledgeStore(resolve_knowledge_db_path(cfg_b)).stats()
            self.assertEqual(stats["examples"], 1)
            self.assertEqual(stats["edited_examples"], 1)
            self.assertEqual(stats["projects_seen"], 1)

    def test_import_jsonl_migrates_into_jsonl_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jsonl = tmp_path / "learned_v1.jsonl"
            jsonl.write_text(
                json.dumps({
                    "source_en": "Gradient descent updates the weight matrix.",
                    "draft_hu": "A gradiens módszer frissíti a súlyt.",
                    "approved_hu": "A gradiens módszer frissíti a súlymátrixot.",
                    "domain": "ml",
                    "project_id": "book_ch1",
                }, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            store = KnowledgeStore(tmp_path / "memory.jsonl")
            count = store.import_jsonl(jsonl)
            self.assertEqual(count, 1)
            hits = store.retrieve_few_shot("Gradient descent weight matrix", domain="ml")
            self.assertEqual(len(hits), 1)
            self.assertIn("súlymátrixot", hits[0]["approved_target"])

    def test_retrieve_few_shot_caches_pretokenized_index_and_reloads_on_change(self) -> None:
        from unittest.mock import patch

        from core import knowledge_home as kh
        from core.io_utils import iter_jsonl_objects as real_iter

        with tempfile.TemporaryDirectory() as tmp:
            memory = Path(tmp) / "memory.jsonl"
            seeder = KnowledgeStore(memory)
            seeder.record_example(
                source_en="Gradient descent updates the weight matrix.",
                approved_hu="A gradiens módszer frissíti a súlymátrixot.",
                domain="ml",
            )
            store = KnowledgeStore(memory)
            calls: list[str] = []

            def counting_iter(path: object):
                calls.append(str(path))
                yield from real_iter(path)  # type: ignore[arg-type]

            with patch.object(kh, "iter_jsonl_objects", side_effect=counting_iter):
                for _ in range(5):
                    hits = store.retrieve_few_shot("Gradient descent weight matrix", domain="ml")
                    self.assertEqual(len(hits), 1)
                    self.assertIn("súlymátrixot", hits[0]["approved_target"])
                self.assertEqual(len(calls), 1)

                # Same-store writes update the in-memory index without a full re-read.
                store.record_example(
                    source_en="Attention head mechanisms improve generalization.",
                    approved_hu="A figyelmi fej mechanizmusok javítják az általánosítást.",
                    domain="ml",
                )
                hits = store.retrieve_few_shot("Attention head mechanisms", domain="ml")
                self.assertEqual(len(hits), 1)
                self.assertIn("figyelmi fej", hits[0]["approved_target"])
                self.assertEqual(len(calls), 1)

                # An external writer changes the file stat signature; the cache reloads once more.
                external = {
                    "source_en": "Regularization reduces overfitting.",
                    "approved_hu": "A regularizáció csökkenti a túlilleszkedést.",
                    "draft_hu": "",
                    "was_edited": False,
                    "trust_tier": 3,
                    "domain": "ml",
                }
                memory.write_text(
                    memory.read_text(encoding="utf-8") + json.dumps(external, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                hits = store.retrieve_few_shot("Regularization reduces overfitting", domain="ml")
                self.assertEqual(len(hits), 1)
                self.assertIn("regularizáció", hits[0]["approved_target"])
                self.assertEqual(len(calls), 2)

                # The updated index still serves repeated lookups without re-reading.
                store.retrieve_few_shot("Gradient descent weight matrix", domain="ml")
                self.assertEqual(len(calls), 2)




if __name__ == "__main__":
    unittest.main()
