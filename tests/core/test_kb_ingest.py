"""Unit and integration tests for bulk bitext ingestion + trust_tier isolation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline.kb_ingest import check_bitext_pair, ingest_bitext
from pipeline.kb_ingest import main as ingest_main
from pipeline.knowledge_home import (
    TRUST_TIER_BULK,
    TRUST_TIER_HUMAN,
    KnowledgeStore,
)


class TestKBIngest(unittest.TestCase):
    def test_deterministic_admission_filters_noisy_pairs(self) -> None:
        self.assertIsNone(
            check_bitext_pair(
                "Regularization reduces variance at the cost of a small bias.",
                "A regularizáció csökkenti a varianciát, kis torzítás árán.",
            )
        )
        self.assertEqual(
            check_bitext_pair("The model uses 16 GB of RAM.", "A modell 32 GB RAM-ot használ."),
            "numeric_mismatch",
        )
        self.assertEqual(
            check_bitext_pair(
                "The update is $\\theta_{t+1} = \\theta_t - \\eta g$.",
                "A frissítés $\\theta_{t+1} = \\theta_t + \\eta g$.",
            ),
            "math_mismatch",
        )
        self.assertEqual(
            check_bitext_pair(
                "This method does not require labeled data.",
                "Ez a módszer címkézett adatokat igényel.",
            ),
            "negation_mismatch",
        )
        self.assertEqual(
            check_bitext_pair(
                "Gradient descent updates weights.",
                "Gradient descent updates weights.",
            ),
            "untranslated_copy",
        )
        self.assertEqual(
            check_bitext_pair(
                "This is a long English sentence explaining distributed GPU memory optimization in detail.",
                "Rövid.",
            ),
            "too_short",
        )

    def test_bulk_ingest_tsv_jsonl_tmx_and_trust_tier_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus_dir = tmp_path / "books"
            corpus_dir.mkdir()
            kb_dir = tmp_path / "central_kb"
            store = KnowledgeStore(kb_dir / "memory.jsonl")

            # Seed a Tier-1 human-approved entry that bulk Tier-3 must NEVER overwrite
            store.record_example(
                source_en="Regularization reduces variance at the cost of a small bias.",
                draft_hu="A regularizáció kis elfogultsággal csökkenti a varianciát.",
                approved_hu="A regularizáció kis torzítás árán csökkenti a varianciát.",
                trust_tier=TRUST_TIER_HUMAN,
                domain="ml",
                project_id="human_review_1",
            )

            # 1. TSV book (1 conflict with tier 1, 1 clean, 1 numeric mismatch)
            (corpus_dir / "book1.tsv").write_text(
                "source_en\ttarget_hu\n"
                "Regularization reduces variance at the cost of a small bias.\tA regularizáció elfogultsággal csökkenti a varianciát.\n"
                "Gradient descent updates the weight matrix iteratively.\tA gradiens módszer iteratívan frissíti a súlymátrixot.\n"
                "The cluster has 8 GPUs.\tA fürt 16 GPU-val rendelkezik.\n",
                encoding="utf-8",
            )

            # 2. JSONL book (1 clean, 1 math mismatch)
            (corpus_dir / "book2.jsonl").write_text(
                "\n".join([
                    json.dumps({
                        "source_en": "Backpropagation computes gradients across every hidden layer.",
                        "target_hu": "A hibavisszaterjesztés kiszámítja a gradienseket minden rejtett rétegen.",
                    }, ensure_ascii=False),
                    json.dumps({
                        "source_en": "Loss is $L = x^2$.",
                        "target_hu": "A veszteség $L = x^3$.",
                    }, ensure_ascii=False),
                ]) + "\n",
                encoding="utf-8",
            )

            # 3. TMX book (1 clean)
            (corpus_dir / "book3.tmx").write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<tmx version="1.4"><body>\n'
                '  <tu>\n'
                '    <tuv xml:lang="en-US"><seg>Dropout reduces overfitting in deep neural networks.</seg></tuv>\n'
                '    <tuv xml:lang="hu-HU"><seg>A dropout csökkenti a túltanulást a mély neurális hálózatokban.</seg></tuv>\n'
                '  </tu>\n'
                '</body></tmx>\n',
                encoding="utf-8",
            )

            stats = ingest_bitext(
                corpus_dir,
                store=store,
                domain="ml",
                trust_tier=TRUST_TIER_BULK,
                batch_size=2,
            )

            self.assertEqual(stats.files_processed, 3)
            self.assertEqual(stats.total_seen, 6)
            self.assertEqual(stats.accepted, 4)
            self.assertEqual(stats.added, 3)
            self.assertEqual(stats.skipped_lower_trust, 1)
            self.assertEqual(stats.rejected_by_reason.get("numeric_mismatch"), 1)
            self.assertEqual(stats.rejected_by_reason.get("math_mismatch"), 1)

            # Human Tier-1 translation survived untouched and ranks first
            hits = store.retrieve_few_shot(
                "Regularization reduces variance at the cost of a small bias.",
                domain="ml",
                max_examples=2,
            )
            self.assertGreaterEqual(len(hits), 1)
            self.assertIn("torzítás", hits[0]["approved_target"])
            self.assertIn("elfogultsággal", hits[0]["rejected_draft"])

            # Bulk Tier-3 examples are retrievable via token-overlap memory
            tmx_hits = store.retrieve_few_shot("Dropout overfitting neural networks", domain="ml")
            self.assertEqual(len(tmx_hits), 1)
            self.assertIn("túltanulást", tmx_hits[0]["approved_target"])

            # Verify tier counts in stats()
            s = store.stats()
            self.assertEqual(s["by_tier"]["tier_1_human"], 1)
            self.assertEqual(s["by_tier"]["tier_3_bulk"], 3)

            # Dry-run CLI works cleanly
            self.assertEqual(
                ingest_main(["--input", str(corpus_dir), "--kb-dir", str(kb_dir), "--dry-run"]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
