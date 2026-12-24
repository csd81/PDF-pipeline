"""Unit and integration tests for learned_v1.jsonl few-shot memory retrieval."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from p0_core.learned_memory import (
    load_learned_examples,
    retrieve_few_shot_examples,
)
from p0_core.llm import llm_translate_callable
from p6_translate.implementation import translate


class TestLearnedMemory(unittest.TestCase):
    def test_load_and_retrieve_prefers_high_overlap_and_edited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "learned_v1.jsonl"
            rows = [
                {
                    "alignment_id": "p1_b1:s1",
                    "domain": "ml",
                    "source_en": "Regularization reduces variance at the cost of a small bias.",
                    "draft_hu": "A regularizáció csökkenti a varianciát, kis elfogultsággal.",
                    "approved_hu": "A regularizáció csökkenti a varianciát, kis torzítás árán.",
                    "was_edited": True,
                },
                {
                    "alignment_id": "p1_b2:s1",
                    "domain": "ml",
                    "source_en": "The weather in Budapest is sunny today.",
                    "draft_hu": "Budapesten ma napos az idő.",
                    "approved_hu": "Budapesten ma napos az idő.",
                    "was_edited": False,
                },
            ]
            jsonl.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            examples = load_learned_examples(jsonl, domain="ml")
            self.assertEqual(len(examples), 2)

            hits = retrieve_few_shot_examples(
                "Adding L2 regularization reduces model variance with slight bias.",
                examples,
                max_examples=2,
            )
            self.assertEqual(len(hits), 1)
            self.assertIn("torzítás", hits[0]["approved_target"])

    def test_p6_translate_injects_few_shot_examples_into_translator_and_llm_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "proj"
            p3_dir = project / "project" / "artifacts" / "p3_document"
            p3_dir.mkdir(parents=True, exist_ok=True)
            (p3_dir / "document_model.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "source_sha256": "abc123",
                    "page_count": 1,
                    "pages": [{
                        "page": 1,
                        "width": 595,
                        "height": 842,
                        "objects": [{
                            "id": "p1_b1",
                            "kind": "paragraph",
                            "section": "Methods",
                            "text": "Regularization reduces variance with small bias.",
                            "bbox": [36, 36, 500, 100],
                            "reading_order": 1,
                        }],
                    }],
                }),
                encoding="utf-8",
            )
            learned = tmp_path / "learned_v1.jsonl"
            learned.write_text(
                json.dumps({
                    "alignment_id": "p0_b1:s1",
                    "domain": "ml",
                    "source_en": "Regularization reduces variance at the cost of introducing a small bias.",
                    "approved_hu": "A regularizáció csökkenti a varianciát, cserébe kis torzítást vezet be.",
                    "was_edited": True,
                }, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            captured_payloads: list[dict[str, object]] = []

            def fake_transport(payload: dict[str, object]) -> dict[str, object]:
                captured_payloads.append(payload)
                return {
                    "choices": [{"message": {"content": "A regularizáció kis torzítással csökkenti a varianciát."}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                }

            llm_fn = llm_translate_callable({
                "llm_model": "fake-model",
                "llm_provider": "openrouter",
                "llm_api": "chat",
                "llm_transport": fake_transport,
            })

            out_dir = project / "staging_p6"
            out_dir.mkdir(parents=True, exist_ok=True)
            res = translate(
                project,
                out_dir,
                {
                    "mock_mode": True,
                    "translator": llm_fn,
                    "learned_jsonl": str(learned),
                    "few_shot_max_examples": 2,
                    "max_repair_attempts": 0,
                },
            )
            self.assertTrue(res["passed"])
            self.assertEqual(len(captured_payloads), 1)
            user_msg = json.loads(captured_payloads[0]["messages"][1]["content"])
            self.assertIn("few_shot_examples", user_msg)
            self.assertEqual(len(user_msg["few_shot_examples"]), 1)
            self.assertIn("torzítást", user_msg["few_shot_examples"][0]["approved_target"])


if __name__ == "__main__":
    unittest.main()
