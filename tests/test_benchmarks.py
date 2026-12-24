"""Unit and integration tests for the QA benchmark and calibration suite."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.adapter import QualityEngineAdapter, resolve_hungarian_analyzer
from benchmarks.cache import BenchmarkCache, compute_cache_key
from benchmarks.metrics import compute_metrics, diff_reports, format_markdown_report
from benchmarks.runner import main as runner_main
from benchmarks.schema import (
    BenchmarkCase,
    BenchmarkReport,
    CoarseDecision,
    ExpectedDefect,
    load_dataset,
    validate_dataset,
)
from benchmarks.sweep import sweep_policy_thresholds
from p0_core.quality.models import Category, Severity

DATASET_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "dataset"


class TestBenchmarks(unittest.TestCase):
    def test_seed_dataset_is_valid(self) -> None:
        summary = validate_dataset(DATASET_DIR)
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["case_count"], 100)
        self.assertEqual(
            set(summary["by_bucket"].keys()),
            {
                "gold_clean",
                "semantic_defects",
                "math_structure",
                "terminology_hu",
                "repair_traps",
            },
        )

    def test_schema_rejects_accept_with_defects(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot have expected_defects"):
            BenchmarkCase(
                id="bad-1",
                bucket="gold_clean",
                domain="ml",
                source_en="Hello world.",
                target_hu="Helló világ.",
                expected_decision=CoarseDecision.ACCEPT,
                expected_defects=(
                    ExpectedDefect(category=Category.ACCURACY, severity=Severity.MAJOR),
                ),
            )

    def test_schema_rejects_repair_without_defects(self) -> None:
        with self.assertRaisesRegex(ValueError, "must declare at least one expected_defect"):
            BenchmarkCase(
                id="bad-2",
                bucket="semantic_defects",
                domain="ml",
                source_en="Hello world.",
                target_hu="Helló világ.",
                expected_decision=CoarseDecision.REPAIR,
                expected_defects=(),
            )

    def test_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = BenchmarkCache(Path(tmp) / "bench.sqlite3")
            key = compute_cache_key(
                case_id="c1",
                target_hu="szöveg",
                mode="deterministic",
                model_id="deterministic",
                prompt_hash="none",
                policy_digest="abc",
            )
            self.assertIsNone(cache.get(key))
            cache.put(key, {"ok": True, "score": 0.0})
            self.assertEqual(cache.get(key), {"ok": True, "score": 0.0})
            self.assertEqual(cache.clear(), 1)
            self.assertIsNone(cache.get(key))

    def test_deterministic_eval_and_sweep_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases, _ = load_dataset(DATASET_DIR)
            cache = BenchmarkCache(Path(tmp) / "cache.sqlite3")
            adapter = QualityEngineAdapter(cache=cache)

            results = tuple(adapter.evaluate_case(c, mode="deterministic") for c in cases)
            self.assertEqual(len(results), len(cases))
            self.assertTrue(all(not r.from_cache for r in results))

            cached_results = tuple(adapter.evaluate_case(c, mode="deterministic") for c in cases)
            self.assertTrue(all(r.from_cache for r in cached_results))

            metrics = compute_metrics(results)
            self.assertEqual(metrics["total_cases"], len(cases))
            self.assertGreaterEqual(metrics["routing_accuracy"], 0.0)
            self.assertLessEqual(metrics["routing_accuracy"], 1.0)
            self.assertIn("Routing Confusion Matrix", format_markdown_report(metrics))

            pareto = sweep_policy_thresholds(results)
            self.assertGreaterEqual(len(pareto), 1)

    def test_repair_outcome_regression_detection(self) -> None:
        case = BenchmarkCase(
            id="rep-test",
            bucket="repair_traps",
            domain="ml",
            source_en="During model training, the bias parameter $b_k$ is updated via gradient descent.",
            target_hu="A modell edzés során a $b_k$ eltolási paraméter gradiens módszerrel frissül.",
            expected_decision=CoarseDecision.REPAIR,
            expected_defects=(
                ExpectedDefect(
                    category=Category.TERMINOLOGY,
                    severity=Severity.MAJOR,
                    span_hu="edzés",
                    required_detector="deterministic",
                ),
            ),
            forbidden_regressions=("$b_k$", "eltolási paraméter"),
        )

        bad_adapter = QualityEngineAdapter(
            repair_hook=lambda _c, _i: "A modell tanítása során az eltolási paraméter gradiens módszerrel frissül."
        )
        bad_res = bad_adapter.evaluate_case(case, mode="deterministic", eval_repair=True, use_cache=False)
        self.assertIsNotNone(bad_res.repair_outcome)
        assert bad_res.repair_outcome is not None
        self.assertEqual(bad_res.repair_outcome.status, "regressed")
        self.assertIn("$b_k$", bad_res.repair_outcome.missing_forbidden_tokens)

        good_adapter = QualityEngineAdapter(
            repair_hook=lambda _c, _i: "A modell tanítása során a $b_k$ eltolási paraméter gradiens módszerrel frissül."
        )
        good_res = good_adapter.evaluate_case(case, mode="deterministic", eval_repair=True, use_cache=False)
        self.assertIsNotNone(good_res.repair_outcome)
        assert good_res.repair_outcome is not None
        self.assertEqual(good_res.repair_outcome.status, "fixed_cleanly")

    def test_adapter_preserves_document_level_issues(self) -> None:
        from unittest.mock import patch

        case = BenchmarkCase(
            id="doc-level-issue",
            bucket="gold_clean",
            domain="ml",
            source_en="Hello world.",
            target_hu="Helló világ.",
            expected_decision=CoarseDecision.ACCEPT,
        )
        adapter = QualityEngineAdapter()
        with patch.object(
            adapter,
            "_segment_maps",
            return_value=({"seg_1_target": ""}, {"seg_1_target": "Helló világ."}),
        ):
            res = adapter.evaluate_case(case, mode="deterministic", use_cache=False)
        segment_ids = {issue.segment_id for issue in res.actual_issues}
        rule_ids = {issue.rule_id for issue in res.actual_issues}
        self.assertIn("<document>", segment_ids)
        self.assertIn("STRUCT_EMPTY_SOURCE_DOCUMENT", rule_ids)

    def test_cli_validate_eval_diff_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out1 = tmp_path / "r1.json"
            out2 = tmp_path / "r2.json"
            sweep_out = tmp_path / "sweep.json"
            cache_db = tmp_path / "cli_cache.sqlite3"

            self.assertEqual(runner_main(["validate", "--dataset", str(DATASET_DIR)]), 0)
            self.assertEqual(
                runner_main([
                    "eval", "--dataset", str(DATASET_DIR), "--mode", "deterministic",
                    "--cache", str(cache_db), "--out", str(out1),
                ]),
                0,
            )
            self.assertEqual(
                runner_main([
                    "eval", "--dataset", str(DATASET_DIR), "--mode", "deterministic",
                    "--cache", str(cache_db), "--out", str(out2),
                ]),
                0,
            )
            self.assertEqual(runner_main(["diff", str(out1), str(out2)]), 0)
            self.assertEqual(
                runner_main(["sweep", "--input", str(out1), "--top", "5", "--out", str(sweep_out)]),
                0,
            )

            delta = diff_reports(
                json.loads(out1.read_text(encoding="utf-8")),
                json.loads(out2.read_text(encoding="utf-8")),
            )
            self.assertEqual(delta["improved_cases"], [])
            self.assertEqual(delta["regressed_cases"], [])
            report = BenchmarkReport.from_dict(json.loads(out1.read_text(encoding="utf-8")))
            self.assertEqual(report.mode, "deterministic")



    def test_full_mode_wires_semantic_qa_hook(self) -> None:
        case = BenchmarkCase(
            id="sem-full-test",
            bucket="semantic_defects",
            domain="ml",
            source_en="Increasing the regularization strength decreases model variance.",
            target_hu="A regularizáció erősségének növelése növeli a modell varianciáját.",
            expected_decision=CoarseDecision.REPAIR,
            expected_defects=(
                ExpectedDefect(
                    category=Category.ACCURACY,
                    severity=Severity.MAJOR,
                    span_hu="növeli",
                    required_detector="semantic",
                ),
            ),
        )

        def fake_judge(seg: dict[str, object]) -> dict[str, object]:
            if "növeli" in str(seg.get("target_text") or ""):
                return {
                    "passed": False,
                    "score": 0.2,
                    "issues": [
                        {
                            "category": "accuracy",
                            "severity": "major",
                            "source_span": "decreases",
                            "target_span": "növeli",
                            "message": "Polarity inversion: decreases -> növeli",
                        }
                    ],
                }
            return {"passed": True, "score": 0.98, "issues": []}

        adapter = QualityEngineAdapter(
            config={"semantic_evaluator": fake_judge, "semantic_evaluate_all": True},
            model_id="fake-judge",
            prompt_hash="test-v1",
        )
        res = adapter.evaluate_case(case, mode="full", use_cache=False)
        self.assertNotEqual(res.actual_coarse_decision, "accept")
        self.assertTrue(
            any(
                i.category == "accuracy" and i.detector == "economical_llm_judge"
                for i in res.actual_issues
            )
        )


    def test_analyzer_resolution_and_cache_key_isolation(self) -> None:
        det_analyzer, det_id = resolve_hungarian_analyzer("deterministic")
        self.assertEqual(det_id, "deterministic")
        self.assertTrue(det_analyzer.available)

        auto_analyzer, auto_id = resolve_hungarian_analyzer("auto")
        self.assertTrue(auto_analyzer.available)
        self.assertTrue(auto_id == "deterministic" or auto_id.startswith("huspacy:"))

        with self.assertRaises(ValueError):
            resolve_hungarian_analyzer("invalid_backend")

        k_det = compute_cache_key(
            case_id="c1",
            target_hu="szöveg",
            mode="deterministic",
            model_id="deterministic",
            prompt_hash="none",
            policy_digest="abc",
            analyzer_id="deterministic",
        )
        k_hu = compute_cache_key(
            case_id="c1",
            target_hu="szöveg",
            mode="deterministic",
            model_id="deterministic",
            prompt_hash="none",
            policy_digest="abc",
            analyzer_id="huspacy:hu_core_news_lg",
        )
        self.assertNotEqual(k_det, k_hu)

    def test_learned_memory_jsonl_is_excluded_from_benchmark_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gold = DATASET_DIR / "v1_gold_clean.jsonl"
            (root / gold.name).write_text(gold.read_text(encoding="utf-8"), encoding="utf-8")
            (root / "learned_v1.jsonl").write_text(
                json.dumps({"source_en": "A term.", "approved_hu": "Egy kifejezés."}) + "\n",
                encoding="utf-8",
            )
            summary = validate_dataset(root)
            self.assertEqual(summary["case_count"], 30)
            cases, _ = load_dataset(root)
            self.assertTrue(all(case.id.startswith("gold-") for case in cases))


if __name__ == "__main__":
    unittest.main()
