import functools
import io
import json
import os
import threading
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from pipeline import publication as publication
from pipeline.artifact_contract import ArtifactManifest, validate_artifact_manifest
from core.io_utils import read_json
from pipeline.cli import build_config, build_parser
from core.errors import BudgetExceededError, ConfigurationError, InsufficientDiskSpaceError
from pipeline.llm import _cost_usd, build_provider_callables, chat, llm_semantic_evaluator_callable
from pipeline.phase_contract import CONTRACT_PHASES, PHASE_CONFIG_KEYS, phase_config_fingerprint, validate_phase_config
from pipeline.phase_helpers import commit_phase_result
from pipeline.orchestrator import PhaseOrchestrator
from pipeline.publication import _check_deliverable
from pipeline.quality_adapter import _GenericLinguisticValidator, quality_hard_issues, quality_qa_issues, run_custom_evaluators
from core.redaction import collect_secret_values, is_secret_key
from core.tex_utils import TEX_UNICODE_FALLBACK_PREAMBLE, UNSAFE_TEX_RE, is_equation_line
from pipeline.semantic_qa import evaluate_semantic_qa
from core import budget
from core.budget import aggregate_api_usage
from core.execution import invoke_tracked_callable, run_bounded
from core.budget import budget_ledger
from core.run_log import append_event
from export.validator import evaluate_build as build_qa_evaluate
from export.validator import validate_build as build_validate
from export.assembler import _compile_target_pdf
from ingest.reconstruct_implementation import render_latex
from export.reflow_latex import LayoutOverflowError, _layout_reflow_entries, render_target_latex
from export.reflow_latex import _collect_fixed_anchors
from export.pdf_verifier import _check_figure_refs
from export.validator import _validate_markdown
from export.pdf_verifier import _verify_pdf
from ingest.verify_implementation import _check_verification_text, _missing_numbers
from _fixtures import MINIMAL_PDF, fake_tex_compiler
from ui.exporter import finalize_and_export
from ui.knowledge_db import KnowledgeDB
from ui.redraft import propagate_fixes, redraft_item


class AuditRegressionTests(unittest.TestCase):
    def test_multisentence_review_marks_clean_sibling_and_partial_fix_exports(self):
        from pipeline.decisions import load_decisions
        from pipeline.review_store import ReviewStore
        from pipeline.review_tsv import review_tsv_path, write_review_tsv
        from ui.knowledge_db import KnowledgeDB

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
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
            write_review_tsv(
                tsv, [seg], "translate",
                {"p1_b1": ("needs_review", "semantic_evaluator_issue")},
                source_language="en", target_language="hu",
            )
            import csv
            with tsv.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            by_id = {row["alignment_id"]: row for row in rows}
            self.assertEqual(by_id["p1_b1:s1"]["qa_status"], "passed")
            self.assertEqual(by_id["p1_b1:s1"]["review_comment"], "")
            self.assertEqual(by_id["p1_b1:s2"]["qa_status"], "needs_review")

            store = ReviewStore(
                project, tsv_path=tsv, knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"),
            )
            store.save_proposal("p1_b1:s2", "A modell 2 réteget használ.")
            expected = "A modell 16 GB memóriát használ. A modell 2 réteget használ."
            decisions = load_decisions(project, {"review_tsv_path": str(tsv)})
            self.assertEqual(decisions["p1_b1"], expected)
            export = store.export_decisions_json()
            self.assertEqual(export["exported_segments"], 1)
            self.assertEqual(
                json.loads((project / "decisions.json").read_text(encoding="utf-8"))["p1_b1"],
                expected,
            )

    def test_revalidate_pending_filters_sentence_glossary_and_clears_status(self):
        from pipeline.review_store import ReviewStore
        from pipeline.review_tsv import review_tsv_path, write_review_tsv
        from ui.knowledge_db import KnowledgeDB

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            tsv = review_tsv_path(project)
            tsv.parent.mkdir(parents=True, exist_ok=True)
            translate_dir = project / "project" / "artifacts" / "translate"
            translate_dir.mkdir(parents=True, exist_ok=True)
            (translate_dir / "translation.json").write_text(json.dumps({
                "source_language": "en", "target_language": "hu", "glossary": {},
                "segments": [{
                    "segment_id": "p1_b1", "page": 1, "section": "Methods",
                    "source_text": "First sentence mentions bias. Second sentence is clean.",
                    "target_text": "Az első mondat elfogultságot említ. A második mondat tiszta.",
                    "glossary_hits": {"bias": "torzítás", "second": "második"},
                }],
            }, ensure_ascii=False), encoding="utf-8")
            write_review_tsv(
                tsv,
                [{
                    "segment_id": "p1_b1", "page": 1, "section": "Methods",
                    "source_text": "Second sentence is clean.",
                    "target_text": "A második mondat tiszta.",
                    "glossary_hits": {"bias": "torzítás", "second": "második"},
                }],
                "translate", {"p1_b1": ("needs_review", "numeric_mismatch")},
            )
            store = ReviewStore(
                project, tsv_path=tsv, knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"),
            )
            captured: dict[str, object] = {}

            def fake_validate(**kwargs):
                captured["glossary"] = kwargs.get("glossary")
                return {"passed": True, "issues": []}

            with patch("pipeline.review_store.validate_candidate_text", side_effect=fake_validate):
                res = store.revalidate_pending(mark_clean_resolved=True)
            self.assertEqual(res["now_clean_ids"], ["p1_b1:s1"])
            self.assertEqual(captured["glossary"], {"second": "második"})
            rows = store.read_rows()
            self.assertEqual(rows[0]["qa_status"], "passed")
            self.assertEqual(rows[0]["review_comment"], "")
            self.assertEqual(rows[0]["proposed_target_text"], "A második mondat tiszta.")

    def test_close_project_clears_active_job_and_ui_surfaces_rule_error(self):
        from ui.server import create_server

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            server = create_server(
                None, kb_dir=tmp / "kb", workspaces_dir=tmp / "workspaces",
                host="127.0.0.1", port=0,
            )
            try:
                server.active_job_id = "jobstillshown"
                server.close_workspace()
                self.assertEqual(server.active_job_id, "")
            finally:
                server.server_close()
        html = (Path(__file__).resolve().parents[2] / "ui/static/index.html").read_text(encoding="utf-8")
        self.assertIn("rule learning skipped", html)

    def test_review_tsv_joins_all_sentence_proposals_per_segment(self):
        from pipeline.decisions import load_decisions
        from pipeline.review_tsv import REVIEW_TSV_COLUMNS

        header = "\t".join(REVIEW_TSV_COLUMNS)
        rows = [
            ["p1_b1:s1", "p1_b1", "1", "Methods", "First sentence.", "Első mondat.",
             "translate", "needs_review", "semantic_evaluator_issue", "Első mondat javítva."],
            ["p1_b1:s2", "p1_b1", "1", "Methods", "Second sentence.", "Második mondat.",
             "translate", "needs_review", "semantic_evaluator_issue", "Második mondat javítva."],
            ["p2_b1:s1", "p2_b1", "2", "Methods", "Partial.", "Részleges.",
             "translate", "needs_review", "semantic_evaluator_issue", "Részleges javítás."],
            ["p2_b1:s2", "p2_b1", "2", "Methods", "Unedited.", "Szerkesztetlen.",
             "translate", "needs_review", "semantic_evaluator_issue", ""],
        ]
        with tempfile.TemporaryDirectory() as td:
            project = Path(td)
            tsv = project / "reviewed.tsv"
            tsv.write_text(
                "\n".join("\t".join(row) for row in [header.split("\t"), *rows]) + "\n",
                encoding="utf-8",
            )
            (project / "decisions.json").write_text(
                json.dumps({"p1_b1": "Első mondat. Második mondat."}),
                encoding="utf-8",
            )
            decisions = load_decisions(project, {"review_tsv_path": str(tsv)})
        self.assertEqual(
            decisions["p1_b1"],
            "Első mondat javítva. Második mondat javítva.",
        )
        self.assertNotIn("p2_b1", decisions)

    def test_review_tsv_out_of_order_sentence_rows_join_in_sentence_order(self):
        from pipeline.decisions import load_decisions
        from pipeline.review_tsv import REVIEW_TSV_COLUMNS

        header = "\t".join(REVIEW_TSV_COLUMNS)
        rows = [
            ["p1_b1:s2", "p1_b1", "1", "Methods", "Second sentence.", "Második mondat.",
             "translate", "needs_review", "semantic_evaluator_issue", "Második mondat javítva."],
            ["p1_b1:s1", "p1_b1", "1", "Methods", "First sentence.", "Első mondat.",
             "translate", "needs_review", "semantic_evaluator_issue", "Első mondat javítva."],
        ]
        with tempfile.TemporaryDirectory() as td:
            project = Path(td)
            tsv = project / "reviewed.tsv"
            tsv.write_text(
                "\n".join("\t".join(row) for row in [header.split("\t"), *rows]) + "\n",
                encoding="utf-8",
            )
            decisions = load_decisions(project, {"review_tsv_path": str(tsv)})
        self.assertEqual(
            decisions["p1_b1"],
            "Első mondat javítva. Második mondat javítva.",
        )

    def test_review_server_request_snapshots_store_across_workspace_switch(self) -> None:
        from urllib import request as urlrequest

        from ui.server import create_server

        def make_project(name: str, count: int) -> tuple[Path, Path]:
            project = tmp / name
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True, exist_ok=True)
            tsv = review_dir / "translate_human_review.tsv"
            header = (
                "alignment_id\tsource_object_ids\tpage\tsection\tsource_text\ttarget_text\t"
                "stage\tqa_status\treview_comment\tproposed_target_text"
            )
            rows = [
                header,
                *[
                    f"s{i}:s1\ts{i}\t1\t\tSource {i}\tTarget {i}\ttranslate\tneeds_review\tcheck\t"
                    for i in range(1, count + 1)
                ],
            ]
            tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
            return project, tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            proj_a, tsv_a = make_project("a", 2)
            proj_b, tsv_b = make_project("b", 1)
            server = create_server(
                proj_a,
                tsv_path=tsv_a,
                kb_dir=tmp / "kb",
                workspaces_dir=tmp / "workspaces",
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                old_store = server.store
                original_save = old_store.save_proposal
                switched = {"done": False}

                def save_and_switch(alignment_id: str, proposed: str) -> dict[str, object]:
                    result = original_save(alignment_id, proposed)
                    if not switched["done"]:
                        switched["done"] = True
                        server.switch_workspace(proj_b, tsv_b)
                    return result

                old_store.save_proposal = save_and_switch  # type: ignore[method-assign]
                req = urlrequest.Request(
                    f"{base}/api/save",
                    data=json.dumps(
                        {"alignment_id": "s1:s1", "proposed_target_text": "Javított."}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(switched["done"])
                # The in-flight request must finish against the store it started with.
                self.assertEqual(payload["stats"]["total"], 2)
                self.assertEqual(server.store.project, proj_b.resolve())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_upload_job_reports_phase_failure_detail_and_discards_stale_tsv(self) -> None:
        from types import SimpleNamespace

        from ui.job_runner import UploadJobRunner

        class FakeUuid:
            hex = "jobfixed01"

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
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
                                phase="translate",
                                issues=[{"code": "translation_provider_missing"}],
                            )
                        ],
                        results=[],
                    )

            with patch("pipeline.workspaces.uuid.uuid4", return_value=FakeUuid()), patch(
                "ui.job_runner.PhaseOrchestrator", FakeFailedOrchestrator
            ):
                job = runner.submit_upload("doc.md", b"# Title\n\nHello world.")
                deadline = time.monotonic() + 5.0
                final = runner.get_job(job["job_id"])
                while time.monotonic() < deadline and final is not None and final["status"] in {
                    "queued", "ingesting", "translating"
                }:
                    time.sleep(0.02)
                    final = runner.get_job(job["job_id"])
            self.assertIsNotNone(final)
            assert final is not None
            self.assertEqual(final["status"], "failed")
            self.assertEqual(final["stage"], "Failed at translate")
            self.assertIn("translation_provider_missing", final["error"])
            failure_log = "\n".join(final.get("logs") or [])
            self.assertIn("Saved doc.md", failure_log)
            self.assertIn("Failed at translate", failure_log)
            self.assertIn("translation_provider_missing", failure_log)
            self.assertFalse(stale_tsv.exists())

            class FakeOrchestrator:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    pass

                def run(self) -> object:
                    return SimpleNamespace(
                        passed=False,
                        failed_phase="ingest",
                        status="validation_failed",
                        records=[
                            SimpleNamespace(
                                phase="ingest",
                                issues=[{"code": "PDF_ENCRYPTED"}],
                            )
                        ],
                        results=[],
                    )

            class FakePdfUuid:
                hex = "jobfixed02"

            pdf_runner = UploadJobRunner(tmp / "pdf_workspaces", base_config={"mock_mode": True})
            with patch("pipeline.workspaces.uuid.uuid4", return_value=FakePdfUuid()), patch(
                "ui.job_runner.PhaseOrchestrator", FakeOrchestrator
            ):
                pdf_job = pdf_runner.submit_upload("doc.pdf", b"%PDF-1.4\n")
                deadline = time.monotonic() + 5.0
                pdf_final = pdf_runner.get_job(pdf_job["job_id"])
                while time.monotonic() < deadline and pdf_final is not None and pdf_final["status"] in {
                    "queued", "ingesting", "translating"
                }:
                    time.sleep(0.02)
                    pdf_final = pdf_runner.get_job(pdf_job["job_id"])
            self.assertIsNotNone(pdf_final)
            assert pdf_final is not None
            self.assertEqual(pdf_final["status"], "failed")
            self.assertEqual(pdf_final["stage"], "Failed at ingest")
            self.assertIn("PDF_ENCRYPTED", pdf_final["error"])

    def test_review_redraft_uses_rules_only_not_sentence_memory(self) -> None:
        from pipeline.review_tsv import REVIEW_TSV_COLUMNS
        from ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "translate_human_review.tsv"
            header = "\t".join(REVIEW_TSV_COLUMNS)
            row = [
                "p1_b1:s1", "p1_b1", "1", "Methods",
                "Regularization reduces variance at the cost of a small bias.",
                "A regularizáció kis elfogultsággal csökkenti a varianciát.",
                "translate", "needs_review", "false_friend", "",
            ]
            tsv.write_text(header + "\n" + "\t".join(row) + "\n", encoding="utf-8")
            kb = KnowledgeDB(kb_dir=tmp / "kb")
            kb.promote_glossary("bias", "torzítás", domain="ml")
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=kb)
            captured: dict[str, object] = {}

            def fake_translator(segment: dict[str, object], glossary: object = None) -> str:
                captured["segment"] = dict(segment)
                captured["glossary"] = dict(glossary or {})
                return "A regularizáció kis torzítás árán csökkenti a varianciát."

            redraft_item(store, "p1_b1:s1", fake_translator)
            segment = captured["segment"]
            assert isinstance(segment, dict)
            self.assertNotIn("few_shot_examples", segment)
            self.assertEqual(captured["glossary"].get("bias"), "torzítás")

    def test_review_export_decisions_sort_sentences_and_map_multi_source_ids(self) -> None:
        from pipeline.review_tsv import REVIEW_TSV_COLUMNS
        from ui.knowledge_db import KnowledgeDB
        from ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "translate_human_review.tsv"
            rows = [
                ["p1_b1:s2", "p1_b1", "1", "", "Second.", "Második.", "translate",
                 "needs_review", "check", "Második javítva."],
                ["p1_b1:s1", "p1_b1", "1", "", "First.", "Első.", "translate",
                 "needs_review", "check", "Első javítva."],
                ["p2_b1:s1", "p2_b1,p2_b2", "2", "", "Shared.", "Közös.", "translate",
                 "needs_review", "check", "Közös javítva."],
            ]
            tsv.write_text(
                "\t".join(REVIEW_TSV_COLUMNS) + "\n"
                + "\n".join("\t".join(r) for r in rows) + "\n",
                encoding="utf-8",
            )
            store = ReviewStore(
                project,
                tsv_path=tsv,
                knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"),
            )
            store.export_decisions_json()
            decisions = json.loads((project / "decisions.json").read_text(encoding="utf-8"))
            self.assertEqual(decisions["p1_b1"], "Első javítva. Második javítva.")
            self.assertEqual(decisions["p2_b1"], "Közös javítva.")
            self.assertEqual(decisions["p2_b2"], "Közös javítva.")

    def test_review_finalize_does_not_write_sentence_memory(self) -> None:
        from core.io_utils import write_json
        from pipeline.review_tsv import write_review_tsv
        from ui.knowledge_db import KnowledgeDB
        from ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            ingest_dir = project / "project" / "artifacts" / "ingest"
            translate_dir = project / "project" / "artifacts" / "translate"
            for directory in (review_dir, ingest_dir, translate_dir):
                directory.mkdir(parents=True)
            (ingest_dir / "source.md").write_text("Beta.\n", encoding="utf-8")
            write_json(translate_dir / "translation.json", {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {},
                "segments": [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "S",
                    "source_text": "Beta.",
                    "target_text": "Beta rossz.",
                    "glossary_hits": {},
                }],
            })
            tsv_path = review_dir / "translate_human_review.tsv"
            write_review_tsv(
                tsv_path,
                [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "S",
                    "source_text": "Beta.",
                    "target_text": "Beta rossz.",
                    "proposed_target_text": "Beta helyes.",
                }],
                "translate",
                {"p1_b1": ("needs_review", "polarity")},
            )
            store = ReviewStore(
                project,
                tsv_path=tsv_path,
                knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"),
            )
            result = finalize_and_export(store, )
            self.assertTrue(result["exported"])
            self.assertEqual(result["locked_examples"], 0)
            self.assertEqual(result["approved_segments"], 1)
            self.assertFalse((tmp / "kb" / "memory.jsonl").exists())

    def test_review_redraft_and_propagate_use_tracked_callable_logging(self) -> None:
        from pipeline.review_tsv import REVIEW_TSV_COLUMNS
        from ui.knowledge_db import KnowledgeDB
        from ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "translate_human_review.tsv"
            rows = [
                ["p1_b1:s1", "p1_b1", "1", "Methods", "Regularization reduces variance.",
                 "A regularizáció növeli a varianciát.", "translate", "needs_review",
                 "polarity", ""],
                ["p2_b1:s1", "p2_b1", "2", "Methods", "Regularization reduces variance greatly.",
                 "A regularizáció nagymértékben növeli a varianciát.", "translate",
                 "needs_review", "polarity", ""],
            ]
            tsv.write_text(
                "\t".join(REVIEW_TSV_COLUMNS) + "\n"
                + "\n".join("\t".join(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            store = ReviewStore(
                project,
                tsv_path=tsv,
                knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"),
            )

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

            redraft_item(store, 
                "p1_b1:s1", fake_translator,
                config={"run_id": "review-tracked", "budget_usd": 10.0},
            )
            usage = aggregate_api_usage(project, run_id="review-tracked")
            self.assertEqual(usage["provider_calls"], 1)
            self.assertEqual(usage["input_tokens"], 12)
            self.assertEqual(usage["output_tokens"], 7)
            self.assertEqual(usage["by_phase"]["review_redraft"]["calls"], 1)

            prop = propagate_fixes(store, 
                source_alignment_id="p1_b1:s1",
                translator_fn=fake_translator,
                config={"run_id": "prop-tracked", "budget_usd": 10.0},
            )
            self.assertEqual(prop["redrafted_count"], 1)
            prop_usage = aggregate_api_usage(project, run_id="prop-tracked")
            self.assertEqual(prop_usage["by_phase"]["review_redraft"]["calls"], 1)

    def test_review_server_cli_exposes_strong_and_provider_options(self) -> None:
        from pipeline.llm import build_provider_config
        from ui.server import build_parser as build_review_parser
        from ui.server import create_server

        args = build_review_parser().parse_args([
            ".", "--model", "worker-model", "--provider", "openai",
            "--base-url", "http://localhost:9000/v1", "--api-key-env", "MY_KEY",
            "--api", "responses", "--service-tier", "default", "--effort", "high",
            "--strong-model", "strong-model", "--strong-provider", "openrouter",
            "--strong-api-key-env", "STRONG_KEY", "--strong-api", "chat",
        ])
        cfg = build_provider_config(args)
        self.assertEqual(cfg["llm_model"], "worker-model")
        self.assertEqual(cfg["llm_provider"], "openai")
        self.assertEqual(cfg["llm_base_url"], "http://localhost:9000/v1")
        self.assertEqual(cfg["llm_api_key_env"], "MY_KEY")
        self.assertEqual(cfg["llm_api"], "responses")
        self.assertEqual(cfg["llm_service_tier"], "default")
        self.assertEqual(cfg["llm_effort"], "high")
        self.assertEqual(cfg["llm_strong_model"], "strong-model")
        self.assertEqual(cfg["llm_strong_provider"], "openrouter")
        self.assertEqual(cfg["llm_strong_base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(cfg["llm_strong_api_key_env"], "STRONG_KEY")
        self.assertEqual(cfg["llm_strong_api"], "chat")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            server = create_server(
                tmp / "proj",
                kb_dir=tmp / "kb",
                pipeline_config=cfg,
                host="127.0.0.1",
                port=0,
            )
            try:
                self.assertEqual(server.pipeline_config["kb_dir"], str(tmp / "kb"))
                self.assertEqual(server.pipeline_config["llm_strong_model"], "strong-model")
                self.assertEqual(server.pipeline_config["llm_api_key_env"], "MY_KEY")
                self.assertEqual(server.job_runner._base_config["llm_strong_model"], "strong-model")
            finally:
                server.server_close()

    def test_promote_auto_resolves_clean_pending_row_for_finalize_export(self):
        from core.io_utils import write_json
        from pipeline.review_tsv import write_review_tsv
        from ui.knowledge_db import KnowledgeDB
        from ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            ingest_dir = project / "project" / "artifacts" / "ingest"
            translate_dir = project / "project" / "artifacts" / "translate"
            for d in (review_dir, ingest_dir, translate_dir):
                d.mkdir(parents=True)
            (ingest_dir / "source.md").write_text("The learning rate is 0.01.\n", encoding="utf-8")
            seg = {
                "segment_id": "p1_b1", "page": 1, "section": "S",
                "source_text": "The learning rate is 0.01.",
                "target_text": "A tanulási sebesség 0,01.",
                "glossary_hits": {},
            }
            write_json(translate_dir / "translation.json", {
                "source_language": "en", "target_language": "hu", "glossary": {}, "segments": [seg],
            })
            tsv = review_dir / "translate_human_review.tsv"
            write_review_tsv(tsv, [seg], "translate", {"p1_b1": ("needs_review", "TERM_GLOSSARY_MISS")})

            kb = KnowledgeDB(kb_dir=tmp / "kb")
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=kb)
            kb.promote_variant("learning rate", "tanulási sebesség", domain="ml")
            reval = store.revalidate_pending(mark_clean_resolved=True)
            self.assertEqual(reval["now_clean_ids"], ["p1_b1:s1"])

            exp = finalize_and_export(store, pipeline_config={"mock_mode": True})
            self.assertTrue(exp["exported"])
            self.assertTrue((project / "results" / "summary.json").is_file())
            self.assertTrue((project / "results" / "summary.md").is_file())
            self.assertIn("summary.json", {f["name"] for f in exp["files"]})

    def test_mock_studio_upload_ignores_placeholder_translation_fidelity_issues(self):
        import threading

        from ui.server import create_server

        source = (
            "# Draft\n\n"
            "See Fig. 1 and equation (9). Non-linear units are not zero.\n"
        ).encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            project.mkdir()
            server = create_server(
                project,
                kb_dir=tmp / "kb",
                workspaces_dir=tmp / "workspaces",
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                import base64
                from urllib import request as urlrequest

                req = urlrequest.Request(
                    f"{base}/api/upload",
                    data=json.dumps({
                        "filename": "draft.md",
                        "content_base64": base64.b64encode(source).decode("ascii"),
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    job = json.loads(resp.read().decode("utf-8"))
                deadline = time.monotonic() + 10.0
                final = job
                while time.monotonic() < deadline:
                    with urlrequest.urlopen(f"{base}/api/job/{job['job_id']}") as resp:
                        final = json.loads(resp.read().decode("utf-8"))
                    if final["status"] in {"ready_for_review", "failed"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(final["status"], "ready_for_review", final)
                self.assertTrue(Path(final["tsv_path"]).is_file())
                logs = "\n".join(final.get("logs") or [])
                self.assertIn("ingest: starting", logs)
                self.assertIn("Reading digital MD document", logs)
                self.assertIn("ingest: passed", logs)
                self.assertIn("translate: starting", logs)
                self.assertIn("translate: Loading source segments", logs)
                self.assertIn("Ready for review", logs)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_review_server_idle_startup_has_no_default_tsv(self):
        import threading
        from urllib.request import urlopen

        from ui.server import create_server

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            srv = create_server(
                project=None,
                kb_dir=tmp_path / "kb",
                workspaces_dir=tmp_path / "workspaces",
                port=0,
            )
            self.assertIsNone(srv.store.project)
            self.assertIsNone(srv.store.tsv_path)
            self.assertFalse((tmp_path / "workspaces" / "default").exists())
            thread = threading.Thread(target=lambda s=srv: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}/api/queue"
                with urlopen(url, timeout=5) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(payload["workspace_loaded"])
                self.assertEqual(payload["tsv_path"], "")
                self.assertEqual(payload["items"], [])
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_promote_does_not_auto_resolve_semantic_failures(self) -> None:
        from pipeline.review_tsv import write_review_tsv
        from ui.knowledge_db import KnowledgeDB
        from ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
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
            write_review_tsv(
                tsv,
                [seg],
                "translate",
                {"p1_b1": ("needs_review", "semantic_evaluator_issue")},
            )
            kb = KnowledgeDB(kb_dir=tmp / "kb")
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=kb)
            kb.promote_glossary("variance", "variancia", domain="ml")
            reval = store.revalidate_pending(mark_clean_resolved=True)
            self.assertEqual(reval["now_clean_ids"], [])
            self.assertEqual(reval["still_failing_count"], 1)
            rows = store.read_rows()
            self.assertEqual(rows[0]["proposed_target_text"], "")

    def test_review_download_json_has_utf8_mime_and_security_headers(self) -> None:
        import threading
        from urllib.request import urlopen

        from ui.server import create_server

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            (project / "results").mkdir(parents=True)
            (project / "results" / "summary.json").write_text('{"ok": true}', encoding="utf-8")
            srv = create_server(project, kb_dir=tmp / "kb", port=0)
            thread = threading.Thread(target=lambda s=srv: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}/api/download/summary.json"
                with urlopen(url, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Content-Type"), "application/json; charset=utf-8")
                    self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                    self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
                    self.assertEqual(resp.read(), b'{"ok": true}')
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_finalize_digital_export_blocks_deterministic_qa_regression(self):
        from core.io_utils import write_json
        from pipeline.knowledge_home import KnowledgeStore, resolve_knowledge_db_path
        from pipeline.review_tsv import write_review_tsv
        from ui.knowledge_db import KnowledgeDB
        from ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            p3_dir = project / "project" / "artifacts" / "ingest"
            p6_dir = project / "project" / "artifacts" / "translate"
            for directory in (review_dir, p3_dir, p6_dir):
                directory.mkdir(parents=True)
            (p3_dir / "source.md").write_text("The model uses 16 GB of memory.\n", encoding="utf-8")
            write_json(p6_dir / "translation.json", {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {},
                "segments": [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "The model uses 16 GB of memory.",
                    "target_text": "A modell 32 GB memóriát használ.",
                    "glossary_hits": {},
                }],
            })
            tsv_path = review_dir / "translate_human_review.tsv"
            write_review_tsv(
                tsv_path,
                [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "The model uses 16 GB of memory.",
                    "target_text": "A modell 32 GB memóriát használ.",
                    "proposed_target_text": "A modell 32 GB memóriát használ.",
                    "glossary_hits": {},
                }],
                "translate",
                {"p1_b1": ("needs_review", "numeric_mismatch")},
            )
            kb_dir = tmp / "kb"
            store = ReviewStore(
                project,
                tsv_path=tsv_path,
                knowledge_db=KnowledgeDB(kb_dir=kb_dir),
            )
            with self.assertRaises(ValueError) as ctx:
                finalize_and_export(store, )
            message = str(ctx.exception)
            self.assertIn("deterministic QA", message)
            self.assertIn("p1_b1", message)
            self.assertIn("numeric_mismatch", message)
            self.assertFalse((project / "results" / "target.docx").exists())
            self.assertFalse((project / "results").exists())
            store_db = resolve_knowledge_db_path({"kb_dir": str(kb_dir)})
            self.assertEqual(KnowledgeStore(store_db).stats()["by_tier"]["tier_1_human"], 0)

    def test_review_server_rejects_invalid_utf8_and_bad_integer_params(self):
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen

        from ui.server import create_server

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            srv = create_server(
                project=None,
                kb_dir=tmp / "kb",
                workspaces_dir=tmp / "workspaces",
                translator_fn=lambda *_a, **_k: "Fordítás",
                port=0,
            )
            thread = threading.Thread(target=lambda s=srv: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{srv.server_port}"

            def post_expect_400(path: str, data: bytes) -> dict[str, object]:
                req = Request(
                    f"{base}{path}",
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    urlopen(req, timeout=5)
                except HTTPError as exc:
                    try:
                        self.assertEqual(exc.code, 400)
                        return json.loads(exc.read().decode("utf-8"))
                    finally:
                        exc.close()
                self.fail(f"Expected HTTP 400 for {path}")

            try:
                utf8_err = post_expect_400("/api/save", b"\xff\xfe")
                self.assertIn("UTF-8", str(utf8_err.get("error") or ""))

                propagate_err = post_expect_400(
                    "/api/propagate",
                    json.dumps({"alignment_id": "x", "max_items": ["bad"]}).encode("utf-8"),
                )
                self.assertIn("max_items", str(propagate_err.get("error") or ""))
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_export_decisions_json_removes_cleared_proposals(self) -> None:
        from pipeline.review_tsv import write_review_tsv
        from ui.knowledge_db import KnowledgeDB
        from ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)
            tsv = review_dir / "translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{"segment_id": "p1_b1", "page": 1, "section": "S", "source_text": "Src.", "target_text": "Draft."}],
                "translate",
                {"p1_b1": ("needs_review", "check")},
            )
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"))
            store.save_proposal("p1_b1:s1", "Javított.")
            store.export_decisions_json()
            self.assertEqual(read_json(project / "decisions.json").get("p1_b1"), "Javított.")

            store.save_proposal("p1_b1:s1", "")
            store.export_decisions_json()
            self.assertNotIn("p1_b1", read_json(project / "decisions.json"))

    def test_finalize_digital_export_uses_translation_glossary(self) -> None:
        from core.io_utils import write_json
        from pipeline.review_tsv import write_review_tsv
        from ui.knowledge_db import KnowledgeDB
        from ui.store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            p3_dir = project / "project" / "artifacts" / "ingest"
            p6_dir = project / "project" / "artifacts" / "translate"
            for directory in (review_dir, p3_dir, p6_dir):
                directory.mkdir(parents=True)
            source = "The learning rate is 0.01."
            target = "A sebesség 0,01."
            (p3_dir / "source.md").write_text(source + "\n", encoding="utf-8")
            write_json(p6_dir / "translation.json", {
                "source_language": "en",
                "target_language": "hu",
                "glossary": {"learning rate": "tanulási sebesség"},
                "segments": [{
                    "segment_id": "p1_b1", "page": 1, "section": "S",
                    "source_text": source, "target_text": target, "glossary_hits": {},
                }],
            })
            tsv = review_dir / "translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{
                    "segment_id": "p1_b1", "page": 1, "section": "S",
                    "source_text": source, "target_text": target,
                    "proposed_target_text": target, "glossary_hits": {},
                }],
                "translate",
                {"p1_b1": ("needs_review", "TERM_GLOSSARY_MISS")},
            )
            store = ReviewStore(project, tsv_path=tsv, knowledge_db=KnowledgeDB(kb_dir=tmp / "kb"))
            with self.assertRaises(ValueError) as ctx:
                finalize_and_export(store, 
                    pipeline_config={"glossary": {"learning rate": "tanulási sebesség"}},
                )
            self.assertIn("glossary_term_missing", str(ctx.exception))
            self.assertFalse((project / "results").exists())

    def test_ingest_and_vector_crop_handle_nonzero_page_origin(self) -> None:
        from core.layout_render import crop_vector_pdf, pdf_text_lines_with_text, pdf_vector_rules
        from ingest.extract_ingest import ingest_pdf
        from ingest.extract_native import extract_native

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf = root / "cropped.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=600, height=800)
            page.set_cropbox(pymupdf.Rect(100, 150, 500, 700))
            page.insert_text((140, 210), "Fraction x + y = 1")
            page.draw_line(pymupdf.Point(140, 215), pymupdf.Point(210, 215))
            doc.save(str(pdf))
            doc.close()

            project = root / "proj"
            out_dir = root / "p1_out"
            out_dir.mkdir(parents=True)
            ingest_res = ingest_pdf(project, out_dir, pdf, {})
            extract_res = extract_native(project, out_dir, {}, p1_dir=out_dir)
            res = {
                "passed": bool(ingest_res.get("passed") and extract_res.get("passed")),
                "ingest": ingest_res, "extract": extract_res, "doc": extract_res.get("doc", {}),
            }
            self.assertTrue(res["passed"], res)

            page_doc = res["doc"]["pages"][0]
            self.assertEqual(page_doc["width"], 400.0)
            self.assertEqual(page_doc["height"], 550.0)
            block = page_doc["blocks"][0]
            self.assertGreaterEqual(block["bbox"][0], 0.0)
            self.assertLessEqual(block["bbox"][2], 400.0)
            self.assertTrue(block["has_math"])
            self.assertEqual(block["horizontal_rule_count"], 1)

            lines = pdf_text_lines_with_text(pdf, 1)
            self.assertEqual(len(lines), 1)
            self.assertGreaterEqual(lines[0][0][0], 0.0)
            self.assertEqual(len(pdf_vector_rules(pdf, 1)), 1)

            vec_out = root / "eq_vec.pdf"
            self.assertTrue(crop_vector_pdf(pdf, 1, block["bbox"], vec_out))
            with pymupdf.open(str(vec_out)) as clipped:
                self.assertIn("Fraction", clipped[0].get_text())

    def test_cli_headless_propagate_forwards_fixes_and_auto_applies_clean(self) -> None:
        from pipeline.cli import main as cli_main
        from pipeline.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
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
            write_review_tsv(
                tsv,
                segments,
                "translate",
                {"p1_b1": ("needs_review", "false_friend"), "p2_b1": ("needs_review", "false_friend")},
            )
            (p6_dir / "translation.json").write_text(
                json.dumps({"source_language": "en", "target_language": "hu", "glossary": {}, "segments": segments}),
                encoding="utf-8",
            )

            with patch(
                "pipeline.cli.build_provider_callables",
                return_value={"translator": lambda seg, g=None: "Az L2 regularizáció kis torzítással csökkenti a varianciát."},
            ):
                rc = cli_main([
                    "propagate", str(project),
                    "--kb-dir", str(tmp / "kb"),
                    "--model", "fake-model",
                    "--propagate-from", "p1_b1:s1",
                    "--propagate-term", "bias",
                    "--auto-apply-clean",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            updated_tsv = tsv.read_text(encoding="utf-8")
            self.assertIn("Az L2 regularizáció kis torzítással csökkenti a varianciát.", updated_tsv)

    def test_cli_headless_promote_adds_rules_and_revalidates_workspace(self) -> None:
        from pipeline.cli import main as cli_main
        from quality import TerminologyKnowledgeBase
        from pipeline.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kb_dir = tmp / "kb"
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)

            tsv = review_dir / "translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "The learning rate is 0.01.",
                    "target_text": "A tanulási sebesség 0,01.",
                }],
                "translate",
                {"p1_b1": ("needs_review", "TERM_GLOSSARY_MISS")},
            )

            rc1 = cli_main([
                "promote", str(project),
                "--kb-dir", str(kb_dir),
                "--promote-kind", "variant",
                "--source-term", "learning rate",
                "--target-term", "tanulási sebesség",
                "--domain", "ml",
                "--revalidate",
                "--json",
            ])
            self.assertEqual(rc1, 0)
            self.assertIn("A tanulási sebesség 0,01.", tsv.read_text(encoding="utf-8").splitlines()[1].split("\t")[-1])

            rc2 = cli_main([
                "promote", str(project),
                "--kb-dir", str(kb_dir),
                "--promote-kind", "false_friend",
                "--source-term", "bias",
                "--forbidden-term", "elfogultság",
                "--target-term", "torzítás",
                "--context-keywords", "variance,estimator",
                "--domain", "ml",
                "--json",
            ])
            self.assertEqual(rc2, 0)
            kb = TerminologyKnowledgeBase.from_directory(kb_dir / "terminology")
            self.assertTrue(
                any(ff.source_term == "bias" and ff.forbidden_hu == "elfogultság" and ff.preferred_hu == "torzítás"
                    for ff in kb.false_friends)
            )

    def test_cli_headless_redraft_uses_kb_and_auto_applies_clean(self) -> None:
        from pipeline.cli import main as cli_main
        from pipeline.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)

            tsv = review_dir / "translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "The model uses 16 GB of memory.",
                    "target_text": "A modell 32 GB memóriát használ.",
                }],
                "translate",
                {"p1_b1": ("needs_review", "numeric_mismatch")},
            )

            with patch(
                "pipeline.cli.build_provider_callables",
                return_value={"translator": lambda seg, g=None: "A modell 16 GB memóriát használ."},
            ):
                rc = cli_main([
                    "redraft", str(project),
                    "--kb-dir", str(tmp / "kb"),
                    "--model", "fake-model",
                    "--redraft-id", "p1_b1:s1",
                    "--auto-apply-clean",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            saved_line = tsv.read_text(encoding="utf-8").splitlines()[1]
            self.assertTrue(saved_line.endswith("\tA modell 16 GB memóriát használ."))
            cand_path = review_dir / "translate_candidates.json"
            self.assertTrue(cand_path.is_file())
            cands = json.loads(cand_path.read_text(encoding="utf-8"))
            self.assertEqual(cands["p1_b1:s1"][0]["label"], "Live Redraft (KB)")

    def test_cli_headless_queue_and_show_inspect_tsv_and_candidates(self) -> None:
        import contextlib
        from pipeline.cli import main as cli_main
        from pipeline.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "proj"
            review_dir = project / "project" / "review"
            review_dir.mkdir(parents=True)

            tsv = review_dir / "translate_human_review.tsv"
            write_review_tsv(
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
                json.dumps({"p1_b1:s1": [{"label": "Strong Model", "text": "A modell 16 GB memóriát használ."}]}),
                encoding="utf-8",
            )

            buf_q = io.StringIO()
            with contextlib.redirect_stdout(buf_q):
                rc_q = cli_main(["queue", str(project), "--kb-dir", str(tmp / "kb"), "--status", "pending", "--json"])
            self.assertEqual(rc_q, 0)
            q_payload = json.loads(buf_q.getvalue())
            self.assertEqual(q_payload["total"], 2)
            self.assertEqual(q_payload["pending"], 1)
            self.assertEqual(q_payload["filtered_count"], 1)
            self.assertEqual(q_payload["items"][0]["alignment_id"], "p1_b1:s1")

            buf_s = io.StringIO()
            with contextlib.redirect_stdout(buf_s):
                rc_s = cli_main(["show", str(project), "--kb-dir", str(tmp / "kb"), "--alignment-id", "p1_b1:s1", "--json"])
            self.assertEqual(rc_s, 0)
            item_payload = json.loads(buf_s.getvalue())
            self.assertEqual(item_payload["alignment_id"], "p1_b1:s1")
            self.assertEqual(len(item_payload["candidates"]), 2)

    def test_cli_end_to_end_headless_docx_review_and_export_lifecycle(self) -> None:
        import contextlib
        import zipfile
        from pipeline.cli import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kb_dir = tmp / "kb"
            workspaces = tmp / "workspaces"
            docx_path = tmp / "ws_docx.docx"
            doc_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://openxmlformats.org">'
                '<w:body><w:p><w:r><w:t>The model uses 16 GB of memory.</w:t></w:r></w:p></w:body></w:document>'
            )
            with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("word/document.xml", doc_xml)

            buf_run = io.StringIO()
            with patch(
                "pipeline.cli.build_provider_callables",
                return_value={"translator": lambda seg, g=None: "A modell 32 GB memóriát használ."},
            ):
                with contextlib.redirect_stdout(buf_run):
                    rc_run = cli_main([
                        "run", str(docx_path),
                        "--workspaces-dir", str(workspaces),
                        "--kb-dir", str(kb_dir), "--model", "fake-model", "--json",
                    ])
            self.assertEqual(rc_run, 1)
            project = Path(json.loads(buf_run.getvalue().strip().splitlines()[-1])["project"])
            self.assertEqual(project.parent, workspaces.resolve())
            self.assertTrue((project / "uploads" / "ws_docx.docx").is_file())

            self.assertEqual(
                cli_main([
                    "validate", str(project), "--kb-dir", str(kb_dir),
                    "--alignment-id", "p1_b1:s1", "--draft-text", "A modell 32 GB memóriát használ.",
                ]),
                1,
            )
            self.assertEqual(
                cli_main([
                    "validate", str(project), "--kb-dir", str(kb_dir),
                    "--alignment-id", "p1_b1:s1", "--draft-text", "A modell 16 GB memóriát használ.",
                ]),
                0,
            )

            self.assertEqual(
                cli_main([
                    "save", str(project), "--kb-dir", str(kb_dir), "--mock-mode",
                    "--alignment-id", "p1_b1:s1", "--proposal", "A modell 16 GB memóriát használ.",
                ]),
                0,
            )
            buf_kb = io.StringIO()
            with contextlib.redirect_stdout(buf_kb):
                self.assertEqual(cli_main(["kb-stats", str(project), "--kb-dir", str(kb_dir), "--json"]), 0)
            self.assertNotIn("memory_examples", json.loads(buf_kb.getvalue())["counts"])

            self.assertEqual(cli_main(["export-decisions", str(project), "--kb-dir", str(kb_dir)]), 0)
            self.assertTrue((project / "decisions.json").is_file())

            self.assertEqual(cli_main(["export", str(project), "--kb-dir", str(kb_dir), "--mock-mode"]), 0)
            self.assertTrue((project / "results" / "target.docx").is_file())
            self.assertTrue((project / "results" / "target.md").is_file())

    def test_cli_export_passes_pdf_mode_and_archived_source_pdf_for_pdf_workspace(self) -> None:
        from pipeline.cli import main as cli_main
        from pipeline.review_tsv import write_review_tsv

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            project = tmp / "ws_pdf"
            p1_dir = project / "project" / "artifacts" / "ingest"
            p5_dir = p1_dir
            review_dir = project / "project" / "review"
            for d in (p1_dir, review_dir):
                d.mkdir(parents=True)

            archived_pdf = p1_dir / "source.pdf"
            archived_pdf.write_bytes(MINIMAL_PDF)
            (p5_dir / "source_lock.json").write_text("{}", encoding="utf-8")
            tsv = review_dir / "translate_human_review.tsv"
            write_review_tsv(
                tsv,
                [{
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "Methods",
                    "source_text": "Original value 42.",
                    "target_text": "Eredeti érték 42.",
                    "proposed_target_text": "Eredeti érték 42.",
                }],
                "translate",
                {"p1_b1": ("passed", "")},
            )

            captured_cfg: dict[str, object] = {}

            def fake_finalize(store, *, pipeline_config=None):
                captured_cfg.update(pipeline_config or {})
                return {
                    "exported": True, "mode": "full_pipeline",
                    "results_dir": str(project / "results"), "locked_examples": 1, "files": [],
                }

            with patch("pipeline.cli.finalize_and_export", fake_finalize):
                rc = cli_main([
                    "export", str(project),
                    "--kb-dir", str(tmp / "kb"),
                    "--pdf-mode", "required",
                    "--mock-mode",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(captured_cfg.get("pdf_mode"), "required")
            self.assertEqual(captured_cfg.get("source_pdf"), str(archived_pdf.resolve()))

    def test_cli_headless_md_txt_docx_mock_run_exports_and_export_only(self) -> None:
        import contextlib
        import zipfile
        from pipeline.cli import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            samples = tmp / "samples"
            samples.mkdir()
            workspaces = tmp / "workspaces"
            md = samples / "notes_md.md"
            md.write_text("# Notes\n\nRegularization reduces variance.\n", encoding="utf-8")
            txt = samples / "notes_txt.txt"
            txt.write_text("The model uses 16 GB of memory.\n", encoding="utf-8")
            docx = samples / "notes_docx.docx"
            doc_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://openxmlformats.org"><w:body>'
                '<w:p><w:r><w:t>Dropout reduces overfitting.</w:t></w:r></w:p>'
                '</w:body></w:document>'
            )
            with zipfile.ZipFile(docx, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("word/document.xml", doc_xml)
            kb = tmp / "kb"
            for source in (md, txt, docx):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main([
                        "run", str(source),
                        "--workspaces-dir", str(workspaces),
                        "--kb-dir", str(kb), "--mock-mode", "--json",
                    ])
                self.assertEqual(rc, 0, source)
                project = Path(json.loads(buf.getvalue().strip().splitlines()[-1])["project"])
                self.assertEqual(project.parent, workspaces.resolve())
                self.assertFalse(source.with_suffix("").exists())
                self.assertTrue((project / "uploads" / source.name).is_file())
                for name in ("target.md", "source.md", "target.docx", "final_approved.tsv"):
                    self.assertTrue((project / "results" / name).is_file(), (source, name))
