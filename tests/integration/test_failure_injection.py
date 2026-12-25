import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import pymupdf

from core.tex_compiler import compile_tex_to_pdf
from pipeline.gates import GateManifest
from core.io_utils import write_json
from pipeline.orchestrator import PhaseOrchestrator
from pipeline.review_tsv import REVIEW_TSV_COLUMNS, segment_statuses
from _fixtures import MINIMAL_PDF, fake_tex_compiler

ROOT = Path(__file__).resolve().parents[2]


REGIONS = [{"id": "p1_b1", "kind": "paragraph", "text": "Original value 42", "bbox": [36, 36, 500, 100]}]


def pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def write_encrypted_pdf(path: Path, password: str, text: str = "Secret 7") -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path), encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw=password)
    doc.close()


class PipelineCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.project = self.tmp / "proj"
        self.project.mkdir()
        self.pdf = self.tmp / "sample.pdf"
        self.pdf.write_bytes(MINIMAL_PDF)

    def base_config(self, **overrides):
        cfg = {
            "source_pdf": str(self.pdf),
            "pdf_mode": "not_requested",
            "mock_mode": True,
            "tex_compiler": fake_tex_compiler,
            "vision_caller": lambda p: {"regions": [dict(r) for r in REGIONS]},
        }
        cfg.update(overrides)
        return cfg

    def gate_entry(self, phase: str):
        data = json.loads((self.project / "project/logs/gate_manifest.json").read_text(encoding="utf-8"))
        return data["phases"].get(phase, {})


class ConditionalPdfTests(PipelineCase):
    def run_without_target_engine(self, mode):
        # Isolate source reconstruction so the actual target engine lookup still runs.
        def compile_source(*args, **kwargs):
            kwargs["compiler"] = fake_tex_compiler
            return compile_tex_to_pdf(*args, **kwargs)

        cfg = self.base_config(pdf_mode=mode, target_pdf_engine="definitely-missing-tex-engine", tex_compiler=None)
        with patch("ingest.reconstruct_implementation.compile_tex_to_pdf", compile_source):
            return PhaseOrchestrator(self.project, config=cfg).run()

    def test_required_pdf_without_engine_fails_closed(self):
        res = self.run_without_target_engine("required")
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.failed_phase, "export")
        entry = self.gate_entry("export")
        self.assertFalse(entry["passed"])
        codes = {i["code"] for i in entry["validator"]["issues"]}
        self.assertIn("required_pdf_not_published", codes)
        self.assertFalse((self.project / "results").exists())

    def test_optional_pdf_without_engine_is_not_feasible(self):
        res = self.run_without_target_engine("optional")
        self.assertEqual(res.status, "complete", res.to_dict())
        doc = json.loads((self.project / "project/artifacts/export/target_document.json").read_text())
        self.assertEqual(doc["pdf_status"], "not_feasible")
        summary = json.loads((self.project / "results/summary.json").read_text())
        self.assertEqual(summary["pdf_status"], "not_feasible")
        self.assertNotIn("target.pdf", summary["deliverables"])

    def test_required_pdf_with_invalid_compiler_output_fails_closed(self):
        cfg = self.base_config(pdf_mode="required", target_pdf_compiler=lambda tex_path: b"not a pdf")
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "export")
        entry = self.gate_entry("export")
        self.assertFalse(entry["passed"])
        self.assertFalse((self.project / "results").exists())

    def test_required_pdf_compiles_unicode_text(self):
        (self.project / "decisions.json").write_text(json.dumps({"p1_b1": "Emberi felülbírálat 42 őű"}), encoding="utf-8")
        cfg = self.base_config(pdf_mode="required")
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        summary = json.loads((self.project / "results/summary.json").read_text())
        self.assertEqual(summary["pdf_status"], "published")
        self.assertTrue((self.project / "results/target.pdf").is_file())


class FinalizeAndGateTests(PipelineCase):
    def test_exception_records_failed_gate_and_redacts_secrets(self):
        class BoomPhase:
            phase = "ingest"

            def run(self, request):
                raise RuntimeError("exploded with supersecret")

        res = PhaseOrchestrator(
            self.project,
            phases={"ingest": BoomPhase()},
            config={"api_key": "supersecret"},
        ).run()
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "ingest")
        self.assertEqual(res.exit_code, 1)
        gates = GateManifest.load(self.project / "project/logs/gate_manifest.json")
        self.assertFalse(gates.phase_passed("ingest"))
        text = (self.project / "project/logs/gate_manifest.json").read_text(encoding="utf-8")
        self.assertNotIn("supersecret", text)

    def test_finalize_verifies_all_upstream_gates_not_just_p13(self):
        cfg = self.base_config()
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        gate_path = self.project / "project/logs/gate_manifest.json"
        data = json.loads(gate_path.read_text(encoding="utf-8"))
        data["phases"]["ingest"] = {"status": "failed", "passed": False,
                                               "validator": {"status": "failed", "passed": False},
                                               "qa": {"status": "failed", "passed": False}}
        gate_path.write_text(json.dumps(data), encoding="utf-8")
        from pipeline.publication import publish_project
        result = publish_project(self.project, {**cfg, "gate_path": str(gate_path), "run_id": "manual-check"})
        self.assertFalse(result["passed"])
        codes = {i.get("code") for i in result.get("validator", {}).get("issues", [])}
        self.assertIn("upstream_gates_not_verified", codes)

    def test_finalize_summary_contains_stats_timings_and_gates(self):
        cfg = self.base_config()
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        summary = json.loads((self.project / "results/summary.json").read_text())
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["gates"]["verified"])
        self.assertEqual(summary["stats"]["page_count"], 1)
        self.assertEqual(summary["stats"]["object_count"], 1)
        self.assertIn("translate", summary["phase_timings"])
        md = (self.project / "results/summary.md").read_text()
        self.assertIn("PDF status", md)
        self.assertIn("Phase Timings", md)


class AtomicCommitAndResumeTests(PipelineCase):
    def test_atomic_rollback_preserves_previous_committed_output(self):
        cfg = self.base_config()
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        committed = self.project / "project/artifacts/translate/translation.json"
        before_bytes = committed.read_bytes()
        before_manifest = (self.project / "project/artifacts/translate/manifest.json").read_bytes()
        bad_cfg = self.base_config(translator=lambda seg, g: "Corrupted value 99")
        bad = PhaseOrchestrator(self.project, config=bad_cfg).run()
        self.assertEqual(bad.status, "validation_failed")
        self.assertEqual(bad.failed_phase, "translate")
        self.assertEqual(committed.read_bytes(), before_bytes)
        self.assertEqual((self.project / "project/artifacts/translate/manifest.json").read_bytes(), before_manifest)
        self.assertFalse(self.gate_entry("translate")["passed"])
        self.assertFalse((self.project / "_staging").exists())

    def test_decisions_change_invalidates_resume_downstream(self):
        (self.project / "decisions.json").write_text(json.dumps({"p1_b1": "Elso valtozat 42"}), encoding="utf-8")
        cfg = self.base_config()
        self.assertEqual(PhaseOrchestrator(self.project, config=cfg).run().status, "complete")
        skipped = PhaseOrchestrator(self.project, config=cfg, resume=True).run()
        self.assertTrue(all(r.skipped for r in skipped.records))
        (self.project / "decisions.json").write_text(json.dumps({"p1_b1": "Masodik valtozat 42"}), encoding="utf-8")
        rerun = PhaseOrchestrator(self.project, config=cfg, resume=True).run()
        self.assertEqual(rerun.status, "complete", rerun.to_dict())
        by_phase = {r.phase: r.skipped for r in rerun.records}
        self.assertTrue(by_phase["ingest"])
        for phase in ("translate", "export"):
            self.assertFalse(by_phase[phase], phase)
        self.assertIn("Masodik valtozat 42", (self.project / "results/target.md").read_text(encoding="utf-8"))

    def test_glossary_change_invalidates_translation_phases_resume(self):
        cfg = self.base_config()
        self.assertEqual(PhaseOrchestrator(self.project, config=cfg).run().status, "complete")
        cfg2 = self.base_config(glossary={"term": "kifejezes"})
        rerun = PhaseOrchestrator(self.project, config=cfg2, resume=True).run()
        self.assertEqual(rerun.status, "complete", rerun.to_dict())
        by_phase = {r.phase: r.skipped for r in rerun.records}
        self.assertTrue(by_phase["ingest"])
        self.assertFalse(by_phase["translate"])
        self.assertFalse(by_phase["export"])


class ExtractionAndPageGateTests(PipelineCase):
    def test_corrupt_pdf_fails_closed_at_ingest(self):
        bad = self.tmp / "bad.pdf"
        bad.write_bytes(b"this is definitely not a pdf")
        res = PhaseOrchestrator(self.project, config={"source_pdf": str(bad)}).run()
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "ingest")
        self.assertFalse((self.project / "project/artifacts/ingest").exists())
        entry = self.gate_entry("ingest")
        self.assertIn("unreadable_pdf", {i["code"] for i in entry["validator"]["issues"]})

    def test_encrypted_pdf_requires_password_via_pdf_access(self):
        enc = self.tmp / "encrypted.pdf"
        write_encrypted_pdf(enc, "pw")
        no_pw = PhaseOrchestrator(self.project, required_phases=["ingest"],
                                  config={"source_pdf": str(enc)}).run()
        self.assertEqual(no_pw.status, "validation_failed")
        self.assertIn("password_required", {i["code"] for i in self.gate_entry("ingest")["validator"]["issues"]})
        with_pw = PhaseOrchestrator(
            self.project, required_phases=["ingest"],
            config={"source_pdf": str(enc), "pdf_password": "pw", "mock_mode": True,
                    "strict_source_lock": False},
        ).run()
        self.assertEqual(with_pw.status, "partial_complete", with_pw.to_dict())

    def test_ingest_fails_closed_on_unreadable_source(self):
        p1_dir = self.project / "project/artifacts/ingest"
        p1_dir.mkdir(parents=True)
        write_json(p1_dir / "inventory.json", {
            "schema_version": 1, "source_sha256": "0" * 64, "size_bytes": 9,
            "page_count": 1, "pages": [{"page": 1, "width": 595.0, "height": 842.0}],
        })
        (p1_dir / "source.pdf").write_bytes(b"not a pdf")
        from ingest.extract_native import extract_native
        staging = self.tmp / "staging"
        staging.mkdir()
        res = extract_native(self.project, staging, {})
        self.assertFalse(res.get("passed"))
        self.assertEqual(res.get("error"), "unreadable_pdf")
        self.assertFalse((staging / "extracted.json").exists())

    def test_page_reports_written_and_failed_page_blocks_phase(self):
        cfg = self.base_config()
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        for phase in ("ingest", "translate", "export"):
            pages_dir = self.project / "project/artifacts" / phase / "pages"
            self.assertTrue((pages_dir / "page_001.json").is_file(), phase)
            self.assertTrue((pages_dir / "page_gate.json").is_file(), phase)
            page_report = json.loads((pages_dir / "page_001.json").read_text())
            self.assertTrue(page_report["passed"])
            self.assertEqual(page_report["page"], 1)
        bad_project = self.tmp / "proj_bad_page"
        bad_project.mkdir()
        bad_cfg = self.base_config(vision_caller=lambda p: {
            "regions": [{"id": "p1_b1", "kind": "paragraph", "text": "Value 42", "bbox": [36, 36, 900, 100]}]
        })
        bad = PhaseOrchestrator(bad_project, config=bad_cfg).run()
        self.assertEqual(bad.status, "validation_failed")
        self.assertEqual(bad.failed_phase, "ingest")
        data = json.loads((bad_project / "project/logs/gate_manifest.json").read_text())
        codes = {i["code"] for i in data["phases"]["ingest"]["validator"]["issues"]}
        self.assertIn("page_validator_failed", codes)


class TranslationSchemaAndVerificationTests(PipelineCase):
    def test_review_tsv_columns_and_qa_status_after_qa(self):
        (self.project / "decisions.json").write_text(json.dumps({"p1_b1": "Emberi 42"}), encoding="utf-8")
        res = PhaseOrchestrator(self.project, config=self.base_config()).run()
        self.assertEqual(res.status, "complete", res.to_dict())
        for rel, stage in (("translate/review.tsv", "translate"), ("translate/final_approved.tsv", "translate")):
            text = (self.project / "project/artifacts" / rel).read_text(encoding="utf-8")
            rows = list(csv.reader(io.StringIO(text), delimiter="\t"))
            self.assertEqual(tuple(rows[0]), REVIEW_TSV_COLUMNS)
            self.assertEqual(len(rows[0]), 10)
            self.assertEqual(len(rows[1]), 10)
            self.assertEqual(rows[1][6], stage)
            self.assertEqual(rows[1][7], "passed")
        statuses = segment_statuses(
            [{"segment_id": "s1"}],
            {"passed": False, "issues": [{"code": "numeric_mismatch", "id": "s1"}]},
            {"passed": False, "issues": []},
        )
        self.assertEqual(statuses["s1"], ("failed", "numeric_mismatch"))

    def test_language_config_is_passed_to_numeric_validation(self):
        validator = __import__("translate.validator", fromlist=["validate_translation"])
        res = {
            "rich": {"segments": [{"segment_id": "s1"}]},
            "doc": {"segments": [{"segment_id": "s1", "source_text": "1,5", "target_text": "1.5"}]},
        }
        hu_en = validator.validate_translation(res, {"source_language": "hu", "target_language": "en"})
        self.assertTrue(hu_en["passed"], hu_en)
        default_en_hu = validator.validate_translation(res, {})
        self.assertFalse(default_en_hu["passed"])
        self.assertIn("numeric_mismatch", {i["code"] for i in default_en_hu["issues"]})

    def test_p6_invalid_compiler_output_fails_closed(self):
        cfg = self.base_config(tex_compiler=lambda tex_path: b"not a pdf")
        res = PhaseOrchestrator(self.project, config=cfg).run()
        self.assertEqual(res.status, "validation_failed")
        self.assertEqual(res.failed_phase, "ingest")
        self.assertFalse((self.project / "project/artifacts/ingest").exists())

    def test_p7_lock_rejects_reconstruction_missing_model_text(self):
        cfg = self.base_config()
        self.assertEqual(PhaseOrchestrator(self.project, config=cfg).run().status, "complete")
        rec_pdf = self.project / "project/artifacts/ingest/document.pdf"
        rec_pdf.write_bytes(pdf_bytes("Unrelated text"))
        impl = __import__("ingest.verify_implementation", fromlist=["verify_and_lock"])
        staging = self.tmp / "p7_staging"
        staging.mkdir()
        p1_dir = self.project / "project/artifacts/ingest"
        res = impl.verify_and_lock(self.project, staging, {"mock_mode": True}, p1_dir=p1_dir, p3_dir=p1_dir, p4_dir=p1_dir)
        self.assertFalse(res.get("passed"))
        self.assertEqual(res.get("error"), "reconstruction_text_mismatch")
        self.assertIn("p1_b1", res.get("missing", []))
        self.assertFalse((staging / "source_lock.json").exists())
        staging2 = self.tmp / "p7_staging_no_provider"
        staging2.mkdir()
        config_missing = impl.verify_and_lock(self.project, staging2, {}, p1_dir=p1_dir, p3_dir=p1_dir, p4_dir=p1_dir)
        self.assertFalse(config_missing.get("passed"))
        self.assertEqual(config_missing.get("error"), "vision_verification_unavailable")


class CliTests(unittest.TestCase):
    def test_cli_runs_pipeline_and_resumes(self):
        import contextlib
        from pipeline import cli
        from pipeline.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "sample.pdf"
            pdf.write_bytes(MINIMAL_PDF)
            workspaces = Path(tmp) / "workspaces"
            original_build_config = cli.build_config

            def patched_build_config(args):
                return {**original_build_config(args), "tex_compiler": fake_tex_compiler}

            base = ["run", str(pdf),
                    "--workspaces-dir", str(workspaces),
                    "--pdf-mode", "not_requested", "--mock-mode", "--json"]
            with patch("pipeline.cli.build_config", side_effect=patched_build_config):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(base)
                self.assertEqual(rc, 0)
                payload = json.loads(buf.getvalue().strip().splitlines()[-1])
                self.assertEqual(payload["status"], "complete")
                project = Path(payload["project"])
                self.assertEqual(project.parent, workspaces.resolve())
                self.assertTrue((project / "uploads" / "sample.pdf").is_file())
                self.assertFalse(any(r["skipped"] for r in payload["records"]))
                self.assertTrue((project / "results/target.md").is_file())
                self.assertTrue((project / "results/source.md").is_file())
                self.assertTrue((project / "results/final_approved.tsv").is_file())
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    resume_rc = cli_main([
                        "run", str(project),
                        "--pdf-mode", "not_requested", "--mock-mode", "--resume", "--json",
                    ])
                self.assertEqual(resume_rc, 0)
                payload2 = json.loads(buf2.getvalue().strip().splitlines()[-1])
                self.assertTrue(all(r["skipped"] for r in payload2["records"]))


if __name__ == "__main__":
    unittest.main()
