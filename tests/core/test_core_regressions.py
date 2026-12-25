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


class AuditRegressionTests(unittest.TestCase):
    def test_semantic_config_keys_invalidate_resume_fingerprint(self):
        base = {"semantic_min_length_ratio": 0.6, "semantic_max_length_ratio": 2.0,
                "flag_untranslated_copy": False, "reverse_translate_all": True}
        self.assertNotEqual(
            phase_config_fingerprint("translate", {**base, "semantic_min_length_ratio": 0.8}),
            phase_config_fingerprint("translate", base),
        )
        self.assertNotEqual(
            phase_config_fingerprint("translate", {**base, "flag_untranslated_copy": True}),
            phase_config_fingerprint("translate", base),
        )

    def test_budget_exhausted_blocks_unestimated_probe(self):
        from core.budget import record_api_call
        with tempfile.TemporaryDirectory() as td:
            record_api_call(
                td, phase="translate", run_id="r-exhausted",
                input_tokens=1, output_tokens=1, cost_usd=1.0, budget_usd=1.0,
            )
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {}},
                    project=td, phase="translate",
                    config={"run_id": "r-exhausted", "budget_usd": 1.0},
                )

    def test_cli_exposes_budget_pricing_and_strict_options(self):
        parser = build_parser()
        args = parser.parse_args([
            "run", "x.pdf", "--model", "m",
            "--budget-usd", "2.5", "--estimated-call-cost-usd", "0.01",
            "--strict-budget-admission", "--input-price-per-million", "1.0",
            "--output-price-per-million", "2.0", "--max-output-tokens", "512",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["budget_usd"], 2.5)
        self.assertEqual(cfg["estimated_call_cost_usd"], 0.01)
        self.assertTrue(cfg["strict_budget_admission"])
        self.assertEqual(cfg["llm_pricing_usd_per_million"], {"input": 1.0, "output": 2.0})
        self.assertEqual(cfg["llm_max_output_tokens"], 512)

    def test_run_bounded_early_abort_does_not_wait_for_slow_workers(self):
        def worker(item):
            if item == "fail":
                raise RuntimeError("boom")
            time.sleep(0.6)
            return item

        started = time.monotonic()
        with self.assertRaises(RuntimeError):
            run_bounded(worker, ["fail", "slow1", "slow2"], max_workers=2)
        self.assertLess(time.monotonic() - started, 0.25)

    def test_generic_linguistic_ignores_protected_only_copy(self):
        validator = _GenericLinguisticValidator("academic", "en")
        text = "See NVIDIA Quadro at https://example.com [1]."
        self.assertEqual(validator.validate_segment("s1", text, text), ())
        normal = "This is a normal sentence with several words."
        codes = {issue.rule_id for issue in validator.validate_segment("s2", normal, normal)}
        self.assertIn("LING_UNTRANSLATED_COPY", codes)

    def test_token_limit_config_keys_are_not_secrets(self):
        for key in ("llm_max_output_tokens", "estimated_input_tokens"):
            self.assertFalse(is_secret_key(key))
        self.assertEqual(
            collect_secret_values({"llm_max_output_tokens": 4096, "estimated_input_tokens": 1000}),
            [],
        )
        self.assertTrue(is_secret_key("api_key"))

    def test_shared_security_and_equation_helpers(self):
        self.assertIsNotNone(UNSAFE_TEX_RE.search(r"\lstinputlisting{secret}"))
        self.assertTrue(is_equation_line("E = mc^2"))
        self.assertFalse(is_equation_line("This is a prose sentence with E = mc^2 inside."))

    def test_release_script_excludes_generated_archive(self):
        root = Path(__file__).resolve().parents[2]
        script_path = root / "release.sh"
        if not script_path.is_file():
            script_path = root / "release_full.sh"
        script = script_path.read_text(encoding="utf-8")
        self.assertIn('! -path "./$ARCHIVE_PATH"', script)
        self.assertIn("! -iname '*.zip'", script)
        self.assertIn("! -iname '*.txt'", script)
        self.assertIn("'./workspaces'", script)
        self.assertIn("'./kb'", script)

    def test_cli_chat_api_omits_default_service_tier_and_keeps_base_url(self):
        parser = build_parser()
        self.assertIn("3-stage", parser.description)
        args = parser.parse_args([
            "run", "x.pdf", "--model", "m", "--provider", "openai",
            "--api", "chat", "--base-url", "http://localhost:8000/v1",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["llm_api"], "chat")
        self.assertNotIn("llm_service_tier", cfg)
        self.assertEqual(cfg["llm_base_url"], "http://localhost:8000/v1")
        args_responses = parser.parse_args(["run", "x.pdf", "--model", "m", "--provider", "openai"])
        self.assertEqual(build_config(args_responses).get("llm_service_tier"), "flex")

    def test_llm_missing_token_usage_is_unknown_cost(self):
        def transport(payload):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {},
            }
        result = chat(
            [{"role": "user", "content": "hi"}],
            config={
                "llm_provider": "openai", "llm_api": "chat", "llm_model": "m",
                "llm_pricing_usd_per_million": {"input": 1.0, "output": 2.0},
                "llm_transport": transport,
            },
        )
        self.assertIsNone(result["usage"]["cost_usd"])

    def test_budget_reservations_survive_process_restart(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "run_id": "r-restart-reserve", "budget_usd": 0.015,
                "strict_budget_admission": True, "estimated_call_cost_usd": 0.01,
            }
            invoke_tracked_callable(
                lambda: {"text": "ok", "usage": {}},
                project=td, phase="translate", config=cfg,
            )
            # Simulate a fresh process by clearing in-memory budget state.
            budget._BUDGET_INFLIGHT.clear()
            budget._BUDGET_BLOCKED.clear()
            budget._BUDGET_PROBE.clear()
            budget._BUDGET_ESTIMATE.clear()
            budget._BUDGET_SPENT.clear()
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {}},
                    project=td, phase="translate", config=cfg,
                )
        with tempfile.TemporaryDirectory() as td:
            cfg = {"run_id": "r-restart-blocked", "budget_usd": 1.0}
            invoke_tracked_callable(
                lambda: {"text": "ok", "usage": {}},
                project=td, phase="translate", config=cfg,
            )
            budget._BUDGET_INFLIGHT.clear()
            budget._BUDGET_BLOCKED.clear()
            budget._BUDGET_PROBE.clear()
            budget._BUDGET_ESTIMATE.clear()
            budget._BUDGET_SPENT.clear()
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {}},
                    project=td, phase="translate", config=cfg,
                )

    def test_llm_unknown_cost_and_provider_cost_priority(self):
        self.assertIsNone(_cost_usd(100, 50, 0, {}, "unknown-model"))

        def transport_with_cost(payload):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.03},
            }

        base = {"llm_provider": "openrouter", "llm_api": "chat", "llm_model": "m",
                "llm_pricing_usd_per_million": {"input": 1.0, "output": 2.0}}
        result = chat([{"role": "user", "content": "hi"}],
                      config={**base, "llm_transport": transport_with_cost})
        self.assertEqual(result["usage"]["cost_usd"], 0.03)

        def transport_without_cost(payload):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

        result_priced = chat([{"role": "user", "content": "hi"}],
                             config={**base, "llm_transport": transport_without_cost})
        self.assertGreater(result_priced["usage"]["cost_usd"], 0)
        result_unknown = chat(
            [{"role": "user", "content": "hi"}],
            config={**base, "llm_provider": "openai", "llm_api": "chat", "llm_model": "unknown-model",
                    "llm_pricing_usd_per_million": None, "llm_transport": transport_without_cost},
        )
        self.assertIsNone(result_unknown["usage"]["cost_usd"])

    def test_microtransaction_budget_and_blocked_probe(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(BudgetExceededError):
                for _ in range(5):
                    invoke_tracked_callable(
                        lambda: {"text": "ok", "usage": {"cost_usd": 4e-7}},
                        project=td, phase="translate",
                        config={"run_id": "r-micro", "budget_usd": 1e-6},
                    )
        with tempfile.TemporaryDirectory() as td:
            invoke_tracked_callable(
                lambda: {"text": "ok", "usage": {}},
                project=td, phase="translate",
                config={"run_id": "r-blocked-probe", "budget_usd": 1.0},
            )
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {}},
                    project=td, phase="translate",
                    config={"run_id": "r-blocked-probe", "budget_usd": 1.0},
                )

    def test_unknown_provider_cost_preserves_reservation(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "run_id": "r-unknown-cost", "budget_usd": 0.015, "strict_budget_admission": True,
                "estimated_call_cost_usd": 0.01,
            }
            out = invoke_tracked_callable(
                lambda: {"text": "ok", "usage": {"input_tokens": 1, "output_tokens": 1}},
                project=td, phase="translate", config=cfg,
            )
            self.assertEqual(out, "ok")
            # The first request has unknown cost, so its estimate remains reserved.
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {"input_tokens": 1, "output_tokens": 1}},
                    project=td, phase="translate", config=cfg,
                )

    def test_invalid_provider_cost_rejected(self):
        for bad_cost in (float("nan"), float("inf"), -0.01):
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ConfigurationError):
                    invoke_tracked_callable(
                        lambda c=bad_cost: {"text": "ok", "usage": {"cost_usd": c}},
                        project=td, phase="translate", config={"run_id": "r-invalid-cost"},
                    )

    def test_strict_budget_rejects_incomplete_pricing_and_zero_budget(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {"cost_usd": 0.0}},
                    project=td, phase="translate",
                    config={
                        "run_id": "r-empty-pricing", "budget_usd": 1.0,
                        "strict_budget_admission": True, "llm_max_output_tokens": 100,
                        "llm_pricing_usd_per_million": {},
                    },
                )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(BudgetExceededError):
                invoke_tracked_callable(
                    lambda: {"text": "ok", "usage": {"cost_usd": 0.0}},
                    project=td, phase="translate",
                    config={"run_id": "r-zero-budget", "budget_usd": 0.0},
                )

    def test_strict_budget_uses_request_size_estimate(self):
        with tempfile.TemporaryDirectory() as td:
            out = invoke_tracked_callable(
                lambda payload: {"text": "ok", "usage": {"cost_usd": 0.001}},
                {"source_text": "x" * 4000},
                project=td, phase="translate",
                config={
                    "run_id": "r-request-size", "budget_usd": 1.0,
                    "strict_budget_admission": True, "llm_max_output_tokens": 100,
                    "llm_pricing_usd_per_million": {"input": 1.0, "output": 2.0},
                },
            )
            self.assertEqual(out, "ok")

    def test_nan_budget_is_rejected_by_validation_and_guard(self):
        issues = validate_phase_config("translate", {"budget_usd": float("nan")})
        self.assertIn("invalid_numeric_config", {i["code"] for i in issues})
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ConfigurationError):
                invoke_tracked_callable(
                    lambda: "ok", project=td, phase="translate",
                    config={"run_id": "r-nan", "budget_usd": float("nan")},
                )

    def test_manifest_missing_required_output_fails_validation_and_commit(self):
        with tempfile.TemporaryDirectory() as td:
            project = Path(td) / "proj"
            project.mkdir()
            gate_path = project / "project/logs/gate_manifest.json"
            staged = project / "_staging/r1/export"
            staged.mkdir(parents=True)
            out = staged / "target_document.json"
            out.write_text("{}", encoding="utf-8")
            passed = {"status": "passed", "passed": True, "issues": []}
            with self.assertRaises(FileNotFoundError):
                commit_phase_result(
                    phase="export", project=project, gate_path=gate_path,
                    validator_report=passed, qa_report=passed, inputs={},
                    outputs={"target_document": out}, staged_dir=staged,
                )
            manifest = project / "manifest.json"
            manifest.write_text(json.dumps({
                "contract_version": 1, "version": 1, "artifact_id": "export-x",
                "schema_version": 1, "phase": "export", "status": "passed",
                "inputs": {}, "outputs": {"target_document": {
                    "path": str(out.resolve()), "exists": True,
                    "sha256": "0" * 64, "size": 2,
                }},
            }), encoding="utf-8")
            checked = validate_artifact_manifest(manifest, root=project, require_passed=False)
            self.assertFalse(checked["passed"])
            self.assertTrue(any("target_md" in err for err in checked["errors"]))

    def test_mock_mode_never_builds_provider_callables(self):
        with patch.dict(os.environ, {"LLM_MODEL": "env-model"}, clear=False):
            self.assertEqual(build_provider_callables({"mock_mode": True}), {})
        parser = build_parser()
        args = parser.parse_args(["run", "x.pdf", "--mock-mode", "--model", "m"])
        self.assertNotIn("llm_model", build_config(args))

    def test_unknown_cost_counter_and_incremental_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            from core.budget import record_api_call
            record_api_call(td, phase="translate", run_id="r-unknown",
                            cost_usd=None, provider="openai", model="m")
            usage = aggregate_api_usage(td, run_id="r-unknown")
            self.assertEqual(usage["cost_unknown_calls"], 1)
            self.assertEqual(usage["unknown_cost_calls"], 1)
            append_event(Path(td) / "project/logs", {
                "event": "budget_reservation", "run_id": "r-unknown", "reservation_usd": 0.25,
            })
            self.assertEqual(budget_ledger(td, "r-unknown"), (0.25, False))
            self.assertEqual(budget_ledger(td, "r-unknown"), (0.25, False))
            append_event(Path(td) / "project/logs", {
                "event": "budget_blocked", "run_id": "r-unknown",
            })
            self.assertEqual(budget_ledger(td, "r-unknown"), (0.25, True))

    def test_cli_and_server_load_shared_settings_and_flags_override_only(self):
        from core.settings import load_settings
        from ui.server import build_parser as build_server_parser

        with tempfile.TemporaryDirectory() as td:
            settings_file = Path(td) / "settings.json"
            settings_file.write_text(json.dumps({
                "model": "settings-model",
                "provider": "openrouter",
                "api": "chat",
                "service_tier": "default",
                "effort": "high",
                "api_key_env": "CUSTOM_KEY",
                "source_lang": "de",
                "target_lang": "fr",
                "pdf_mode": "optional",
                "provider_max_workers": 3,
                "tex_engine": "xelatex",
                "tex_timeout_s": 9.5,
                "max_output_tokens": 123,
                "host": "0.0.0.0",
                "port": 9999,
                "workspaces_dir": "ws_custom",
            }), encoding="utf-8")
            with patch.dict(os.environ, {"PIPELINE_SETTINGS_FILE": str(settings_file)}, clear=False):
                self.assertEqual(load_settings()["llm_model"], "settings-model")
                cli_cfg = build_config(build_parser().parse_args(["run", "x.pdf"]))
                self.assertEqual(cli_cfg["llm_model"], "settings-model")
                self.assertEqual(cli_cfg["llm_provider"], "openrouter")
                self.assertEqual(cli_cfg["llm_api"], "chat")
                self.assertEqual(cli_cfg["llm_effort"], "high")
                self.assertEqual(cli_cfg["llm_api_key_env"], "CUSTOM_KEY")
                self.assertEqual(cli_cfg["llm_max_output_tokens"], 123)
                self.assertEqual(cli_cfg["source_language"], "de")
                self.assertEqual(cli_cfg["target_language"], "fr")
                self.assertEqual(cli_cfg["pdf_mode"], "optional")
                self.assertEqual(cli_cfg["provider_max_workers"], 3)
                self.assertEqual(cli_cfg["tex_engine"], "xelatex")
                self.assertEqual(cli_cfg["tex_timeout_s"], 9.5)

                override = build_config(build_parser().parse_args([
                    "run", "x.pdf", "--model", "cli-model", "--provider", "openai",
                    "--source-lang", "it", "--target-lang", "es", "--pdf-mode", "required",
                ]))
                self.assertEqual(override["llm_model"], "cli-model")
                self.assertEqual(override["llm_provider"], "openai")
                self.assertEqual(override["source_language"], "it")
                self.assertEqual(override["target_language"], "es")
                self.assertEqual(override["pdf_mode"], "required")

                server_args = build_server_parser().parse_args(["."])
                self.assertEqual(server_args.host, "0.0.0.0")
                self.assertEqual(server_args.port, 9999)
                self.assertEqual(server_args.workspaces_dir, Path("ws_custom"))
                self.assertEqual(server_args.model, "settings-model")
                self.assertEqual(server_args.source_lang, "de")
                server_override = build_server_parser().parse_args([
                    ".", "--host", "127.0.0.2", "--port", "8888",
                    "--source-lang", "pt", "--model", "server-model",
                ])
                self.assertEqual(server_override.host, "127.0.0.2")
                self.assertEqual(server_override.port, 8888)
                self.assertEqual(server_override.source_lang, "pt")
                self.assertEqual(server_override.model, "server-model")

    def test_project_or_input_target_is_mandatory_positional_not_flag(self):
        import contextlib
        from ui.server import build_parser as build_server_parser

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                build_parser().parse_args(["run"])
            with self.assertRaises(SystemExit):
                build_parser().parse_args(["run", "--source", "x.pdf"])
            with self.assertRaises(SystemExit):
                build_parser().parse_args(["export", "--project", "ws"])
        cli_args = build_parser().parse_args(["run", "paper.pdf"])
        self.assertEqual(cli_args.target, Path("paper.pdf"))
        project_args = build_parser().parse_args(["queue", "workspace_dir"])
        self.assertEqual(project_args.target, Path("workspace_dir"))
        server_args = build_server_parser().parse_args(["workspace_dir"])
        self.assertEqual(server_args.target, Path("workspace_dir"))
        # UI server may start blank (no target) or with --blank/--idle.
        server_blank = build_server_parser().parse_args([])
        self.assertIsNone(server_blank.target)
        self.assertFalse(server_blank.blank)
        self.assertTrue(build_server_parser().parse_args(["--blank"]).blank)
        self.assertTrue(build_server_parser().parse_args(["--idle"]).blank)

    def test_cli_and_server_auto_learn_defaults_and_overrides(self):
        from core.settings import load_settings
        from ui.server import build_parser as build_server_parser

        defaults = load_settings()
        self.assertEqual(defaults.get("llm_model"), "gpt-6-luna")
        self.assertEqual(defaults.get("llm_strong_model"), "gpt-6.1-sol")
        self.assertEqual(defaults.get("auto_learn_mode"), "auto_promote")
        self.assertEqual(defaults.get("auto_learn_promotion_threshold"), 3)
        self.assertEqual(defaults.get("human_review_fallback"), "strong")

        cli_default = build_config(build_parser().parse_args(["run", "x.pdf"]))
        self.assertEqual(cli_default.get("auto_learn_mode"), "auto_promote")
        self.assertEqual(cli_default.get("auto_learn_promotion_threshold"), 3)
        self.assertEqual(cli_default.get("human_review_fallback"), "strong")

        cli_override = build_config(build_parser().parse_args([
            "run", "x.pdf", "--auto-learn-mode", "stage_only",
            "--auto-learn-promotion-threshold", "4",
            "--human-fallback", "human",
        ]))
        self.assertEqual(cli_override.get("auto_learn_mode"), "stage_only")
        self.assertEqual(cli_override.get("auto_learn_promotion_threshold"), 4)
        self.assertEqual(cli_override.get("human_review_fallback"), "human")

        server_default = build_server_parser().parse_args(["."])
        self.assertEqual(server_default.auto_learn_mode, "stage_only")
        self.assertEqual(server_default.auto_learn_promotion_threshold, 3)
        self.assertEqual(server_default.human_fallback, "human")
        server_override = build_server_parser().parse_args([
            ".", "--auto-learn-mode", "auto_promote",
            "--auto-learn-promotion-threshold", "5",
            "--human-fallback", "strong",
        ])
        self.assertEqual(server_override.auto_learn_mode, "auto_promote")
        self.assertEqual(server_override.auto_learn_promotion_threshold, 5)
        self.assertEqual(server_override.human_fallback, "strong")

        # Without explicit shared-settings keys, CLI and UI have safe fallback defaults.
        with tempfile.TemporaryDirectory() as td:
            settings_file = Path(td) / "settings.json"
            settings_file.write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {"PIPELINE_SETTINGS_FILE": str(settings_file)}, clear=False):
                cli_fallback = build_config(build_parser().parse_args(["run", "x.pdf"]))
                self.assertEqual(cli_fallback.get("auto_learn_mode"), "auto_promote")
                self.assertEqual(cli_fallback.get("human_review_fallback"), "strong")
                server_fallback = build_server_parser().parse_args(["."])
                self.assertEqual(server_fallback.auto_learn_mode, "stage_only")
                self.assertEqual(server_fallback.human_fallback, "human")

            # UI ignores CLI auto_learn_mode/human_review_fallback and honors ui_* keys instead.
            settings_file.write_text(json.dumps({
                "auto_learn_mode": "stage_only",
                "ui_auto_learn_mode": "auto_promote",
                "human_review_fallback": "human",
                "ui_human_review_fallback": "strong",
            }), encoding="utf-8")
            with patch.dict(os.environ, {"PIPELINE_SETTINGS_FILE": str(settings_file)}, clear=False):
                cli_split = build_config(build_parser().parse_args(["run", "x.pdf"]))
                self.assertEqual(cli_split.get("auto_learn_mode"), "stage_only")
                self.assertEqual(cli_split.get("human_review_fallback"), "human")
                server_split = build_server_parser().parse_args(["."])
                self.assertEqual(server_split.auto_learn_mode, "auto_promote")
                self.assertEqual(server_split.human_fallback, "strong")

    def test_cli_explicit_service_tier_and_effort_without_model(self):
        parser = build_parser()
        args = parser.parse_args([
            "run", "x.pdf", "--service-tier", "flex", "--effort", "low",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg.get("llm_service_tier"), "flex")
        self.assertEqual(cfg.get("llm_effort"), "low")

    def test_cli_custom_base_url_defaults_to_openai_compatible_chat(self):
        parser = build_parser()
        args = parser.parse_args([
            "run", "x.pdf", "--model", "m",
            "--base-url", "http://localhost:8000/v1",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["llm_provider"], "openai-compatible")
        self.assertEqual(cfg["llm_api"], "chat")
        self.assertNotIn("llm_service_tier", cfg)

    def test_cli_strong_base_url_without_strong_provider_does_not_crash(self):
        args = build_parser().parse_args([
            "run", "x.pdf", "--model", "worker-model",
            "--strong-model", "strong-model", "--strong-base-url", "http://localhost:9000/v1",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["llm_strong_provider"], "openai")
        self.assertEqual(cfg["llm_strong_base_url"], "http://localhost:9000/v1")

    def test_budget_request_estimate_masks_base64_image_payload(self):
        from core.budget import with_request_estimate

        big_image = "data:image/png;base64," + ("A" * 500000)
        estimated = with_request_estimate({}, ({"messages": [{"content": big_image}]},))
        self.assertLess(estimated["estimated_input_tokens"], 5000)
        self.assertGreater(estimated["estimated_input_tokens"], 2048)



    def test_knowledge_store_relock_preserves_contrastive_draft(self) -> None:
        from pipeline.knowledge_home import KnowledgeStore

        with tempfile.TemporaryDirectory() as td:
            store = KnowledgeStore(Path(td) / "memory.jsonl")
            store.record_example(
                source_en="Regularization reduces variance.",
                draft_hu="A regularizáció növeli a varianciát.",
                approved_hu="A regularizáció csökkenti a varianciát.",
                domain="ml",
                trust_tier=1,
            )
            action = store.record_examples_batch(
                [{
                    "source_en": "Regularization reduces variance.",
                    "approved_hu": "A regularizáció csökkenti a varianciát.",
                    "draft_hu": "",
                    "domain": "ml",
                    "trust_tier": 1,
                }],
                default_trust_tier=1,
            )
            self.assertEqual(action["updated"], 1)
            hits = store.retrieve_few_shot(
                "Regularization reduces variance.",
                domain="ml",
                max_examples=3,
                include_rejected=True,
            )
            self.assertEqual(hits[0]["approved_target"], "A regularizáció csökkenti a varianciát.")
            self.assertEqual(hits[0].get("rejected_draft"), "A regularizáció növeli a varianciát.")

    def test_cli_strong_config_inherits_main_custom_endpoint_when_same_provider(self) -> None:
        args = build_parser().parse_args([
            "run", "x.pdf", "--model", "worker-model",
            "--provider", "openai", "--base-url", "http://localhost:9000/v1",
            "--api-key-env", "CUSTOM_KEY", "--strong-model", "strong-model",
            "--strong-api", "chat",
        ])
        cfg = build_config(args)
        self.assertEqual(cfg["llm_strong_provider"], "openai")
        self.assertEqual(cfg["llm_strong_base_url"], "http://localhost:9000/v1")
        self.assertEqual(cfg["llm_strong_api_key_env"], "CUSTOM_KEY")
        self.assertEqual(cfg["llm_strong_api"], "chat")

    def test_knowledge_import_jsonl_respects_argument_trust_tier_and_coerces_invalid_rows(self) -> None:
        from pipeline.knowledge_home import KnowledgeStore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            jsonl = tmp / "in.jsonl"
            rows = [
                {
                    "source_en": "A clean sentence about regularization.",
                    "approved_hu": "Egy tiszta mondat a regularizációról.",
                    "trust_tier": 3,
                    "domain": "ml",
                },
                {
                    "source_en": "Another sentence with invalid tier.",
                    "approved_hu": "Egy másik mondat érvénytelen szinttel.",
                    "trust_tier": "bad",
                    "domain": "ml",
                },
            ]
            jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            store = KnowledgeStore(tmp / "memory.jsonl")
            count = store.import_jsonl(jsonl, trust_tier=1)
            self.assertEqual(count, 2)
            stats = store.stats()
            self.assertEqual(stats["by_tier"]["tier_1_human"], 2)
            self.assertEqual(stats["by_tier"]["tier_3_bulk"], 0)

            res = store.record_examples_batch([{
                "source_en": "Bad tier row should not roll back the batch.",
                "approved_hu": "A hibás szint ne dobja vissza a köteget.",
                "trust_tier": "bad",
                "domain": "ml",
            }], default_trust_tier=2)
            self.assertEqual(res["added"], 1)

    def test_benchmark_metrics_severity_requires_at_least_expected_severity(self) -> None:
        from benchmarks.metrics import _defect_matches
        from benchmarks.schema import RecordedIssue

        expected = {"category": "accuracy", "severity": "critical", "span_hu": "hiba"}
        minor = RecordedIssue(
            segment_id="seg_1_target",
            category="accuracy",
            subtype="minor_issue",
            severity="minor",
            detector="deterministic_rule",
            source_span="",
            target_span="hiba",
            explanation="minor issue at hiba",
        )
        critical = RecordedIssue(
            segment_id="seg_1_target",
            category="accuracy",
            subtype="critical_issue",
            severity="critical",
            detector="deterministic_rule",
            source_span="",
            target_span="hiba",
            explanation="critical issue at hiba",
        )
        self.assertFalse(_defect_matches(expected, minor))
        self.assertTrue(_defect_matches(expected, critical))

    def test_cli_parser_top_level_source_and_tex_flags(self) -> None:
        parser = build_parser(prog="python -m core")
        args = parser.parse_args([
            "run", "doc.md", "--mock-mode",
            "--target-pdf-engine", "xelatex", "--tex-engine", "xelatex",
            "--tex-timeout-s", "180",
            "--kb-dir", "kb_custom", "--terminology-dir", "term_custom",
        ])
        self.assertEqual(args.command, "run")
        cfg = build_config(args)
        self.assertEqual(cfg["source_pdf"], "doc.md")
        self.assertEqual(cfg["target_pdf_engine"], "xelatex")
        self.assertEqual(cfg["tex_engine"], "xelatex")
        self.assertEqual(cfg["tex_timeout_s"], 180.0)
        self.assertEqual(cfg["kb_dir"], "kb_custom")
        self.assertEqual(cfg["terminology_dir"], "term_custom")

    def test_cli_top_level_export_only_and_module_entrypoint(self) -> None:
        import subprocess
        import sys
        from pipeline.cli import main as cli_main

        proc = subprocess.run(
            [sys.executable, "-m", "core", "--help"],
            cwd=str(Path(__file__).resolve().parents[2]),
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("python -m core", proc.stdout)
        self.assertIn("export", proc.stdout)
        self.assertIn("kb-stats", proc.stdout)

        with tempfile.TemporaryDirectory() as td:
            import contextlib
            tmp = Path(td)
            source = tmp / "sample.md"
            source.write_text("# Notes\n\nRegularization reduces variance.\n", encoding="utf-8")
            kb = tmp / "kb"
            workspaces = tmp / "workspaces"
            buf_run = io.StringIO()
            with contextlib.redirect_stdout(buf_run):
                self.assertEqual(
                    cli_main([
                        str(source),
                        "--workspaces-dir", str(workspaces),
                        "--kb-dir", str(kb), "--mock-mode", "--json",
                    ]),
                    0,
                )
            run_payload = json.loads(buf_run.getvalue().strip().splitlines()[-1])
            project = Path(run_payload["project"])
            self.assertEqual(project.parent, workspaces.resolve())
            self.assertFalse((tmp / "sample").exists())
            self.assertTrue((project / "uploads" / "sample.md").is_file())
            tsv = project / "project" / "review" / "translate_human_review.tsv"
            if not tsv.is_file():
                tsv = project / "project" / "artifacts" / "translate" / "review.tsv"
            if not tsv.is_file():
                tsv = project / "project" / "review" / "translate_human_review.tsv"
            if not tsv.is_file():
                tsv = project / "project" / "artifacts" / "translate" / "review.tsv"
            self.assertTrue(tsv.is_file())
            for name in ("target.md", "summary.json"):
                (project / "results" / name).unlink()
            self.assertEqual(
                cli_main([
                    "export", str(project), "--review-tsv", str(tsv),
                    "--kb-dir", str(kb), "--mock-mode", "--json",
                ]),
                0,
            )
            self.assertTrue((project / "results" / "target.md").is_file())
            self.assertTrue((project / "results" / "summary.json").is_file())


class TexRenderingSanitizationTests(unittest.TestCase):
    def test_control_chars_ligatures_and_unsafe_math_spans_are_sanitized(self) -> None:
        from core.text_utils import sanitize_text
        from core.tex_utils import escape_latex, math_safety_issues, render_text_with_math

        self.assertEqual(sanitize_text("ﬁnal \x10PK\x11"), "final PK")
        self.assertIn(r"$\in$", escape_latex("x ∈Ω"))
        self.assertIn("unsafe_math_double_subscript", math_safety_issues("Cell_{Tracking}_{Challenge}"))
        rendered = render_text_with_math(
            "celltrackingchallenge/Cell_Tracking_Challenge/Welcome.html"
        )
        self.assertIn(r"Cell\_Tracking\_Challenge", rendered)
        self.assertNotIn("_{Tracking}_{Challenge}", rendered)
