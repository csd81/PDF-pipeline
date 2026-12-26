# ruff: noqa: ARG001, ARG002, ARG005, PLR0915, PLR2004
from __future__ import annotations
import ast
import inspect
import io
import json
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch
import pytest
from core.budget import aggregate_api_usage, record_api_call
from core.errors import BudgetExceededError, ConfigurationError
from core.execution import invoke_tracked_callable, run_bounded
from core.llm_transport import compute_cost_usd
from core.redaction import collect_secret_values, is_secret_key
from core.tex_utils import is_equation_line
from pipeline.cli import build_config, build_parser
from pipeline.llm import build_provider_callables, chat
from pipeline.orchestrator import CONTRACT_PHASES
from pipeline.pre_translation import analyze_segments, extract_named_entities
from pipeline.rule_distiller import compute_diff_spans, has_lexical_change
from pipeline.semantic_qa import _token_similarity, evaluate_semantic_qa
from pipeline.state import CONTRACT_PHASES as CONTRACT_PHASES_DIRECT
from pipeline.state import (
    PHASE_CONFIG_KEYS,
    PHASE_SPECS,
    commit_phase_result,
    phase_ancestors,
    phase_config_fingerprint,
    validate_phase_config,
)
from quality.checks import (
    Category,
    Detector,
    QualityIssue,
    Severity,
    _consistency_issues,
    _deduplicate,
    quality_hard_issues,
    quality_qa_issues,
)
from quality.morphology import DeterministicHungarianAnalyzer
from quality.terminology_kb import (
    AcceptedVariantEntry,
    DomainRuleEntry,
    GlossaryEntry,
    TerminologyKnowledgeBase,
)

ROOT = Path(__file__).resolve().parents[1]


def _sample_segments():
    return [
        {
            "segment_id": "seg_1",
            "page": 1,
            "section": "Introduction",
            "source_text": "See ISO 27001 and $E = mc^2$ at https://example.com [1] for GPU acceleration.",  # noqa: E501
        },
        {
            "segment_id": "seg_2",
            "page": 2,
            "section": "Methods",
            "source_text": "Deep Learning models use `cudaMalloc` on NVIDIA Quadro hardware (Smith, 2020).",  # noqa: E501
        },
    ]


def _qa(segment_id: str, target: str, register: str = "academic") -> list[dict]:
    return quality_qa_issues(
        [{"segment_id": segment_id, "source_text": "source", "target_text": target}],
        {"register": register},
        source_language="en",
        target_language="hu",
    )


def test_only_three_stage_directories_exist():
    assert CONTRACT_PHASES == ("ingest", "translate", "export")
    assert CONTRACT_PHASES_DIRECT == CONTRACT_PHASES
    assert tuple(PHASE_SPECS.keys()) == CONTRACT_PHASES
    assert PHASE_SPECS["ingest"].dependencies == ()
    assert PHASE_SPECS["translate"].dependencies == ("ingest",)
    assert PHASE_SPECS["export"].dependencies == ("ingest", "translate")
    assert phase_ancestors("ingest") == set()
    assert phase_ancestors("translate") == {"ingest"}
    assert phase_ancestors("export") == {"ingest", "translate"}
    numbered = sorted(
        (
            p.name
            for p in ROOT.iterdir()
            if p.is_dir() and p.name[:1] == "p" and p.name[1:2].isdigit()
        )
    )
    assert numbered == []


def test_phase_config_keys_cover_stage_code():
    allowed_extra = {"run_id"}
    for stage in CONTRACT_PHASES:
        declared = set(PHASE_CONFIG_KEYS.get(stage, ()))
        for py in (ROOT / stage).glob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and (node.func.attr == "get")
                    and isinstance(node.func.value, ast.Name)
                    and (node.func.value.id in {"config", "cfg", "phase_cfg", "request_config"})
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    key = node.args[0].value
                    assert key in declared | allowed_extra, (
                        f"{py}: config key {key!r} missing from PHASE_CONFIG_KEYS[{stage!r}]"
                    )


def test_llm_provider_signatures_match_protocols():
    from core.protocols import (
        ProofreadingProvider,
        ReverseTranslationProvider,
        TranslationProvider,
        VisionProvider,
    )

    providers = build_provider_callables(
        {"llm_model": "fake-model", "enable_reverse_translation": True}
    )
    mapping = {
        "translator": TranslationProvider,
        "proofreader": ProofreadingProvider,
        "vision_caller": VisionProvider,
        "reverse_translator": ReverseTranslationProvider,
    }
    for key, proto in mapping.items():
        impl_params = list(inspect.signature(providers[key]).parameters)
        proto_params = [
            name for name in inspect.signature(proto.__call__).parameters if name != "self"
        ]
        assert impl_params == proto_params, f"{key} signature drifted from {proto.__name__}"


def test_stage_behavioral_interface_and_zero_cross_stage_imports():
    stage_set = set(CONTRACT_PHASES)
    for stage in CONTRACT_PHASES:
        sdir = ROOT / stage
        assert (sdir / "__init__.py").is_file(), f"Missing {stage}/__init__.py"
        from pipeline.orchestrator import resolve_phase

        assert callable(getattr(resolve_phase(stage), "run", None))
        for py in sdir.glob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in stage_set - {stage}, f"{py} imports {top}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in stage_set - {stage}, f"{py} imports from {top}"


def test_core_is_stateless_and_does_not_import_workflow_or_ui():
    forbidden = {"pipeline", "quality", "ingest", "translate", "export", "ui"}
    for py in (ROOT / "core").glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py} imports from {node.module}"


def test_semantic_config_keys_invalidate_resume_fingerprint():
    base = {
        "semantic_min_length_ratio": 0.6,
        "semantic_max_length_ratio": 2.0,
        "flag_untranslated_copy": False,
        "reverse_translate_all": True,
    }
    assert phase_config_fingerprint(
        "translate", {**base, "semantic_min_length_ratio": 0.8}
    ) != phase_config_fingerprint("translate", base)
    assert phase_config_fingerprint(
        "translate", {**base, "flag_untranslated_copy": True}
    ) != phase_config_fingerprint("translate", base)


def test_budget_exhausted_blocks_further_calls(tmp_path: Path):
    from core.budget import record_api_call

    record_api_call(
        tmp_path,
        phase="translate",
        run_id="r-exhausted",
        input_tokens=1,
        output_tokens=1,
        cost_usd=1.0,
        budget_usd=1.0,
    )
    with pytest.raises(BudgetExceededError):
        invoke_tracked_callable(
            lambda: {"text": "ok", "usage": {}},
            project=tmp_path,
            phase="translate",
            config={"run_id": "r-exhausted", "budget_usd": 1.0},
        )


def test_cli_exposes_budget_options():
    parser = build_parser()
    args = parser.parse_args(
        ["run", "x.pdf", "--model", "m", "--budget-usd", "2.5", "--max-output-tokens", "512"]
    )
    cfg = build_config(args)
    assert cfg["budget_usd"] == 2.5
    assert cfg["llm_max_output_tokens"] == 512


def test_run_bounded_waits_for_inflight_workers_before_aborting():
    finished = []
    slow_started = threading.Event()

    def worker(item):
        if item == "fail":
            assert slow_started.wait(1.0)
            raise RuntimeError("boom")
        slow_started.set()
        time.sleep(0.25)
        finished.append(item)
        return item

    with pytest.raises(RuntimeError):
        run_bounded(worker, ["fail", "slow1", "slow2"], max_workers=2)
    assert finished == ["slow1"]


def test_generic_linguistic_ignores_protected_only_copy():
    text = "See NVIDIA Quadro at https://example.com [1]."
    protected = quality_qa_issues(
        [{"segment_id": "s1", "source_text": text, "target_text": text}],
        {},
        source_language="en",
        target_language="en",
    )
    assert protected == []
    normal = "This is a normal sentence with several words."
    codes = {
        issue["code"]
        for issue in quality_qa_issues(
            [{"segment_id": "s2", "source_text": normal, "target_text": normal}],
            {},
            source_language="en",
            target_language="en",
        )
    }
    assert "LING_UNTRANSLATED_COPY" in codes


def test_token_limit_config_keys_are_not_secrets():
    assert not is_secret_key("llm_max_output_tokens")
    assert collect_secret_values({"llm_max_output_tokens": 4096}) == []
    assert is_secret_key("api_key")


def test_shared_security_and_equation_helpers():
    assert is_equation_line("E = mc^2")
    assert not is_equation_line("This is a prose sentence with E = mc^2 inside.")


def test_release_script_excludes_generated_archive():
    root = Path(__file__).resolve().parents[1]
    script_path = root / "release.sh"
    if not script_path.is_file():
        script_path = root / "release_full.sh"
    script = script_path.read_text(encoding="utf-8")
    assert '! -path "./$ARCHIVE_PATH"' in script
    assert "! -iname '*.zip'" in script
    assert "! -iname '*.txt'" in script
    assert "'./workspaces'" in script
    assert "'./kb'" in script


def test_cli_chat_api_omits_default_service_tier_and_keeps_base_url():
    parser = build_parser()
    assert "3-stage" in parser.description
    args = parser.parse_args(
        [
            "run",
            "x.pdf",
            "--model",
            "m",
            "--provider",
            "openai",
            "--api",
            "chat",
            "--base-url",
            "http://localhost:8000/v1",
        ]
    )
    cfg = build_config(args)
    assert cfg["llm_api"] == "chat"
    assert "llm_service_tier" not in cfg
    assert cfg["llm_base_url"] == "http://localhost:8000/v1"
    args_responses = parser.parse_args(["run", "x.pdf", "--model", "m", "--provider", "openai"])
    assert build_config(args_responses).get("llm_service_tier") == "flex"


def test_llm_missing_token_usage_is_unknown_cost():

    def transport(payload):
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}}

    result = chat(
        [{"role": "user", "content": "hi"}],
        config={
            "llm_provider": "openai",
            "llm_api": "chat",
            "llm_model": "m",
            "llm_pricing_usd_per_million": {"input": 1.0, "output": 2.0},
            "llm_transport": transport,
        },
    )
    assert result["usage"]["cost_usd"] is None


def test_llm_unknown_cost_and_provider_cost_priority():
    assert compute_cost_usd(100, 50, 0, {}, "unknown-model") is None

    def transport_with_cost(payload):
        return {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.03},
        }

    base = {
        "llm_provider": "openrouter",
        "llm_api": "chat",
        "llm_model": "m",
        "llm_pricing_usd_per_million": {"input": 1.0, "output": 2.0},
    }
    result = chat(
        [{"role": "user", "content": "hi"}], config={**base, "llm_transport": transport_with_cost}
    )
    assert result["usage"]["cost_usd"] == 0.03

    def transport_without_cost(payload):
        return {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    result_priced = chat(
        [{"role": "user", "content": "hi"}],
        config={**base, "llm_transport": transport_without_cost},
    )
    assert result_priced["usage"]["cost_usd"] > 0
    result_unknown = chat(
        [{"role": "user", "content": "hi"}],
        config={
            **base,
            "llm_provider": "openai",
            "llm_api": "chat",
            "llm_model": "unknown-model",
            "llm_pricing_usd_per_million": None,
            "llm_transport": transport_without_cost,
        },
    )
    assert result_unknown["usage"]["cost_usd"] is None


def test_microtransaction_budget_and_zero_budget(tmp_path: Path):
    micro = tmp_path / "micro"
    micro.mkdir()
    with pytest.raises(BudgetExceededError):
        for _ in range(5):
            invoke_tracked_callable(
                lambda: {"text": "ok", "usage": {"cost_usd": 4e-07}},
                project=micro,
                phase="translate",
                config={"run_id": "r-micro", "budget_usd": 1e-06},
            )
    zero = tmp_path / "zero"
    zero.mkdir()
    with pytest.raises(BudgetExceededError):
        invoke_tracked_callable(
            lambda: {"text": "ok", "usage": {"cost_usd": 0.0}},
            project=zero,
            phase="translate",
            config={"run_id": "r-zero-budget", "budget_usd": 0.0},
        )


@pytest.mark.parametrize("bad_cost", [float("nan"), float("inf"), -0.01])
def test_invalid_provider_cost_rejected(tmp_path: Path, bad_cost: float):
    with pytest.raises(ConfigurationError):
        invoke_tracked_callable(
            lambda c=bad_cost: {"text": "ok", "usage": {"cost_usd": c}},
            project=tmp_path,
            phase="translate",
            config={"run_id": "r-invalid-cost"},
        )


def test_nan_budget_is_rejected_by_validation_and_guard(tmp_path: Path):
    issues = validate_phase_config("translate", {"budget_usd": float("nan")})
    assert "invalid_numeric_config" in {i["code"] for i in issues}
    with pytest.raises(ConfigurationError):
        invoke_tracked_callable(
            lambda: "ok",
            project=tmp_path,
            phase="translate",
            config={"run_id": "r-nan", "budget_usd": float("nan")},
        )


def test_missing_required_output_fails_commit(project: Path):
    staged = project / "_staging/r1/export"
    staged.mkdir(parents=True)
    out = staged / "target_document.json"
    out.write_text("{}", encoding="utf-8")
    passed = {"status": "passed", "passed": True, "issues": []}
    with pytest.raises(FileNotFoundError) as ctx:
        commit_phase_result(
            phase="export",
            project=project,
            validator_report=passed,
            qa_report=passed,
            inputs={},
            outputs={"target_document": out},
            staged_dir=staged,
        )
    assert "target_md" in str(ctx.value)
    assert not (project / "project/artifacts/export").exists()


def test_mock_mode_never_builds_provider_callables():
    with patch.dict(os.environ, {"LLM_MODEL": "env-model"}, clear=False):
        assert build_provider_callables({"mock_mode": True}) == {}
    parser = build_parser()
    args = parser.parse_args(["run", "x.pdf", "--mock-mode", "--model", "m"])
    assert "llm_model" not in build_config(args)


def test_unknown_cost_counter(tmp_path: Path):
    from core.budget import record_api_call

    record_api_call(
        tmp_path, phase="translate", run_id="r-unknown", cost_usd=None, provider="openai", model="m"
    )
    usage = aggregate_api_usage(tmp_path, run_id="r-unknown")
    assert usage["cost_unknown_calls"] == 1


def test_cli_and_server_load_shared_settings_and_flags_override_only(tmp_path: Path):
    from core.settings import load_settings
    from ui.server import build_parser as build_server_parser

    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "model": "settings-model",
                "provider": "openrouter",
                "api": "chat",
                "service_tier": "default",
                "effort": "high",
                "api_key_env": "CUSTOM_KEY",
                "source_lang": "de",
                "target_lang": "fr",
                "provider_max_workers": 3,
                "max_output_tokens": 123,
                "host": "0.0.0.0",
                "port": 9999,
                "workspaces_dir": "ws_custom",
            }
        ),
        encoding="utf-8",
    )
    with patch.dict(os.environ, {"PIPELINE_SETTINGS_FILE": str(settings_file)}, clear=False):
        assert load_settings()["llm_model"] == "settings-model"
        cli_cfg = build_config(build_parser().parse_args(["run", "x.pdf"]))
        assert cli_cfg["llm_model"] == "settings-model"
        assert cli_cfg["llm_provider"] == "openrouter"
        assert cli_cfg["llm_api"] == "chat"
        assert cli_cfg["llm_effort"] == "high"
        assert cli_cfg["llm_api_key_env"] == "CUSTOM_KEY"
        assert cli_cfg["llm_max_output_tokens"] == 123
        assert cli_cfg["source_language"] == "de"
        assert cli_cfg["target_language"] == "fr"
        assert cli_cfg["provider_max_workers"] == 3
        override = build_config(
            build_parser().parse_args(
                [
                    "run",
                    "x.pdf",
                    "--model",
                    "cli-model",
                    "--provider",
                    "openai",
                    "--source-lang",
                    "it",
                    "--target-lang",
                    "es",
                ]
            )
        )
        assert override["llm_model"] == "cli-model"
        assert override["llm_provider"] == "openai"
        assert override["source_language"] == "it"
        assert override["target_language"] == "es"
        server_args = build_server_parser().parse_args(["."])
        assert server_args.host == "0.0.0.0"
        assert server_args.port == 9999
        assert server_args.workspaces_dir == Path("ws_custom")
        assert server_args.model == "settings-model"
        assert server_args.source_lang == "de"
        server_override = build_server_parser().parse_args(
            [
                ".",
                "--host",
                "127.0.0.2",
                "--port",
                "8888",
                "--source-lang",
                "pt",
                "--model",
                "server-model",
            ]
        )
        assert server_override.host == "127.0.0.2"
        assert server_override.port == 8888
        assert server_override.source_lang == "pt"
        assert server_override.model == "server-model"


def test_project_or_input_target_is_mandatory_positional_not_flag():
    import contextlib
    from ui.server import build_parser as build_server_parser

    with contextlib.redirect_stderr(io.StringIO()):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["run"])
        with pytest.raises(SystemExit):
            build_parser().parse_args(["run", "--source", "x.pdf"])
        with pytest.raises(SystemExit):
            build_parser().parse_args(["export", "--project", "ws"])
    cli_args = build_parser().parse_args(["run", "paper.pdf"])
    assert cli_args.target == Path("paper.pdf")
    project_args = build_parser().parse_args(["translate", "workspace_dir"])
    assert project_args.target == Path("workspace_dir")
    server_args = build_server_parser().parse_args(["workspace_dir"])
    assert server_args.target == Path("workspace_dir")
    server_blank = build_server_parser().parse_args([])
    assert server_blank.target is None
    assert not server_blank.blank
    assert build_server_parser().parse_args(["--blank"]).blank
    assert build_server_parser().parse_args(["--idle"]).blank


def test_cli_and_server_auto_learn_defaults_and_overrides(tmp_path: Path):
    from core.settings import load_settings
    from ui.server import build_parser as build_server_parser

    defaults = load_settings()
    assert defaults.get("llm_model") == "gpt-6-luna"
    assert defaults.get("llm_strong_model") == "gpt-6.1-sol"
    assert defaults.get("auto_learn_mode") == "auto_promote"
    assert defaults.get("auto_learn_promotion_threshold") == 3
    assert defaults.get("human_review_fallback") == "strong"
    cli_default = build_config(build_parser().parse_args(["run", "x.pdf"]))
    assert cli_default.get("auto_learn_mode") == "auto_promote"
    assert cli_default.get("auto_learn_promotion_threshold") == 3
    assert cli_default.get("human_review_fallback") == "strong"
    cli_override = build_config(
        build_parser().parse_args(
            [
                "run",
                "x.pdf",
                "--auto-learn-mode",
                "stage_only",
                "--auto-learn-promotion-threshold",
                "4",
                "--human-fallback",
                "human",
            ]
        )
    )
    assert cli_override.get("auto_learn_mode") == "stage_only"
    assert cli_override.get("auto_learn_promotion_threshold") == 4
    assert cli_override.get("human_review_fallback") == "human"
    server_default = build_server_parser().parse_args(["."])
    assert server_default.auto_learn_mode == "stage_only"
    assert server_default.auto_learn_promotion_threshold == 3
    assert server_default.human_fallback == "human"
    server_override = build_server_parser().parse_args(
        [
            ".",
            "--auto-learn-mode",
            "auto_promote",
            "--auto-learn-promotion-threshold",
            "5",
            "--human-fallback",
            "strong",
        ]
    )
    assert server_override.auto_learn_mode == "auto_promote"
    assert server_override.auto_learn_promotion_threshold == 5
    assert server_override.human_fallback == "strong"
    settings_file = tmp_path / "settings.json"
    settings_file.write_text("{}", encoding="utf-8")
    with patch.dict(os.environ, {"PIPELINE_SETTINGS_FILE": str(settings_file)}, clear=False):
        cli_fallback = build_config(build_parser().parse_args(["run", "x.pdf"]))
        assert cli_fallback.get("auto_learn_mode") == "auto_promote"
        assert cli_fallback.get("human_review_fallback") == "strong"
        server_fallback = build_server_parser().parse_args(["."])
        assert server_fallback.auto_learn_mode == "stage_only"
        assert server_fallback.human_fallback == "human"
    settings_file.write_text(
        json.dumps(
            {
                "auto_learn_mode": "stage_only",
                "ui_auto_learn_mode": "auto_promote",
                "human_review_fallback": "human",
                "ui_human_review_fallback": "strong",
            }
        ),
        encoding="utf-8",
    )
    with patch.dict(os.environ, {"PIPELINE_SETTINGS_FILE": str(settings_file)}, clear=False):
        cli_split = build_config(build_parser().parse_args(["run", "x.pdf"]))
        assert cli_split.get("auto_learn_mode") == "stage_only"
        assert cli_split.get("human_review_fallback") == "human"
        server_split = build_server_parser().parse_args(["."])
        assert server_split.auto_learn_mode == "auto_promote"
        assert server_split.human_fallback == "strong"


def test_cli_explicit_service_tier_and_effort_without_model():
    parser = build_parser()
    args = parser.parse_args(["run", "x.pdf", "--service-tier", "flex", "--effort", "low"])
    cfg = build_config(args)
    assert cfg.get("llm_service_tier") == "flex"
    assert cfg.get("llm_effort") == "low"


def test_cli_custom_base_url_defaults_to_openai_compatible_chat():
    parser = build_parser()
    args = parser.parse_args(
        ["run", "x.pdf", "--model", "m", "--base-url", "http://localhost:8000/v1"]
    )
    cfg = build_config(args)
    assert cfg["llm_provider"] == "openai-compatible"
    assert cfg["llm_api"] == "chat"
    assert "llm_service_tier" not in cfg


def test_cli_strong_base_url_without_strong_provider_does_not_crash():
    args = build_parser().parse_args(
        [
            "run",
            "x.pdf",
            "--model",
            "worker-model",
            "--strong-model",
            "strong-model",
            "--strong-base-url",
            "http://localhost:9000/v1",
        ]
    )
    cfg = build_config(args)
    assert cfg["llm_strong_provider"] == "openai"
    assert cfg["llm_strong_base_url"] == "http://localhost:9000/v1"


def test_cli_strong_config_inherits_main_custom_endpoint_when_same_provider():
    args = build_parser().parse_args(
        [
            "run",
            "x.pdf",
            "--model",
            "worker-model",
            "--provider",
            "openai",
            "--base-url",
            "http://localhost:9000/v1",
            "--api-key-env",
            "CUSTOM_KEY",
            "--strong-model",
            "strong-model",
            "--strong-api",
            "chat",
        ]
    )
    cfg = build_config(args)
    assert cfg["llm_strong_provider"] == "openai"
    assert cfg["llm_strong_base_url"] == "http://localhost:9000/v1"
    assert cfg["llm_strong_api_key_env"] == "CUSTOM_KEY"
    assert cfg["llm_strong_api"] == "chat"


def test_cli_parser_top_level_source_and_path_flags():
    parser = build_parser(prog="python -m pipeline")
    args = parser.parse_args(
        [
            "run",
            "doc.md",
            "--mock-mode",
            "--kb-dir",
            "kb_custom",
            "--terminology-dir",
            "term_custom",
        ]
    )
    assert args.command == "run"
    cfg = build_config(args)
    assert cfg["source_pdf"] == "doc.md"
    assert cfg["kb_dir"] == "kb_custom"
    assert cfg["terminology_dir"] == "term_custom"
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "doc.md", "--tex-engine", "xelatex"])


def test_cli_top_level_export_only_and_module_entrypoint(tmp_path: Path):
    import subprocess
    import sys
    from pipeline.cli import main as cli_main

    proc = subprocess.run(
        [sys.executable, "-m", "pipeline", "--help"],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "python -m pipeline" in proc.stdout
    assert "export" in proc.stdout
    assert "finalize" in proc.stdout
    import contextlib

    tmp = tmp_path
    source = tmp / "sample.md"
    source.write_text("# Notes\n\nRegularization reduces variance.\n", encoding="utf-8")
    kb = tmp / "kb"
    workspaces = tmp / "workspaces"
    buf_run = io.StringIO()
    with contextlib.redirect_stdout(buf_run):
        assert (
            cli_main(
                [
                    str(source),
                    "--workspaces-dir",
                    str(workspaces),
                    "--kb-dir",
                    str(kb),
                    "--mock-mode",
                    "--json",
                ]
            )
            == 0
        )
    run_payload = json.loads(buf_run.getvalue().strip().splitlines()[-1])
    project = Path(run_payload["project"])
    assert project.parent == workspaces.resolve()
    assert not (tmp / "sample").exists()
    assert (project / "uploads" / "sample.md").is_file()
    tsv = project / "project" / "review" / "translate_human_review.tsv"
    if not tsv.is_file():
        tsv = project / "project" / "artifacts" / "translate" / "review.tsv"
    if not tsv.is_file():
        tsv = project / "project" / "review" / "translate_human_review.tsv"
    if not tsv.is_file():
        tsv = project / "project" / "artifacts" / "translate" / "review.tsv"
    assert tsv.is_file()
    for name in ("target.md", "summary.json"):
        (project / "results" / name).unlink()
    assert (
        cli_main(
            [
                "finalize",
                str(project),
                "--review-tsv",
                str(tsv),
                "--kb-dir",
                str(kb),
                "--mock-mode",
                "--json",
            ]
        )
        == 0
    )
    assert (project / "results" / "target.md").is_file()
    assert (project / "results" / "summary.json").is_file()


def test_control_chars_ligatures_are_sanitized():
    from core.text_utils import sanitize_text

    assert sanitize_text("ﬁnal \x10PK\x11") == "final PK"


def test_pre_translation_analysis_extracts_protected_ner_glossary_and_context():
    segs = _sample_segments()
    analysis = analyze_segments(
        segs,
        glossary={"acceleration": "gyorsítás", "hardware": "hardver"},
        source_language="en",
        target_language="hu",
    )
    assert analysis["source_language"] == "en"
    assert analysis["target_language"] == "hu"
    assert "ISO 27001" in analysis["named_entities"]
    assert "GPU" in analysis["named_entities"]
    assert "Deep Learning" not in analysis["named_entities"]
    s1 = analysis["segments"][0]
    tokens = {t["token"] for t in s1["protected_tokens"]}
    assert "$E = mc^2$" in tokens
    assert "https://example.com" in tokens
    assert "[1]" in tokens
    assert s1["glossary_hits"] == {"acceleration": "gyorsítás"}
    assert s1["adjacent_context"]["next_segment_id"] == "seg_2"
    assert s1["adjacent_context"]["cross_page_continuation"] is True
    s2 = analysis["segments"][1]
    tokens2 = {t["token"] for t in s2["protected_tokens"]}
    assert "`cudaMalloc`" in tokens2
    assert "(Smith, 2020)" in tokens2
    assert s2["adjacent_context"]["prev_segment_id"] == "seg_1"


def test_generic_title_phrases_are_not_named_entities():
    entities = set(
        extract_named_entities(
            "The Language Models, Image Models, Deep Learning, The Basics and The Advanced parts use PyTorch. Rasool Fakoor and Hugging Face contributed."  # noqa: E501
        )
    )
    for phrase in (
        "Language Models",
        "Image Models",
        "Deep Learning",
        "The Basics",
        "The Advanced",
    ):
        assert phrase not in entities
    assert "Rasool Fakoor" in entities
    assert "Hugging Face" in entities
    assert extract_named_entities("About This Book", kind="heading2") == []
    assert extract_named_entities("The Standard Imports", kind="heading3") == []
    assert extract_named_entities("Since July 2026", kind="paragraph") == []
    assert "Rasool Fakoor" in extract_named_entities("Rasool Fakoor contributed.", kind="paragraph")


def test_protected_and_glossary_validation_with_decision_override():
    segs = [
        {
            "segment_id": "seg_1",
            "source_text": "GPU acceleration uses $x + 1$ [1].",
            "target_text": "GPU gyorsítás $x + 1$ [1] használatával.",
        }
    ]
    assert quality_hard_issues(segs, {"glossary": {"acceleration": "gyorsítás"}}) == []
    bad = [
        {
            "segment_id": "seg_1",
            "source_text": "GPU acceleration uses $x + 1$ [1].",
            "target_text": "GPU sebesség [1] használatával.",
        }
    ]
    issues = quality_hard_issues(bad, {"glossary": {"acceleration": "gyorsítás"}})
    codes = {i["code"] for i in issues}
    assert "protected_token_missing" in codes
    assert "TERM_GLOSSARY_MISS" in codes
    issues_with_decision = quality_hard_issues(
        bad,
        {"glossary": {"acceleration": "gyorsítás"}},
        decisions={"seg_1": "GPU sebesség [1] használatával."},
    )
    codes_dec = {i["code"] for i in issues_with_decision}
    assert "protected_token_missing" in codes_dec
    assert "TERM_GLOSSARY_MISS" not in codes_dec


def test_usage_tracker_aggregation_and_budget_ceiling(tmp_path: Path):

    def fake_translator(seg, glossary):
        return {
            "text": f"HU: {seg['source_text']}",
            "usage": {
                "provider": "openrouter",
                "model": "deepseek/deepseek-v4.1-flash",
                "input_tokens": 100,
                "output_tokens": 50,
                "cost_usd": 0.0025,
                "cache_hit": False,
            },
        }

    cfg = {"run_id": "run-1", "budget_usd": 0.01}
    out = invoke_tracked_callable(
        fake_translator,
        {"source_text": "Hello"},
        {},
        project=tmp_path,
        phase="translate",
        config=cfg,
    )
    assert out == "HU: Hello"
    record_api_call(
        tmp_path,
        phase="translate",
        run_id="run-1",
        provider="openrouter",
        model="deepseek/deepseek-v4.1-flash",
        input_tokens=80,
        output_tokens=20,
        cost_usd=0.0015,
        cache_hit=True,
        budget_usd=0.01,
    )
    usage = aggregate_api_usage(tmp_path, run_id="run-1")
    assert usage["provider_calls"] == 2
    assert usage["cache_hits"] == 1
    assert usage["input_tokens"] == 180
    assert usage["output_tokens"] == 70
    assert usage["total_tokens"] == 250
    assert usage["total_cost_usd"] == pytest.approx(0.004)
    assert "translate" in usage["by_phase"]
    assert "openrouter" in usage["by_provider"]
    with pytest.raises(BudgetExceededError):
        record_api_call(
            tmp_path,
            phase="translate",
            run_id="run-1",
            provider="openrouter",
            cost_usd=0.02,
            budget_usd=0.01,
        )


def test_semantic_qa_and_reverse_translation(tmp_path: Path):
    segs = [
        {
            "segment_id": "seg_1",
            "source_text": "The neural network trains on GPU clusters efficiently.",
            "target_text": "A neurális hálózat hatékonyan tanul GPU fürtökön.",
        }
    ]

    def good_rev(tgt, src_l, tgt_l):
        return {
            "text": "The neural network learns efficiently on GPU clusters.",
            "usage": {
                "provider": "mock",
                "input_tokens": 20,
                "output_tokens": 20,
                "cost_usd": 0.0001,
            },
        }

    res_ok = evaluate_semantic_qa(
        segs,
        source_language="en",
        target_language="hu",
        config={
            "run_id": "r2",
            "reverse_translator": good_rev,
            "semantic_similarity_threshold": 0.4,
        },
        project=tmp_path,
        phase="translate",
    )
    assert res_ok["passed"] is True
    assert len(res_ok["reverse_checked"]) == 1
    assert aggregate_api_usage(tmp_path, run_id="r2")["provider_calls"] == 1

    def bad_rev(tgt, src_l, tgt_l):
        return "Completely unrelated banana recipe."

    res_bad = evaluate_semantic_qa(
        segs,
        source_language="en",
        target_language="hu",
        config={
            "run_id": "r2",
            "reverse_translator": bad_rev,
            "semantic_similarity_threshold": 0.4,
        },
        project=tmp_path,
        phase="translate",
    )
    assert res_bad["passed"] is False
    assert any((i["code"] == "reverse_translation_mismatch" for i in res_bad["issues"]))
    truncated = [
        {
            "segment_id": "seg_2",
            "source_text": "This is a sufficiently long technical sentence explaining distributed GPU memory.",  # noqa: E501
            "target_text": "Rövid.",
        }
    ]
    res_trunc = evaluate_semantic_qa(
        truncated, source_language="en", target_language="hu", config={}
    )
    assert res_trunc["passed"] is False
    assert any((i["code"] == "semantic_length_truncation" for i in res_trunc["issues"]))


def test_linguistic_neutral_stems_do_not_false_positive_on_harmony() -> None:
    issues = _qa("s1", "A hídban, a célban és a férfival is találkozunk.")
    assert not [i for i in issues if i["code"].startswith("LING_SUFFIX")]
    violations = _qa("s2", "A körban ül.")
    assert "LING_SUFFIX_HARMONY_BAN" in {i["code"] for i in violations}


def test_quality_checks_run_document_register_consistency() -> None:
    issues = quality_qa_issues(
        [
            {"segment_id": "s1", "source_text": "Look at this.", "target_text": "Nézd meg ezt."},
            {"segment_id": "s2", "source_text": "Look at this.", "target_text": "Nézze meg ezt."},
        ],
        {"register": "preserve_source"},
        source_language="en",
        target_language="hu",
    )
    assert "LING_REGISTER_DOC_MIXED" in {i["code"] for i in issues}


def test_quality_checks_deduplicate_overlapping_detections() -> None:
    primary = QualityIssue(
        "s1",
        Category.TERMINOLOGY,
        "incorrect_domain_term",
        Severity.MAJOR,
        Detector.DETERMINISTIC_RULE,
        "learning rate",
        "tanulási sebesség",
        "glossary miss",
        rule_id="TERM_GLOSSARY_MISS",
    )
    supporting = QualityIssue(
        "s1",
        Category.TERMINOLOGY,
        "incorrect_domain_term",
        Severity.MAJOR,
        Detector.MORPHOLOGICAL_VALIDATOR,
        "learning rate",
        "tanulási sebesség",
        "morphological miss",
        rule_id="TERM_GLOSSARY_MISS",
    )
    merged = _deduplicate([primary, supporting])
    assert len(merged) == 1
    assert merged[0].detector is Detector.DETERMINISTIC_RULE


def test_consistency_ignores_context_matched_domain_override() -> None:
    kb = TerminologyKnowledgeBase(
        glossary=(GlossaryEntry(source_term="kernel", canonical_hu="mag", domain="ml"),),
        accepted_variants=(
            AcceptedVariantEntry(source_term="kernel", variant_hu="kernel", domain="ml"),
        ),
        domain_rules=(
            DomainRuleEntry(
                domain="ml",
                source_term="kernel",
                preferred_hu="kernel",
                context_keywords=("operating", "system"),
            ),
        ),
    )
    issues = _consistency_issues(
        kb,
        DeterministicHungarianAnalyzer(),
        "ml",
        {
            "s1": ("The operating system kernel manages hardware.", "A kernel kezeli a hardvert."),
            "s2": ("The kernel function is smooth.", "A mag függvény sima."),
        },
        "rev",
    )
    assert "TERM_CHAPTER_INCONSISTENCY" not in {issue.rule_id for issue in issues}


def test_back_translation_similarity_accepts_valid_paraphrase() -> None:
    src = "The function increases monotonically."
    back = "This function is monotonically increasing."
    assert _token_similarity(src, back) > 0.4
    result = evaluate_semantic_qa(
        [{"segment_id": "s1", "source_text": src, "target_text": "A függvény monoton növekszik."}],
        source_language="en",
        target_language="hu",
        config={
            "reverse_translator": lambda tgt, src_l, tgt_l: back,
            "semantic_similarity_threshold": 0.4,
        },
    )
    assert result["passed"] is True


def test_rule_distiller_diff_spans_capture_operator_changes() -> None:
    draft = "Az érték < 5."
    approved = "Az érték > 5."
    spans = compute_diff_spans(draft, approved)
    assert spans
    assert any(("<" in span["draft"] and ">" in span["approved"] for span in spans))
    assert has_lexical_change(draft, approved) is True
    assert has_lexical_change("A modell 16 GB.", "A modell 16 GB!") is False
