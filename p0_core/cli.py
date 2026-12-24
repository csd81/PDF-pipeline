"""Command line entry point: ``python -m p0_core.cli run ...``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from p0_core.io_utils import read_json
from p0_core.llm import build_provider_callables, provider_profile
from p0_core.page_selection import parse_page_selection
from p0_core.orchestrator import PhaseOrchestrator
from p0_core.usage_tracker import DEFAULT_MAX_WORKERS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdf-pipeline",
        description="Run the 9-phase PDF reconstruction and translation pipeline.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run"],
        help="Pipeline command (default: run)",
    )
    parser.add_argument(
        "--project", type=Path, default=None,
        help="Project workspace directory (default: <source-pdf directory>/<pdf filename without extension>)",
    )
    parser.add_argument("--source-pdf", type=Path, required=True, help="Path to the immutable source PDF")
    parser.add_argument(
        "--pdf-mode",
        default="not_requested",
        choices=["not_requested", "optional", "required"],
        help="Conditional target PDF policy (default: not_requested)",
    )
    parser.add_argument("--source-lang", default="en", help="Source language code (default: en)")
    parser.add_argument("--target-lang", default="hu", help="Target language code (default: hu)")
    parser.add_argument("--glossary", type=Path, default=None, help="Optional glossary JSON file")
    parser.add_argument("--decisions", type=Path, default=None, help="Optional human decisions JSON path")
    parser.add_argument("--review-tsv", type=Path, default=None,
                        help="Optional reviewed TSV whose proposed_target_text column overrides translations")
    parser.add_argument(
        "--pages", default=None,
        help="Optional 1-based page selection, e.g. '1', '1-3', '1,3-5' (default: all pages)",
    )
    parser.add_argument(
        "--first-page", action="store_true",
        help="Process only the first page of the PDF (same as --pages 1)",
    )
    parser.add_argument("--model", default=None, help="LLM model name for provider-backed translation/vision/proofreading")
    parser.add_argument("--human-fallback", choices=["human", "strong"], default=None,
                        help="Where unresolved flagged sentences go: human review queue (default) or strong-model fallback")
    parser.add_argument("--strong-model", default=None,
                        help="Optional stronger model for selectively escalating ambiguous/flagged translation blocks")
    parser.add_argument("--strong-provider", choices=["openai", "openrouter"], default=None,
                        help="Provider backend for the strong escalation model (default: same as main provider)")
    parser.add_argument("--strong-base-url", default=None, help="Base URL for the strong escalation model")
    parser.add_argument("--strong-api-key-env", default=None,
                        help="Environment variable holding the strong model API key")
    parser.add_argument("--strong-api", choices=["responses", "chat"], default=None,
                        help="API surface for the strong escalation model")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument(
        "--provider", choices=["openai", "openrouter"], default=None,
        help="LLM provider backend (default: openai unless --base-url is set)",
    )
    parser.add_argument("--api-key-env", default=None, help="Environment variable holding the API key")
    parser.add_argument("--api", choices=["responses", "chat"], default=None, help="API surface (default: responses for openai, chat for openrouter)")
    parser.add_argument("--service-tier", default=None, help="Provider service tier (default: flex for openai; unused for openrouter)")
    parser.add_argument("--effort", default=None, help="Reasoning effort (default: low for openai; optional for openrouter)")
    parser.add_argument("--provider-max-workers", type=int, default=DEFAULT_MAX_WORKERS,
                        help=f"Max concurrent provider calls within a phase (default: {DEFAULT_MAX_WORKERS})")
    parser.add_argument("--budget-usd", type=float, default=None, help="Optional hard API budget ceiling in USD")
    parser.add_argument("--estimated-call-cost-usd", type=float, default=None,
                        help="Estimated cost per provider call (multiplied by retries)")
    parser.add_argument("--strict-budget-admission", action="store_true",
                        help="Reject provider calls when no conservative cost estimate is available")
    parser.add_argument("--input-price-per-million", type=float, default=None, help="LLM input price per million tokens (USD)")
    parser.add_argument("--output-price-per-million", type=float, default=None, help="LLM output price per million tokens (USD)")
    parser.add_argument("--cached-input-price-per-million", type=float, default=None,
                        help="LLM cached-input price per million tokens (USD)")
    parser.add_argument("--max-output-tokens", "--llm-max-output-tokens", dest="llm_max_output_tokens",
                        type=int, default=None, help="Maximum output tokens per LLM call")
    parser.add_argument("--mock-mode", action="store_true", help="Offline skeleton mode (placeholder translation, pass-through proofreading, native vision fallback)")
    parser.add_argument("--reverse-translation", action="store_true", help="Enable targeted reverse-translation QA with the configured model")
    parser.add_argument("--no-glossary-mining", action="store_true", help="Disable automatic document glossary mining")
    parser.add_argument("--run-id", default=None, help="Explicit run identifier")
    parser.add_argument("--resume", action="store_true", help="Skip phases whose gates and inputs are still valid")
    parser.add_argument("--json", action="store_true", help="Print the orchestration result as JSON")
    return parser


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    config: dict[str, Any] = {
        "source_pdf": str(args.source_pdf),
        "pdf_mode": args.pdf_mode,
        "source_language": args.source_lang,
        "target_language": args.target_lang,
        "provider_max_workers": args.provider_max_workers,
    }
    if args.glossary is not None:
        glossary = read_json(args.glossary)
        if not isinstance(glossary, dict):
            raise SystemExit(f"Glossary must be a JSON object: {args.glossary}")
        config["glossary"] = {str(k): str(v) for k, v in glossary.items()}
    if args.decisions is not None:
        config["decisions_path"] = str(args.decisions)
    if getattr(args, "review_tsv", None) is not None:
        config["review_tsv_path"] = str(args.review_tsv)
    if getattr(args, "human_fallback", None) is not None:
        config["human_review_fallback"] = args.human_fallback
    if args.pages is not None and args.first_page:
        raise SystemExit("Use either --pages or --first-page, not both")
    if args.first_page:
        config["pages"] = [1]
    elif args.pages is not None:
        try:
            config["pages"] = parse_page_selection(args.pages)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if args.mock_mode:
        config["mock_mode"] = True
    if args.base_url:
        config["llm_base_url"] = args.base_url
    provider = args.provider or ("openai-compatible" if args.base_url else "openai")
    profile = provider_profile(provider)
    if args.model and not args.mock_mode:
        config["llm_model"] = args.model
    if getattr(args, "strong_model", None) and not args.mock_mode:
        config["llm_strong_model"] = args.strong_model
        if (getattr(args, "strong_provider", None) or getattr(args, "strong_base_url", None)
                or getattr(args, "strong_api_key_env", None) or getattr(args, "strong_api", None)):
            strong_provider = args.strong_provider or provider
            strong_profile = provider_profile(strong_provider)
            config["llm_strong_provider"] = strong_provider
            if args.strong_base_url:
                config["llm_strong_base_url"] = args.strong_base_url
            elif strong_profile.get("base_url"):
                config["llm_strong_base_url"] = strong_profile["base_url"]
            if args.strong_api_key_env:
                config["llm_strong_api_key_env"] = args.strong_api_key_env
            elif strong_profile.get("api_key_env"):
                config["llm_strong_api_key_env"] = strong_profile["api_key_env"]
            config["llm_strong_api"] = args.strong_api or strong_profile.get("api") or "chat"
    if args.model and not args.mock_mode:
        config["llm_provider"] = provider
        if args.base_url:
            config["llm_base_url"] = args.base_url
        elif profile.get("base_url"):
            config["llm_base_url"] = profile["base_url"]
        if args.api_key_env:
            config["llm_api_key_env"] = args.api_key_env
        elif profile.get("api_key_env"):
            config["llm_api_key_env"] = profile["api_key_env"]
        api = args.api or profile.get("api") or "chat"
        config["llm_api"] = api
        if args.service_tier is not None:
            service_tier = args.service_tier
        elif api == "responses":
            service_tier = profile.get("service_tier")
        else:
            service_tier = ""
        if service_tier:
            config["llm_service_tier"] = service_tier
        effort = args.effort if args.effort is not None else profile.get("effort")
        if effort:
            config["llm_effort"] = effort
    else:
        if args.service_tier is not None:
            config["llm_service_tier"] = args.service_tier
        if args.effort is not None:
            config["llm_effort"] = args.effort
    if args.budget_usd is not None:
        config["budget_usd"] = args.budget_usd
    if args.estimated_call_cost_usd is not None:
        config["estimated_call_cost_usd"] = args.estimated_call_cost_usd
    if args.strict_budget_admission:
        config["strict_budget_admission"] = True
    if args.llm_max_output_tokens is not None:
        config["llm_max_output_tokens"] = args.llm_max_output_tokens
    pricing: dict[str, float] = {}
    if args.input_price_per_million is not None:
        pricing["input"] = args.input_price_per_million
    if args.output_price_per_million is not None:
        pricing["output"] = args.output_price_per_million
    if args.cached_input_price_per_million is not None:
        pricing["cached_input"] = args.cached_input_price_per_million
    if pricing:
        config["llm_pricing_usd_per_million"] = pricing
    if args.reverse_translation:
        config["enable_reverse_translation"] = True
    if args.no_glossary_mining:
        config["enable_glossary_mining"] = False
    return config


def format_summary(result: Any) -> str:
    lines = [f"status={result.status} exit_code={result.exit_code} run_id={result.run_id}"]
    if result.failed_phase:
        lines.append(f"failed_phase={result.failed_phase}")
    for record in result.records:
        marker = "skipped" if record.skipped else record.status
        lines.append(f"  {record.phase}: {marker} ({record.duration_s:.3f}s)")
        for issue in record.issues:
            lines.append(f"    - {issue.get('code', 'issue')}: {issue.get('message', '')}".rstrip(": "))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source_pdf = args.source_pdf.resolve()
    project = (args.project.resolve() if args.project is not None else source_pdf.with_suffix(""))
    project.mkdir(parents=True, exist_ok=True)
    if not args.mock_mode and not args.model:
        build_parser().error("No provider configured: pass --model with credentials or --mock-mode for offline skeleton mode")
    config = build_config(args)
    if not config.get("mock_mode"):
        config.update(build_provider_callables(config, project))
    result = PhaseOrchestrator(
        project,
        config=config,
        resume=args.resume,
        run_id=args.run_id,
    ).run()
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True))
    else:
        print(format_summary(result))
    return int(result.exit_code)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    sys.exit(main())
