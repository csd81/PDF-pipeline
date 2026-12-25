"""Command line entry point: ``python -m pipeline ...`` / ``python -m pipeline.cli ...``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from core.config import RuntimeConfig
from core.errors import BudgetExceededError
from core.io_utils import read_json
from pipeline.llm import (
    add_provider_args,
    build_provider_callables,
    build_provider_config,
    normalize_provider_config,
)
from core.multiformat_ingest import SUPPORTED_EXTENSIONS
from pipeline.orchestrator import PhaseOrchestrator, restore_source_config
from core.page_selection import parse_page_selection
from pipeline.review_tsv import review_tsv_path
from core.execution import DEFAULT_MAX_WORKERS
from core.settings import load_settings
from pipeline.redraft import propagate_fixes, redraft_item
from pipeline.review_export import finalize_and_export
from pipeline.review_store import ReviewStore, default_review_tsv
from pipeline.rule_distiller import KnowledgeDB
from pipeline.rule_learning import distill_edit_to_candidates
from pipeline.validator_api import validate_candidate_text
from pipeline.workspaces import (
    add_workspace_files,
    create_empty_workspace,
    create_upload_workspace_many,
    resolve_workspaces_dir,
    workspace_source_paths,
)

_COMMANDS = [
    "run", "init", "new", "add", "ingest", "translate", "export", "export-decisions",
    "propagate", "promote", "redraft", "queue", "show", "validate", "save",
    "revalidate", "kb-stats",
]


def build_parser(prog: str = "python -m pipeline") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Run the 3-stage (ingest -> translate -> export) "
            "PDF / TeX / DOCX / Markdown / TXT translation and export pipeline."
        ),
    )
    settings = load_settings()
    parser.add_argument(
        "command",
        choices=_COMMANDS,
        help=(
            "Pipeline command: 'run', 'init'/'new', 'add', 'ingest', 'translate', 'queue', "
            "'show', 'validate', 'save', 'revalidate', 'promote', 'redraft', 'propagate', "
            "'export-decisions', 'export', or 'kb-stats'"
        ),
    )
    parser.add_argument(
        "target",
        type=Path,
        help=(
            "Required positional target: an input document (.pdf/.tex/.docx/.md/.txt) "
            "for 'run', a project name for 'init'/'new', or a project workspace directory "
            "for project commands ('add' takes files after the workspace directory)"
        ),
    )
    parser.add_argument(
        "extra",
        nargs="*",
        type=Path,
        help=(
            "Additional input documents: files to merge for 'run' on a source file, "
            "or files to add for 'add' (or 'run') on an existing workspace directory"
        ),
    )
    parser.add_argument(
        "--no-strict-lock", action="store_true",
        help="Skip LaTeX reconstruction and OCR verification inside ingest for PDF/TeX inputs",
    )
    parser.add_argument(
        "--propagate-from", default="",
        help="Source alignment_id (e.g. 'p1_b1:s1') whose fix should be propagated",
    )
    parser.add_argument(
        "--propagate-term", default="",
        help="Source term to match across pending rows when propagating fixes",
    )
    parser.add_argument(
        "--propagate-forbidden", default="",
        help="Forbidden target false-friend string to match across pending rows",
    )
    parser.add_argument(
        "--propagate-max-items", type=int, default=int(settings.get("propagate_max_items", 20)),
        help="Maximum number of similar pending rows to redraft (default: 20)",
    )
    parser.add_argument(
        "--auto-apply-clean", "--auto-approve-clean", dest="auto_apply_clean",
        action="store_true",
        help="Automatically save propagated/redrafted candidates that pass deterministic QA",
    )
    parser.add_argument(
        "--redraft-id", default="",
        help="Target alignment_id (e.g. 'p1_b1:s1') for 'redraft'",
    )
    parser.add_argument(
        "--status", choices=["all", "pending", "resolved"], default=str(settings.get("status") or "all"),
        help="Filter items in 'queue' by status: 'all' (default), 'pending', or 'resolved'",
    )
    parser.add_argument(
        "--alignment-id", default="",
        help="Target alignment_id (e.g. 'p1_b1:s1') for 'show', 'validate', or 'save'",
    )
    parser.add_argument(
        "--draft-text", default="",
        help="Candidate translation text to validate with 'validate'",
    )
    parser.add_argument(
        "--proposal", default="",
        help="Approved translation text to save with 'save' (pass empty string to clear)",
    )
    parser.add_argument(
        "--promote-kind",
        choices=["glossary", "domain_rule", "variant", "false_friend", "dnt", "style"],
        default="glossary",
        help="Rule kind to promote: glossary (default), domain_rule, variant, false_friend, dnt, or style",
    )
    parser.add_argument("--source-term", default="", help="Source-language term for 'promote'")
    parser.add_argument(
        "--target-term", default="",
        help="Target term for 'promote' (canonical_hu/variant_hu/preferred_hu)",
    )
    parser.add_argument(
        "--forbidden-term", default="",
        help="Forbidden target false-friend string (required when 'promote' kind is false_friend)",
    )
    parser.add_argument(
        "--context-keywords", default="",
        help="Comma-separated context keywords for false_friend/domain_rule promotion",
    )
    parser.add_argument(
        "--hyphenate-suffix", action="store_true",
        help="Require a hyphen before Hungarian suffixes (for 'promote --promote-kind dnt')",
    )
    parser.add_argument(
        "--article", choices=["", "a", "az"], default="",
        help="Expected Hungarian article before a DNT term ('a', 'az', or empty)",
    )
    parser.add_argument(
        "--is-regex", action="store_true",
        help="Treat forbidden term as a regex (for 'promote --promote-kind style')",
    )
    parser.add_argument("--domain", default=str(settings.get("domain") or "ml"), help="Terminology domain tag for 'promote' (default: ml)")
    parser.add_argument(
        "--revalidate", action="store_true",
        help="When a project directory target is given with 'promote', revalidate pending TSV rows",
    )
    default_pdf_mode = str(settings.get("pdf_mode") or "not_requested")
    parser.add_argument(
        "--pdf-mode",
        default=default_pdf_mode,
        choices=["not_requested", "optional", "required"],
        help=f"Conditional target PDF policy (default: {default_pdf_mode})",
    )
    default_target_pdf_engine = settings.get("target_pdf_engine")
    parser.add_argument(
        "--target-pdf-engine", default=default_target_pdf_engine,
        help=f"TeX engine for target PDF compilation (e.g. 'tectonic', 'xelatex') (default: {default_target_pdf_engine or 'unset'})",
    )
    default_tex_engine = settings.get("tex_engine")
    default_tex_timeout = settings.get("tex_timeout_s")
    parser.add_argument(
        "--tex-engine", default=default_tex_engine,
        help=f"Default TeX engine for reconstruction and target PDF builds (default: {default_tex_engine or RuntimeConfig.tex_engine})",
    )
    parser.add_argument(
        "--tex-timeout-s", type=float,
        default=float(default_tex_timeout) if default_tex_timeout is not None else None,
        help=f"Timeout in seconds for TeX compilation (default: {default_tex_timeout if default_tex_timeout is not None else RuntimeConfig.tex_timeout_s})",
    )
    default_source_lang = str(settings.get("source_language") or RuntimeConfig.source_language)
    default_target_lang = str(settings.get("target_language") or RuntimeConfig.target_language)
    parser.add_argument("--source-lang", default=default_source_lang, help=f"Source language code (default: {default_source_lang})")
    parser.add_argument("--target-lang", default=default_target_lang, help=f"Target language code (default: {default_target_lang})")
    def _path_default(key: str) -> Path | None:
        raw = settings.get(key)
        return Path(str(raw)) if raw not in (None, "") else None

    parser.add_argument("--glossary", type=Path, default=_path_default("glossary"), help="Optional glossary JSON file")
    parser.add_argument("--decisions", type=Path, default=_path_default("decisions"), help="Optional human decisions JSON path")
    parser.add_argument(
        "--review-tsv", type=Path, default=_path_default("review_tsv"),
        help="Optional reviewed TSV whose proposed_target_text column overrides translations",
    )
    parser.add_argument(
        "--kb-dir", type=Path, default=_path_default("kb_dir"),
        help="Centralized Knowledge Home directory (default: <repo>/kb or PIPELINE_KB_DIR)",
    )
    parser.add_argument(
        "--terminology-dir", type=Path, default=_path_default("terminology_dir"),
        help="Optional terminology TSV directory override",
    )
    default_workspaces = settings.get("workspaces_dir")
    parser.add_argument(
        "--workspaces-dir", type=Path,
        default=Path(str(default_workspaces)) if default_workspaces else None,
        help=(
            "Directory for source-file workspaces created by 'run' "
            f"(default: {default_workspaces or './workspaces'})."
        ),
    )
    parser.add_argument(
        "--pages", default=None,
        help="Optional 1-based page selection, e.g. '1', '1-3', '1,3-5' (default: all pages)",
    )
    parser.add_argument(
        "--first-page", action="store_true",
        help="Process only the first page of the PDF (same as --pages 1)",
    )
    default_human_fallback = str(settings.get("human_review_fallback") or "strong")
    parser.add_argument(
        "--human-fallback", choices=["human", "strong"], default=default_human_fallback,
        help=(
            "Where unresolved flagged sentences go: strong-model fallback (CLI default) "
            "or human review queue"
        ),
    )
    add_provider_args(parser)
    default_workers = int(settings.get("provider_max_workers", DEFAULT_MAX_WORKERS))
    parser.add_argument(
        "--provider-max-workers", type=int, default=default_workers,
        help=f"Max concurrent provider calls within a phase (default: {default_workers})",
    )
    default_budget = settings.get("budget_usd")
    default_est_cost = settings.get("estimated_call_cost_usd")
    parser.add_argument(
        "--budget-usd", type=float,
        default=float(default_budget) if default_budget not in (None, "") else None,
        help="Optional hard API budget ceiling in USD",
    )
    parser.add_argument(
        "--estimated-call-cost-usd", type=float,
        default=float(default_est_cost) if default_est_cost not in (None, "") else None,
        help="Estimated cost per provider call (multiplied by retries)",
    )
    parser.add_argument(
        "--strict-budget-admission", action="store_true",
        help="Reject provider calls when no conservative cost estimate is available",
    )
    parser.add_argument(
        "--input-price-per-million", type=float, default=None,
        help="LLM input price per million tokens (USD)",
    )
    parser.add_argument(
        "--output-price-per-million", type=float, default=None,
        help="LLM output price per million tokens (USD)",
    )
    parser.add_argument(
        "--cached-input-price-per-million", type=float, default=None,
        help="LLM cached-input price per million tokens (USD)",
    )
    parser.add_argument(
        "--mock-mode", action="store_true",
        help="Offline skeleton mode (placeholder translation, pass-through proofreading, native vision fallback)",
    )
    parser.add_argument(
        "--reverse-translation", action="store_true",
        help="Enable targeted reverse-translation QA with the configured model",
    )
    parser.add_argument(
        "--no-glossary-mining", action="store_true",
        help="Disable automatic document glossary mining",
    )
    parser.add_argument(
        "--auto-distill-rules", action=argparse.BooleanOptionalAction,
        default=bool(settings.get("auto_distill_rules", True)),
        help="Automatically distill review TSV edits into KB rule candidates (default: enabled)",
    )
    parser.add_argument(
        "--rule-promotion-threshold", type=int,
        default=int(settings.get("rule_promotion_threshold", 2)),
        help="Distinct-segment confirmations required before auto-promoting a rule (default: 2)",
    )
    parser.add_argument(
        "--auto-learn-mode",
        choices=["off", "stage_only", "auto_promote"],
        default=str(settings.get("auto_learn_mode") or "auto_promote"),
        help="Distill rules from verified worker->strong escalations: auto_promote (CLI default), stage_only, or off",
    )
    parser.add_argument(
        "--auto-learn-promotion-threshold", type=int,
        default=int(settings.get("auto_learn_promotion_threshold") or 3),
        help="Distinct-segment confirmations required before auto-promoting an escalated rule (default: 3)",
    )
    parser.add_argument("--run-id", default=None, help="Explicit run identifier")
    parser.add_argument("--resume", action="store_true", help="Skip phases whose gates and inputs are still valid")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    return parser


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    settings = load_settings()
    config: dict[str, Any] = {
        "pdf_mode": args.pdf_mode,
        "source_language": args.source_lang,
        "target_language": args.target_lang,
        "provider_max_workers": args.provider_max_workers,
    }
    source_paths = getattr(args, "source_paths", None)
    if not source_paths:
        source_path = getattr(args, "source_path", None)
        from_target = False
        if source_path is None:
            target = getattr(args, "target", None)
            if target is not None:
                candidate = Path(target)
                if candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                    source_path = candidate
                    from_target = True
        if source_path is not None:
            source_paths = [source_path]
            if from_target:
                source_paths.extend(Path(path) for path in (getattr(args, "extra", None) or []))
    if source_paths:
        paths = [Path(path) for path in source_paths]
        src_str = str(paths[0])
        ext = paths[0].suffix.lower()
        config["source_document"] = src_str
        config["source_pdf"] = src_str
        config["source_format"] = ext.lstrip(".")
        if len(paths) > 1:
            config["source_documents"] = [str(path) for path in paths]
        config["strict_source_lock"] = (
            False if getattr(args, "no_strict_lock", False)
            else any(path.suffix.lower() in {".pdf", ".tex"} for path in paths)
        )
    for key, arg_name in (
        ("kb_dir", "kb_dir"),
        ("terminology_dir", "terminology_dir"),
        ("target_pdf_engine", "target_pdf_engine"),
        ("tex_engine", "tex_engine"),
        ("tex_timeout_s", "tex_timeout_s"),
    ):
        value = getattr(args, arg_name, None)
        if value is not None:
            config[key] = value if isinstance(value, (int, float)) else str(value)
    if args.glossary is not None:
        glossary = read_json(args.glossary)
        if not isinstance(glossary, dict):
            raise SystemExit(f"Glossary must be a JSON object: {args.glossary}")
        config["glossary"] = {str(k): str(v) for k, v in glossary.items()}
    if args.decisions is not None:
        config["decisions_path"] = str(args.decisions)
    if getattr(args, "review_tsv", None) is not None:
        config["review_tsv_path"] = str(args.review_tsv)
    if getattr(args, "no_strict_lock", False):
        config["strict_source_lock"] = False
    if getattr(args, "human_fallback", None) is not None:
        config["human_review_fallback"] = args.human_fallback
    cli_pages = getattr(args, "pages", None)
    if cli_pages is not None and getattr(args, "first_page", False):
        raise SystemExit("Use either --pages or --first-page, not both")
    effective_pages = cli_pages if cli_pages is not None else settings.get("pages")
    if getattr(args, "first_page", False):
        config["pages"] = [1]
    elif effective_pages is not None:
        try:
            config["pages"] = parse_page_selection(effective_pages)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if args.mock_mode:
        config["mock_mode"] = True
    config.update(build_provider_config(args))
    if args.budget_usd is not None:
        config["budget_usd"] = args.budget_usd
    if args.estimated_call_cost_usd is not None:
        config["estimated_call_cost_usd"] = args.estimated_call_cost_usd
    if args.strict_budget_admission:
        config["strict_budget_admission"] = True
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
    config["auto_distill_rules"] = bool(getattr(args, "auto_distill_rules", True))
    config["rule_promotion_threshold"] = max(1, int(getattr(args, "rule_promotion_threshold", 2) or 2))
    config["auto_learn_mode"] = str(getattr(args, "auto_learn_mode", "auto_promote") or "auto_promote")
    config["auto_learn_promotion_threshold"] = max(
        2, int(getattr(args, "auto_learn_promotion_threshold", 3) or 3)
    )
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


def _knowledge_db(config: dict[str, Any]) -> Any:
    return KnowledgeDB(
        kb_dir=config.get("kb_dir"),
        terminology_dir=config.get("terminology_dir"),
    )


def _store_for_project(project: Path, config: dict[str, Any], kb: Any) -> Any:
    tsv_path = (
        Path(config["review_tsv_path"])
        if config.get("review_tsv_path")
        else default_review_tsv(project)
    )
    return ReviewStore(project, tsv_path=tsv_path, knowledge_db=kb)


def _project_target(args: argparse.Namespace, parser: argparse.ArgumentParser, command: str) -> Path:
    target = getattr(args, "target", None)
    if target is None:
        parser.error(f"'{command}' requires a project directory positional argument")
    project = Path(target).resolve()
    if not project.is_dir():
        parser.error(f"Project directory not found: {project}")
    return project


def _require_store(args: argparse.Namespace, parser: argparse.ArgumentParser, command: str) -> tuple[Path, dict[str, Any], Any, Any]:
    project = _project_target(args, parser, command)
    config = build_config(args)
    kb = _knowledge_db(config)
    return project, config, kb, _store_for_project(project, config, kb)


def _attach_providers(config: dict[str, Any], project: Path) -> None:
    if not config.get("mock_mode"):
        normalized = normalize_provider_config(config)
        if normalized.get("llm_model"):
            config.update(normalized)
            config.update(build_provider_callables(config, project))


def _handle_init(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    name = str(getattr(args, "target", "") or "").strip()
    try:
        project = create_empty_workspace(
            resolve_workspaces_dir(getattr(args, "workspaces_dir", None)),
            name,
        )
    except FileExistsError as exc:
        parser.error(str(exc))
    except ValueError as exc:
        parser.error(str(exc))
    payload = {
        "created": True,
        "project": str(project),
        "workspace_loaded": True,
        "sources": [],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(f"project={project}")
    return 0


def _handle_ingest(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    project = _project_target(args, parser, "ingest")
    sources = workspace_source_paths(project)
    if not sources:
        parser.error(f"No source files recorded in project: {project}")
    args.source_paths = sources
    args.source_path = sources[0]
    config = build_config(args)
    _attach_providers(config, project)
    result = PhaseOrchestrator(
        project,
        required_phases=("ingest",),
        config=config,
        resume=args.resume,
        run_id=args.run_id,
    ).run()
    output = result.to_dict()
    output.setdefault("project", str(project))
    output.setdefault("source_count", len(sources))
    if args.json:
        print(json.dumps(output, ensure_ascii=False, sort_keys=True))
    else:
        print(format_summary(result))
        print(f"project={project} sources={len(sources)}")
    return int(result.exit_code)


def _handle_translate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    project = _project_target(args, parser, "translate")
    config = build_config(args)
    if not config.get("mock_mode") and not (config.get("llm_model") or config.get("llm_strong_model")):
        parser.error(
            "No provider configured: pass --model with credentials or --mock-mode "
            "for offline skeleton mode"
        )
    _attach_providers(config, project)
    result = PhaseOrchestrator(
        project,
        required_phases=("translate",),
        config=config,
        resume=args.resume,
        run_id=args.run_id,
    ).run()
    output = result.to_dict()
    output.setdefault("project", str(project))
    if args.json:
        print(json.dumps(output, ensure_ascii=False, sort_keys=True))
    else:
        print(format_summary(result))
        print(f"project={project}")
    return int(result.exit_code)


def _handle_add(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    project = _project_target(args, parser, "add")
    extra = [Path(path).expanduser().resolve() for path in (getattr(args, "extra", None) or [])]
    if not extra:
        parser.error("'add' requires at least one input file after the project directory")
    files: list[tuple[str, bytes]] = []
    for input_path in extra:
        if not input_path.is_file():
            parser.error(f"Input file not found: {input_path}")
        ext = input_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            parser.error(
                f"Unsupported file extension {ext!r}; supported: "
                f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        try:
            files.append((input_path.name, input_path.read_bytes()))
        except OSError as exc:
            parser.error(f"Cannot read input file {input_path}: {exc}")
    before = set(workspace_source_paths(project))
    try:
        all_sources = add_workspace_files(project, files)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    added = [path for path in all_sources if path not in before]
    payload = {
        "added": [
            {"filename": path.name, "path": str(path), "size": path.stat().st_size if path.is_file() else 0}
            for path in added
        ],
        "sources": [{"filename": path.name, "path": str(path)} for path in all_sources],
        "source_count": len(all_sources),
        "project": str(project),
        "workspace_loaded": True,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(f"project={project} added={len(added)} sources={len(all_sources)}")
        for path in added:
            print(f"  + {path.name}")
    return 0


def _handle_kb_stats(args: argparse.Namespace) -> int:
    config = build_config(args)
    kb = _knowledge_db(config)
    stats = kb.stats()
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, sort_keys=True))
    else:
        c = stats["counts"]
        print(
            f"kb_dir={stats['terminology_dir']} glossary={c.get('glossary', 0)} "
            f"variants={c.get('variant', 0)} false_friends={c.get('false_friend', 0)} "
            f"dnt={c.get('dnt', 0)} style={c.get('style', 0)} "
            f"rule_candidates={stats.get('rule_candidates', 0)}"
        )
    return 0


def _handle_validate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    alignment_id = str(args.alignment_id or "").strip()
    if not alignment_id:
        parser.error("'validate' requires --alignment-id <alignment_id>")
    _project, _config, kb, store = _require_store(args, parser, "validate")
    item = store.get_item(alignment_id)
    if item is None:
        parser.error(f"Item not found: {alignment_id}")
    report = validate_candidate_text(
        segment_id=item["primary_segment_id"],
        source_text=item["source_text"],
        candidate_text=str(args.draft_text or ""),
        source_language=item["source_language"],
        target_language=item["target_language"],
        glossary=item["glossary_hits"],
        terminology_dir=kb.terminology_dir,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    else:
        codes = [i["code"] for i in report["issues"]]
        print(f"passed={report['passed']} issues={','.join(codes) if codes else '-'}")
    return 0 if report["passed"] else 1


def _handle_save(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    alignment_id = str(args.alignment_id or "").strip()
    if not alignment_id:
        parser.error("'save' requires --alignment-id <alignment_id>")
    project, config, _kb, store = _require_store(args, parser, "save")
    _attach_providers(config, project)
    try:
        updated = store.save_proposal(alignment_id, str(args.proposal or ""))
    except KeyError as exc:
        parser.error(str(exc))
    domain = str(config.get("terminology_domain") or config.get("domain") or "ml")
    rule_candidates: dict[str, Any] = {"promoted": [], "staged": [], "proposals": []}
    try:
        rule_candidates = distill_edit_to_candidates(
            store.knowledge_db,
            source_en=updated["source_text"],
            draft_hu=updated["target_text"],
            approved_hu=updated["proposed_target_text"],
            segment_id=updated["alignment_id"],
            project=project,
            config=config,
            project_id=project.name,
            domain=domain,
        )
    except BudgetExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - rule learning must not block human save
        rule_candidates = {
            "promoted": [], "staged": [], "proposals": [], "error": type(exc).__name__,
        }
    q = store.get_queue()
    payload = {
        "saved": True,
        "item": updated,
        "stats": {"total": q["total"], "resolved": q["resolved"], "pending": q["pending"]},
        "rule_candidates": rule_candidates,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(
            f"saved=True alignment_id={alignment_id} resolved={q['resolved']}/{q['total']} "
            f"rules_promoted={len(rule_candidates.get('promoted') or [])} "
            f"rules_staged={len(rule_candidates.get('staged') or [])}"
        )
    return 0


def _handle_revalidate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    _project, _config, _kb, store = _require_store(args, parser, "revalidate")
    reval = store.revalidate_pending(mark_clean_resolved=bool(args.auto_apply_clean))
    if args.json:
        print(json.dumps(reval, ensure_ascii=False, sort_keys=True))
    else:
        print(
            f"checked={reval['checked']} now_clean={reval['now_clean_count']} "
            f"still_failing={reval['still_failing_count']}"
        )
    return 0


def _handle_queue(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    _project, _config, _kb, store = _require_store(args, parser, "queue")
    q = store.get_queue()
    status_filter = str(args.status or "all").strip().lower()
    items = q["items"]
    if status_filter == "pending":
        items = [i for i in items if not i["resolved"]]
    elif status_filter == "resolved":
        items = [i for i in items if i["resolved"]]
    filtered_queue = {
        **q, "items": items, "filtered_count": len(items), "status_filter": status_filter,
    }
    if args.json:
        print(json.dumps(filtered_queue, ensure_ascii=False, sort_keys=True))
    else:
        print(
            f"tsv={q['tsv_path']} total={q['total']} resolved={q['resolved']} "
            f"pending={q['pending']} filter={status_filter}"
        )
        for item in items:
            state_tag = "saved" if item["resolved"] else "pending"
            issues_str = ",".join(item["issues"]) if item["issues"] else "-"
            print(
                f"  {item['alignment_id']} [p.{item['page']} {state_tag}] "
                f"({issues_str}): {item['source_preview']}"
            )
    return 0


def _handle_show(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    alignment_id = str(args.alignment_id or "").strip()
    if not alignment_id:
        parser.error("'show' requires --alignment-id <alignment_id> (e.g. --alignment-id p1_b1:s1)")
    _project, _config, _kb, store = _require_store(args, parser, "show")
    item = store.get_item(alignment_id)
    if item is None:
        parser.error(f"Item not found: {alignment_id}")
    if args.json:
        print(json.dumps(item, ensure_ascii=False, sort_keys=True))
    else:
        print(f"alignment_id={item['alignment_id']} page={item['page']} resolved={item['resolved']}")
        if item["issues"]:
            print(f"issues={', '.join(item['issues'])}")
        print(f"source: {item['source_text']}")
        print(f"target: {item['target_text']}")
        if item["proposed_target_text"]:
            print(f"proposed: {item['proposed_target_text']}")
        for idx, cand in enumerate(item["candidates"], 1):
            print(f"  [{idx}] {cand['label']}: {cand['text']}")
    return 0


def _handle_promote(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    config = build_config(args)
    kb = _knowledge_db(config)
    kind = str(args.promote_kind or "glossary").strip().lower()
    domain = str(args.domain or "ml").strip().lower()
    try:
        if kind == "glossary":
            promo_res = kb.promote_glossary(
                str(args.source_term or ""), str(args.target_term or ""), domain=domain,
            )
        elif kind == "variant":
            promo_res = kb.promote_variant(
                str(args.source_term or ""), str(args.target_term or ""), domain=domain,
            )
        elif kind == "false_friend":
            promo_res = kb.promote_false_friend(
                str(args.source_term or ""),
                str(args.forbidden_term or ""),
                str(args.target_term or ""),
                context_keywords=str(args.context_keywords or ""),
                domain=domain,
            )
        elif kind == "domain_rule":
            promo_res = kb.promote_domain_rule(
                str(args.source_term or ""),
                str(args.target_term or ""),
                context_keywords=str(args.context_keywords or ""),
                domain=domain,
            )
        elif kind == "dnt":
            promo_res = kb.promote_dnt(
                str(args.source_term or ""),
                hyphenate_suffix=bool(args.hyphenate_suffix),
                article=str(args.article or ""),
                domain=domain,
            )
        elif kind == "style":
            promo_res = kb.promote_style(
                str(args.source_term or ""),
                str(args.forbidden_term or ""),
                str(args.target_term or ""),
                is_regex=bool(args.is_regex),
                domain=domain,
            )
        else:
            parser.error(f"Unsupported promote kind: {kind!r}")
    except ValueError as exc:
        parser.error(str(exc))

    reval_res: dict[str, Any] | None = None
    project_target = getattr(args, "target", None)
    if project_target is not None and args.revalidate:
        project = Path(project_target).resolve()
        if not project.is_dir():
            parser.error(f"Project directory not found: {project}")
        store = _store_for_project(project, config, kb)
        reval_res = store.revalidate_pending(mark_clean_resolved=True)
    payload: dict[str, Any] = {
        "status": "complete", "passed": True, "exit_code": 0, "promote": promo_res,
    }
    if reval_res is not None:
        payload["revalidation"] = reval_res
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        extra = f" now_clean={reval_res['now_clean_count']}" if reval_res is not None else ""
        print(
            f"status=complete kind={promo_res['kind']} action={promo_res['action']} "
            f"path={promo_res['path']}{extra}"
        )
    return 0


def _handle_redraft(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    alignment_id = str(args.redraft_id or "").strip()
    if not alignment_id:
        parser.error("'redraft' requires --redraft-id <alignment_id>")
    project, config, _kb, store = _require_store(args, parser, "redraft")
    _attach_providers(config, project)
    translator_fn = config.get("translator")
    if not callable(translator_fn):
        if config.get("mock_mode"):
            target_lang = str(config.get("target_language") or "hu").upper()

            def translator_fn(seg: dict[str, Any], _g: Any = None) -> str:
                return f"[{target_lang}] {seg.get('source_text', '')}"

        else:
            parser.error("'redraft' requires --model with credentials (or --mock-mode)")
    try:
        redraft_res = redraft_item(
            store,
            alignment_id,
            translator_fn,
            config=config,
        )
    except KeyError as exc:
        parser.error(str(exc))
    auto_applied = False
    if args.auto_apply_clean and redraft_res["validation"]["passed"]:
        store.save_proposal(alignment_id, redraft_res["text"])
        auto_applied = True
    payload = {
        "status": "complete",
        "passed": bool(redraft_res["validation"]["passed"]),
        "exit_code": 0,
        "auto_applied": auto_applied,
        "redraft": redraft_res,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(
            f"status=complete alignment_id={alignment_id} "
            f"qa_passed={redraft_res['validation']['passed']} auto_applied={auto_applied}"
        )
    return 0


def _handle_propagate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not (args.propagate_from or args.propagate_term or args.propagate_forbidden):
        parser.error(
            "'propagate' requires at least one of --propagate-from, --propagate-term, "
            "or --propagate-forbidden"
        )
    project, config, _kb, store = _require_store(args, parser, "propagate")
    _attach_providers(config, project)
    prop_res = propagate_fixes(
        store,
        source_alignment_id=str(args.propagate_from or ""),
        source_term=str(args.propagate_term or ""),
        forbidden_hu=str(args.propagate_forbidden or ""),
        translator_fn=config.get("translator"),
        auto_apply_clean=bool(args.auto_apply_clean),
        max_items=int(args.propagate_max_items or 20),
        max_workers=int(config.get("provider_max_workers") or DEFAULT_MAX_WORKERS),
        config=config,
    )
    payload = {"status": "complete", "passed": True, "exit_code": 0, "propagate": prop_res}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(
            f"status=complete affected={prop_res['affected_count']} "
            f"redrafted={prop_res['redrafted_count']} clean={prop_res['clean_count']} "
            f"auto_applied={prop_res['auto_applied_count']}"
        )
    return 0


def _handle_export_decisions(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    _project, _config, _kb, store = _require_store(args, parser, "export-decisions")
    dec_res = store.export_decisions_json()
    if args.json:
        print(json.dumps(dec_res, ensure_ascii=False, sort_keys=True))
    else:
        print(f"decisions_path={dec_res['decisions_path']} exported={dec_res['exported_segments']}")
    return 0


def _handle_export(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    project, config, _kb, store = _require_store(args, parser, "export")
    restore_source_config(project, config)
    _attach_providers(config, project)
    try:
        export_res = finalize_and_export(store, pipeline_config=config)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    payload = {"status": "complete", "passed": True, "exit_code": 0, "export": export_res}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(f"status=complete results_dir={export_res['results_dir']}")
    return 0


def normalize_argv(argv: list[str]) -> list[str]:
    """Allow omitting ``run``: ``python -m pipeline paper.pdf`` == ``run paper.pdf``."""
    if not argv:
        return list(argv)
    first = argv[0]
    if first.startswith("-") or first in _COMMANDS:
        return list(argv)
    return ["run", *argv]


def main(argv: list[str] | None = None, *, prog: str = "python -m pipeline") -> int:
    parser = build_parser(prog=prog)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(normalize_argv(raw_argv))
    handlers = {
        "init": lambda: _handle_init(args, parser),
        "new": lambda: _handle_init(args, parser),
        "add": lambda: _handle_add(args, parser),
        "ingest": lambda: _handle_ingest(args, parser),
        "translate": lambda: _handle_translate(args, parser),
        "kb-stats": lambda: _handle_kb_stats(args),
        "validate": lambda: _handle_validate(args, parser),
        "save": lambda: _handle_save(args, parser),
        "promote": lambda: _handle_promote(args, parser),
        "revalidate": lambda: _handle_revalidate(args, parser),
        "queue": lambda: _handle_queue(args, parser),
        "show": lambda: _handle_show(args, parser),
        "redraft": lambda: _handle_redraft(args, parser),
        "propagate": lambda: _handle_propagate(args, parser),
        "export-decisions": lambda: _handle_export_decisions(args, parser),
        "export": lambda: _handle_export(args, parser),
    }
    if args.command in handlers:
        return handlers[args.command]()

    target = getattr(args, "target", None)
    if target is None:
        parser.error("'run' requires an input document or project directory positional argument")
    target_path = Path(target).expanduser().resolve()
    extra_paths = [Path(path).expanduser().resolve() for path in (getattr(args, "extra", None) or [])]
    source_paths: list[Path] | None = None
    source_path: Path | None = None
    preserve_review = False

    def _validate_input_file(path: Path) -> Path:
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            parser.error(
                f"Unsupported file extension {ext!r}; supported: "
                f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        return path

    if target_path.is_dir():
        project = target_path
        if extra_paths:
            files = [
                (path.name, path.read_bytes())
                for path in (_validate_input_file(path) for path in extra_paths)
            ]
            try:
                source_paths = add_workspace_files(project, files)
            except (ValueError, OSError) as exc:
                parser.error(str(exc))
            source_path = source_paths[0] if source_paths else None
            preserve_review = True
    elif target_path.is_file():
        _validate_input_file(target_path)
        input_paths = [target_path, *[_validate_input_file(path) for path in extra_paths]]
        files = [(path.name, path.read_bytes()) for path in input_paths]
        try:
            project, source_paths, _workspace_id = create_upload_workspace_many(
                resolve_workspaces_dir(getattr(args, "workspaces_dir", None)),
                files,
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        source_path = source_paths[0] if source_paths else None
    else:
        parser.error(f"Target not found: {target_path}")
    project.mkdir(parents=True, exist_ok=True)
    args.source_path = source_path
    args.source_paths = source_paths
    config = build_config(args)
    if source_paths is None:
        restore_source_config(project, config)
        if not config.get("source_document"):
            parser.error(f"No source document recorded in project ingest artifacts: {project}")
    human_tsv = review_tsv_path(project)
    if (args.resume or preserve_review) and human_tsv.is_file() and not config.get("review_tsv_path"):
        config["review_tsv_path"] = str(human_tsv)
    if not config.get("mock_mode") and not (config.get("llm_model") or config.get("llm_strong_model")):
        parser.error(
            "No provider configured: pass --model with credentials or --mock-mode "
            "for offline skeleton mode"
        )
    _attach_providers(config, project)
    result = PhaseOrchestrator(
        project,
        config=config,
        resume=args.resume,
        run_id=args.run_id,
    ).run()
    if (
        not result.passed
        and getattr(result, "failed_phase", None) == "translate"
        and human_tsv.is_file()
    ):
        review_tsv = str(human_tsv)
        base_dict = result.to_dict()
        payload = {
            **base_dict,
            "status": "needs_review",
            "passed": False,
            "exit_code": 1,
            "failed_phase": "translate",
            "project": str(project),
            "review_tsv": review_tsv,
        }
        result = SimpleNamespace(
            status="needs_review",
            passed=False,
            exit_code=1,
            run_id=result.run_id,
            failed_phase="translate",
            records=result.records,
            review_tsv=review_tsv,
            to_dict=lambda: dict(payload),
        )
    output = result.to_dict()
    output.setdefault("project", str(project))
    if args.json:
        print(json.dumps(output, ensure_ascii=False, sort_keys=True))
    else:
        print(format_summary(result))
        print(f"project={project}")
        if getattr(result, "review_tsv", None):
            print(f"review_tsv={result.review_tsv}")
    return int(result.exit_code)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    sys.exit(main())
