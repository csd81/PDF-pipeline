"""Minimal CLI entrypoint: run, ingest, translate, export, finalize, init/new, add, ui."""
# ruff: noqa: E501, E701, E702
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from core.config import RuntimeConfig
from core.execution import DEFAULT_MAX_WORKERS
from core.io_utils import read_json
from core.multiformat_ingest import SUPPORTED_EXTENSIONS
from core.page_selection import parse_page_selection
from core.settings import load_settings
from pipeline.llm import add_provider_args, build_provider_callables, build_provider_config, normalize_provider_config
from pipeline.orchestrator import PhaseOrchestrator, restore_source_config
from pipeline.review_export import finalize_and_export
from pipeline.review_store import ReviewStore, default_review_tsv
from pipeline.review_tsv import review_tsv_path
from pipeline.workspaces import add_workspace_files, create_empty_workspace, create_upload_workspace_many, resolve_workspaces_dir, workspace_source_paths

COMMANDS = ("run", "ingest", "translate", "export", "finalize", "ui", "init", "new", "add")

def _ui_defaults(settings: dict[str, Any], is_ui: bool) -> tuple[str, str]:
    if is_ui: return str(settings.get("ui_human_review_fallback") or "human"), str(settings.get("ui_auto_learn_mode") or "stage_only")
    return str(settings.get("human_review_fallback") or "strong"), str(settings.get("auto_learn_mode") or "auto_promote")

def _add_specs(parser: argparse.ArgumentParser, specs: tuple[tuple[tuple[str, ...], dict[str, Any]], ...]) -> None:
    for flags, kwargs in specs: parser.add_argument(*flags, **kwargs)

def add_common_pipeline_args(parser: argparse.ArgumentParser, settings: dict[str, Any], *, is_ui: bool = False) -> None:
    """Register CLI flags shared between ``pipeline.cli`` and ``ui.server``."""
    rt = RuntimeConfig(); human_fb, auto_learn = _ui_defaults(settings, is_ui)
    _add_specs(parser, (
        (("--source-lang",), {"default": str(settings.get("source_language") or rt.source_language)}),
        (("--target-lang",), {"default": str(settings.get("target_language") or rt.target_language)}),
        (("--glossary",), {"type": Path, "default": settings.get("glossary")}),
        (("--decisions",), {"type": Path, "default": settings.get("decisions")}),
        (("--kb-dir",), {"type": Path, "default": settings.get("kb_dir")}),
        (("--terminology-dir",), {"type": Path, "default": settings.get("terminology_dir")}),
        (("--workspaces-dir",), {"type": Path, "default": settings.get("workspaces_dir")}),
        (("--human-fallback",), {"choices": ["human", "strong"], "default": human_fb}),
    ))
    add_provider_args(parser)
    _add_specs(parser, (
        (("--provider-max-workers",), {"type": int, "default": int(settings.get("provider_max_workers", DEFAULT_MAX_WORKERS))}),
        (("--budget-usd",), {"type": float, "default": settings.get("budget_usd")}),
        (("--mock-mode",), {"action": "store_true"}),
        (("--reverse-translation",), {"action": "store_true"}),
        (("--no-glossary-mining",), {"action": "store_true"}),
        (("--auto-distill-rules",), {"action": argparse.BooleanOptionalAction, "default": bool(settings.get("auto_distill_rules", True))}),
        (("--rule-promotion-threshold",), {"type": int, "default": int(settings.get("rule_promotion_threshold", 2))}),
        (("--auto-learn-mode",), {"choices": ["off", "stage_only", "auto_promote"], "default": auto_learn}),
        (("--auto-learn-promotion-threshold",), {"type": int, "default": int(settings.get("auto_learn_promotion_threshold") or 3)}),
    ))

def _apply_cli_paths_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    for key, attr in (("kb_dir", "kb_dir"), ("terminology_dir", "terminology_dir"), ("decisions_path", "decisions"), ("review_tsv_path", "review_tsv"), ("human_review_fallback", "human_fallback")):
        val = getattr(args, attr, None)
        if val is not None: config[key] = val if isinstance(val, (int, float)) else str(val)

def _apply_glossary_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    raw_g = getattr(args, "glossary", None)
    if raw_g is None: return
    glossary = read_json(raw_g)
    if not isinstance(glossary, dict): raise SystemExit(f"Glossary must be a JSON object: {raw_g}")
    config["glossary"] = {str(k): str(v) for k, v in glossary.items()}

def _resolve_pages_config(args: argparse.Namespace, settings: dict[str, Any]) -> list[int] | None:
    if getattr(args, "pages", None) is not None and getattr(args, "first_page", False): raise SystemExit("Use either --pages or --first-page, not both")
    effective = [1] if getattr(args, "first_page", False) else (getattr(args, "pages", None) or settings.get("pages"))
    if effective is None: return None
    try: return parse_page_selection(effective)
    except ValueError as exc: raise SystemExit(str(exc)) from exc

def _apply_feature_flags(args: argparse.Namespace, config: dict[str, Any], default_auto_learn_mode: str) -> None:
    if getattr(args, "mock_mode", False): config["mock_mode"] = True
    config.update(build_provider_config(args))
    if getattr(args, "budget_usd", None) is not None:
        config["budget_usd"] = getattr(args, "budget_usd")
    if getattr(args, "reverse_translation", False): config["enable_reverse_translation"] = True
    if getattr(args, "no_glossary_mining", False): config["enable_glossary_mining"] = False
    config["auto_distill_rules"] = bool(getattr(args, "auto_distill_rules", True))
    config["rule_promotion_threshold"] = max(1, int(getattr(args, "rule_promotion_threshold", 2) or 2))
    config["auto_learn_mode"] = str(getattr(args, "auto_learn_mode", default_auto_learn_mode) or default_auto_learn_mode)
    config["auto_learn_promotion_threshold"] = max(2, int(getattr(args, "auto_learn_promotion_threshold", 3) or 3))

def build_common_config(args: argparse.Namespace, *, settings: dict[str, Any] | None = None, default_auto_learn_mode: str = "auto_promote") -> dict[str, Any]:
    """Build shared pipeline runtime config from parsed CLI or UI arguments."""
    loaded = load_settings() if settings is None else settings; cfg: dict[str, Any] = {"source_language": args.source_lang, "target_language": args.target_lang, "provider_max_workers": args.provider_max_workers}
    _apply_cli_paths_config(args, cfg); _apply_glossary_config(args, cfg)
    pages = _resolve_pages_config(args, loaded)
    if pages is not None: cfg["pages"] = pages
    _apply_feature_flags(args, cfg, default_auto_learn_mode)
    return cfg

def _resolve_cli_source_paths(args: argparse.Namespace) -> list[Path]:
    existing = getattr(args, "source_paths", None); single = getattr(args, "source_path", None); target = getattr(args, "target", None); paths: list[Path] = []
    if existing: paths = [Path(p) for p in existing]
    elif single is not None: paths = [Path(single)]
    elif target is not None and Path(target).suffix.lower() in SUPPORTED_EXTENSIONS: paths = [Path(target), *(Path(p) for p in (getattr(args, "extra", None) or []))]
    return paths

def build_config(args: argparse.Namespace) -> dict[str, Any]:
    config = build_common_config(args, settings=load_settings(), default_auto_learn_mode="auto_promote"); paths = _resolve_cli_source_paths(args)
    if paths:
        config["source_document"] = config["source_pdf"] = str(paths[0]); config["source_format"] = paths[0].suffix.lower().lstrip(".")
        if len(paths) > 1: config["source_documents"] = [str(path) for path in paths]
    return config

def build_parser(prog: str = "python -m pipeline") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="3-stage (ingest -> translate -> export) translation pipeline."); settings = load_settings()
    parser.add_argument("command", choices=COMMANDS); parser.add_argument("target", type=Path, help="Input document, workspace directory, or project name (init/new)")
    parser.add_argument("extra", nargs="*", type=Path, help="Additional input documents"); parser.add_argument("--review-tsv", type=Path, default=settings.get("review_tsv"))
    parser.add_argument("--pages", default=None); parser.add_argument("--first-page", action="store_true")
    add_common_pipeline_args(parser, settings, is_ui=False)
    parser.add_argument("--run-id", default=None); parser.add_argument("--resume", action="store_true"); parser.add_argument("--json", action="store_true")
    return parser

def _attach_providers(config: dict[str, Any], project: Path) -> None:
    if config.get("mock_mode"): return
    norm = normalize_provider_config(config)
    if norm.get("llm_model"): config.update(norm); config.update(build_provider_callables(config, project))

def _emit(args: argparse.Namespace, payload: Any, text: str) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True) if args.json else text)

def format_summary(result: Any) -> str:
    lines = [f"status={result.status} exit_code={result.exit_code} run_id={result.run_id}"]
    if result.failed_phase: lines.append(f"failed_phase={result.failed_phase}")
    for rec in result.records:
        lines.append(f"  {rec.phase}: {'skipped' if rec.skipped else rec.status} ({rec.duration_s:.3f}s)")
        lines.extend(f"    - {i.get('code', 'issue')}: {i.get('message', '')}".rstrip(": ") for i in rec.issues)
    return "\n".join(lines)

def _validate_input_file(path: Path, parser: argparse.ArgumentParser) -> Path:
    if not path.is_file(): parser.error(f"Input file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS: parser.error(f"Invalid or unsupported input file: {path}")
    return path

def _prepare_project(target: Path, extra: list[Path], args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[Path, list[Path] | None, bool]:
    if target.is_dir():
        if not extra: return target, None, False
        files = [(p.name, p.read_bytes()) for p in (_validate_input_file(path, parser) for path in extra)]
        try: return target, add_workspace_files(target, files), True
        except (ValueError, OSError) as exc: parser.error(str(exc))
    if not target.is_file(): parser.error(f"Target not found: {target}")
    inputs = [_validate_input_file(target, parser), *(_validate_input_file(path, parser) for path in extra)]
    try:
        project, sources, _ = create_upload_workspace_many(resolve_workspaces_dir(getattr(args, "workspaces_dir", None)), [(p.name, p.read_bytes()) for p in inputs])
    except (ValueError, OSError) as exc: parser.error(str(exc))
    return project, sources, False

def _apply_source_paths(config: dict[str, Any], project: Path, sources: list[Path] | None) -> None:
    if sources:
        config["source_document"] = config["source_pdf"] = str(sources[0]); config["source_format"] = sources[0].suffix.lower().lstrip(".")
        if len(sources) > 1: config["source_documents"] = [str(p) for p in sources]
    else: restore_source_config(project, config)

def _require_provider_config(config: dict[str, Any], parser: argparse.ArgumentParser) -> None:
    if not config.get("mock_mode") and not (config.get("llm_model") or config.get("llm_strong_model")):
        parser.error("No provider configured: pass --model or --mock-mode")

def _run_config(  # noqa: PLR0913, PLR0917
    args: argparse.Namespace, project: Path, sources: list[Path] | None, preserve: bool, parser: argparse.ArgumentParser, human_tsv: Path,
) -> dict[str, Any]:
    config = build_common_config(args); _apply_source_paths(config, project, sources)
    if (args.resume or preserve) and human_tsv.is_file() and not config.get("review_tsv_path"): config["review_tsv_path"] = str(human_tsv)
    _require_provider_config(config, parser)
    return config

def _run_pipeline(args: argparse.Namespace, parser: argparse.ArgumentParser, phases: tuple[str, ...] | None = None) -> int:
    target = args.target.expanduser().resolve(); extra = [p.expanduser().resolve() for p in (args.extra or [])]
    project, sources, preserve = _prepare_project(target, extra, args, parser)
    if phases == ("ingest",):
        sources = workspace_source_paths(project)
        if not sources: parser.error(f"No source files recorded in project: {project}")
    human_tsv = review_tsv_path(project); config = _run_config(args, project, sources, preserve, parser, human_tsv)
    _attach_providers(config, project)
    res = PhaseOrchestrator(project, required_phases=phases, config=config, resume=args.resume, run_id=args.run_id).run()
    if not res.passed and res.failed_phase == "translate" and human_tsv.is_file():
        payload = {**res.to_dict(), "status": "needs_review", "passed": False, "exit_code": 1, "project": str(project), "review_tsv": str(human_tsv)}
        res = SimpleNamespace(**{**payload, "records": res.records}, to_dict=lambda: dict(payload))
    out = {**res.to_dict(), "project": str(project)}; _emit(args, out, f"{format_summary(res)}\nproject={project}")
    return int(res.exit_code)

def _handle_init(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.extra:
        parser.error("init/new does not accept extra files")
    try:
        project = create_empty_workspace(getattr(args, "workspaces_dir", None), str(args.target))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    _emit(args, {"created": True, "project": str(project), "sources": []}, f"project={project}")
    return 0

def _handle_add(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    workspace = args.target.expanduser().resolve()
    if not workspace.is_dir():
        parser.error(f"Workspace not found: {args.target}")
    if not args.extra:
        parser.error("add requires at least one input file")
    paths = [_validate_input_file(path.expanduser().resolve(), parser) for path in args.extra]
    files = [(path.name, path.read_bytes()) for path in paths]
    try:
        sources = add_workspace_files(workspace, files)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    payload = {"workspace": str(workspace), "sources": [str(path) for path in sources]}
    _emit(args, payload, f"workspace={workspace} sources={len(sources)}")
    return 0

def _handle_finalize(args: argparse.Namespace) -> int:
    project = args.target.expanduser().resolve(); config = build_common_config(args)
    restore_source_config(project, config); _attach_providers(config, project)
    res = finalize_and_export(ReviewStore(project, tsv_path=default_review_tsv(project)), pipeline_config=config)
    _emit(args, {"status": "complete", "passed": True, "export": res}, f"status=complete results_dir={res['results_dir']}")
    return 0

def _dispatch_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:  # noqa: PLR0911
    if args.command in {"init", "new"}: return _handle_init(args, parser)
    if args.command == "add": return _handle_add(args, parser)
    if args.command == "finalize": return _handle_finalize(args)
    stage = (args.command,) if args.command in {"ingest", "translate", "export"} else None
    return _run_pipeline(args, parser, phases=stage)

def main(argv: list[str] | None = None, *, prog: str = "python -m pipeline") -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and not raw[0].startswith("-") and raw[0] not in COMMANDS: raw = ["run", *raw]
    if raw and raw[0] == "ui":
        from ui.server import main as ui_main
        return ui_main(raw[1:])
    parser = build_parser(prog=prog); args = parser.parse_args(raw)
    return _dispatch_command(args, parser)

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
