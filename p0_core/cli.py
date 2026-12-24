"""Command line entry point: ``python -m p0_core ...`` / ``python -m p0_core.cli ...``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from p0_core.io_utils import read_json
from p0_core.llm import (
    add_provider_args,
    build_provider_callables,
    build_provider_config,
)
from p0_core.multiformat_ingest import (
    DIGITAL_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    seed_digital_document_artifacts,
)
from p0_core.orchestrator import PhaseOrchestrator
from p0_core.page_selection import parse_page_selection
from p0_core.phase_contract import PhaseRequest
from p0_core.usage_tracker import DEFAULT_MAX_WORKERS
from p6_translate.phase import phase as p6_translate_phase

_COMMANDS = [
    "run", "export", "export-decisions", "propagate", "promote",
    "redraft", "queue", "show", "validate", "save", "revalidate", "kb-stats",
]


def build_parser(prog: str = "python -m p0_core") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run the 9-phase PDF / DOCX / Markdown / TXT translation and export pipeline.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=_COMMANDS,
        help=(
            "Pipeline command: 'run' (default), 'queue', 'show', 'validate', 'save', "
            "'revalidate', 'promote', 'redraft', 'propagate', 'export-decisions', "
            "'export', or 'kb-stats'"
        ),
    )
    parser.add_argument(
        "--project", type=Path, default=None,
        help="Project workspace directory (default: <source directory>/<filename without extension>)",
    )
    parser.add_argument(
        "--source", "--source-pdf", dest="source_path", type=Path, default=None,
        help="Path to the source document (.pdf, .docx, .md, or .txt)",
    )
    parser.add_argument(
        "--export-only", action="store_true",
        help="Finalize and export an existing reviewed workspace without re-running translation",
    )
    parser.add_argument(
        "--export-decisions-only", action="store_true",
        help="Export resolved TSV proposals to decisions.json without running full finalization",
    )
    parser.add_argument(
        "--propagate", action="store_true",
        help="Forward-propagate a human fix or promoted term to similar pending TSV rows",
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
        "--propagate-max-items", type=int, default=20,
        help="Maximum number of similar pending rows to redraft (default: 20)",
    )
    parser.add_argument(
        "--auto-apply-clean", "--auto-approve-clean", dest="auto_apply_clean",
        action="store_true",
        help="Automatically save propagated/redrafted candidates that pass deterministic QA",
    )
    parser.add_argument(
        "--redraft", action="store_true",
        help="Re-translate a single flagged alignment_id using the latest Knowledge DB + FTS5 memory",
    )
    parser.add_argument(
        "--redraft-id", default="",
        help="Target alignment_id (e.g. 'p1_b1:s1') for --redraft",
    )
    parser.add_argument(
        "--few-shot-max-examples", type=int, default=3,
        help="Maximum FTS5/learned few-shot examples during --redraft (default: 3)",
    )
    parser.add_argument(
        "--queue", action="store_true",
        help="List review TSV queue summary and items for --project",
    )
    parser.add_argument(
        "--status", choices=["all", "pending", "resolved"], default="all",
        help="Filter items in --queue by status: 'all' (default), 'pending', or 'resolved'",
    )
    parser.add_argument(
        "--show", default="",
        help="Inspect full source, target, candidates, and issues for one alignment_id",
    )
    parser.add_argument(
        "--validate", action="store_true",
        help="Run live deterministic QA checks on --draft-text for --alignment-id",
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save --proposal for --alignment-id into the review TSV and log to Knowledge DB",
    )
    parser.add_argument(
        "--alignment-id", default="",
        help="Target alignment_id (e.g. 'p1_b1:s1') for --validate or --save",
    )
    parser.add_argument(
        "--draft-text", default="",
        help="Candidate translation text to validate with --validate",
    )
    parser.add_argument(
        "--proposal", default="",
        help="Approved translation text to save with --save (pass empty string to clear)",
    )
    parser.add_argument(
        "--kb-stats", action="store_true",
        help="Display centralized Knowledge DB statistics (TSV rules + SQLite FTS5 examples)",
    )
    parser.add_argument(
        "--promote", action="store_true",
        help="Promote a glossary entry, accepted variant, or false friend into the Knowledge DB",
    )
    parser.add_argument(
        "--promote-kind", choices=["glossary", "variant", "false_friend"], default="glossary",
        help="Rule kind to promote: 'glossary' (default), 'variant', or 'false_friend'",
    )
    parser.add_argument("--source-term", default="", help="Source-language term for --promote")
    parser.add_argument(
        "--target-term", default="",
        help="Target term for --promote (canonical_hu/variant_hu/preferred_hu)",
    )
    parser.add_argument(
        "--forbidden-term", default="",
        help="Forbidden target false-friend string (required when --promote-kind false_friend)",
    )
    parser.add_argument(
        "--context-keywords", default="",
        help="Comma-separated context keywords for --promote-kind false_friend",
    )
    parser.add_argument("--domain", default="ml", help="Terminology domain tag for --promote (default: ml)")
    parser.add_argument(
        "--revalidate", action="store_true",
        help="When --project is given with --promote, revalidate pending TSV rows",
    )
    parser.add_argument(
        "--pdf-mode",
        default="not_requested",
        choices=["not_requested", "optional", "required"],
        help="Conditional target PDF policy (default: not_requested)",
    )
    parser.add_argument(
        "--target-pdf-engine", default=None,
        help="TeX engine for target PDF compilation (e.g. 'tectonic', 'xelatex')",
    )
    parser.add_argument(
        "--tex-engine", default=None,
        help="Default TeX engine for reconstruction and target PDF builds (default: tectonic)",
    )
    parser.add_argument(
        "--tex-timeout-s", type=float, default=None,
        help="Timeout in seconds for TeX compilation (default: 120.0)",
    )
    parser.add_argument("--source-lang", default="en", help="Source language code (default: en)")
    parser.add_argument("--target-lang", default="hu", help="Target language code (default: hu)")
    parser.add_argument("--glossary", type=Path, default=None, help="Optional glossary JSON file")
    parser.add_argument("--decisions", type=Path, default=None, help="Optional human decisions JSON path")
    parser.add_argument(
        "--review-tsv", type=Path, default=None,
        help="Optional reviewed TSV whose proposed_target_text column overrides translations",
    )
    parser.add_argument(
        "--kb-dir", type=Path, default=None,
        help="Centralized Knowledge Home directory (default: <repo>/kb or PIPELINE_KB_DIR)",
    )
    parser.add_argument(
        "--terminology-dir", type=Path, default=None,
        help="Optional terminology TSV directory override",
    )
    parser.add_argument(
        "--learned-jsonl", type=Path, default=None,
        help="Optional learned examples JSONL file path",
    )
    parser.add_argument(
        "--pages", default=None,
        help="Optional 1-based page selection, e.g. '1', '1-3', '1,3-5' (default: all pages)",
    )
    parser.add_argument(
        "--first-page", action="store_true",
        help="Process only the first page of the PDF (same as --pages 1)",
    )
    parser.add_argument(
        "--human-fallback", choices=["human", "strong"], default=None,
        help="Where unresolved flagged sentences go: human review queue (default) or strong-model fallback",
    )
    add_provider_args(parser)
    parser.add_argument(
        "--provider-max-workers", type=int, default=DEFAULT_MAX_WORKERS,
        help=f"Max concurrent provider calls within a phase (default: {DEFAULT_MAX_WORKERS})",
    )
    parser.add_argument("--budget-usd", type=float, default=None, help="Optional hard API budget ceiling in USD")
    parser.add_argument(
        "--estimated-call-cost-usd", type=float, default=None,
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
    parser.add_argument("--run-id", default=None, help="Explicit run identifier")
    parser.add_argument("--resume", action="store_true", help="Skip phases whose gates and inputs are still valid")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    return parser


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    config: dict[str, Any] = {
        "pdf_mode": args.pdf_mode,
        "source_language": args.source_lang,
        "target_language": args.target_lang,
        "provider_max_workers": args.provider_max_workers,
    }
    source_path = getattr(args, "source_path", None)
    if source_path is not None:
        config["source_pdf"] = str(source_path)
    for key, arg_name in (
        ("kb_dir", "kb_dir"),
        ("terminology_dir", "terminology_dir"),
        ("learned_jsonl", "learned_jsonl"),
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
    from review_ui.knowledge_db import KnowledgeDB

    return KnowledgeDB(
        kb_dir=config.get("kb_dir"),
        terminology_dir=config.get("terminology_dir"),
        learned_jsonl=config.get("learned_jsonl"),
    )


def _store_for_project(project: Path, config: dict[str, Any], kb: Any) -> Any:
    from review_ui.store import ReviewStore, default_review_tsv

    tsv_path = (
        Path(config["review_tsv_path"])
        if config.get("review_tsv_path")
        else default_review_tsv(project)
    )
    return ReviewStore(project, tsv_path=tsv_path, knowledge_db=kb)


def _attach_providers(config: dict[str, Any], project: Path) -> None:
    if not config.get("mock_mode") and config.get("llm_model"):
        config.update(build_provider_callables(config, project))


def _run_digital_workflow(
    project: Path,
    source_path: Path,
    config: dict[str, Any],
    *,
    resume: bool = False,
    run_id: str | None = None,
) -> Any:
    """Headless .docx / .md / .txt ingest -> translate -> QA -> export workflow."""
    effective_run_id = run_id or "cli-digital"
    cfg = {**config, "run_id": effective_run_id}
    human_tsv = project / "project" / "review" / "p6_translate_human_review.tsv"
    p6_manifest = project / "project" / "artifacts" / "p6_translate" / "manifest.json"
    if resume and human_tsv.is_file() and not cfg.get("review_tsv_path"):
        cfg["review_tsv_path"] = str(human_tsv)

    if not (resume and p6_manifest.is_file()):
        seeded = seed_digital_document_artifacts(project, source_path, config=cfg)
        if not seeded.get("passed"):
            payload = {
                "status": "validation_failed", "passed": False, "exit_code": 1,
                "run_id": effective_run_id, "failed_phase": "p3_document", "records": [],
            }
            return SimpleNamespace(
                status="validation_failed", passed=False, exit_code=1,
                run_id=effective_run_id, failed_phase="p3_document", records=[],
                to_dict=lambda: dict(payload),
            )
        p6_res = p6_translate_phase.run(
            PhaseRequest(phase="p6_translate", project=project, config=cfg)
        )
        if not p6_res.passed:
            if human_tsv.is_file():
                payload = {
                    "status": "needs_review", "passed": False, "exit_code": 1,
                    "run_id": effective_run_id, "failed_phase": "p6_translate",
                    "review_tsv": str(human_tsv), "records": [],
                }
                return SimpleNamespace(
                    status="needs_review", passed=False, exit_code=1,
                    run_id=effective_run_id, failed_phase="p6_translate",
                    review_tsv=str(human_tsv), records=[],
                    to_dict=lambda: dict(payload),
                )
            gate_dict = p6_res.gate.to_dict() if hasattr(p6_res.gate, "to_dict") else {}
            issues = list((gate_dict.get("validator") or {}).get("issues") or []) + list(
                (gate_dict.get("qa") or {}).get("issues") or []
            )
            rec = SimpleNamespace(
                phase="p6_translate", status="failed", passed=False,
                skipped=False, duration_s=0.0, issues=issues,
            )
            payload = {
                "status": "validation_failed", "passed": False, "exit_code": 1,
                "run_id": effective_run_id, "failed_phase": "p6_translate",
                "records": [{
                    "phase": "p6_translate", "status": "failed",
                    "passed": False, "issues": issues,
                }],
            }
            return SimpleNamespace(
                status="validation_failed", passed=False, exit_code=1,
                run_id=effective_run_id, failed_phase="p6_translate",
                records=[rec], to_dict=lambda: dict(payload),
            )

    kb = _knowledge_db(cfg)
    store = _store_for_project(project, cfg, kb)
    export_res = store.finalize_and_export(pipeline_config=cfg)
    payload = {
        "status": "complete", "passed": True, "exit_code": 0,
        "run_id": effective_run_id, "failed_phase": None,
        "records": [], "export": export_res,
    }
    return SimpleNamespace(
        status="complete", passed=True, exit_code=0, run_id=effective_run_id,
        failed_phase=None, records=[], export=export_res,
        to_dict=lambda: dict(payload),
    )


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
            f"sqlite_examples={c.get('sqlite_examples', 0)}"
        )
    return 0


def _handle_validate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.project is None:
        parser.error("--validate (or 'validate') requires --project <workspace>")
    alignment_id = str(args.alignment_id or "").strip()
    if not alignment_id:
        parser.error("--validate requires --alignment-id <alignment_id>")
    project = args.project.resolve()
    config = build_config(args)
    kb = _knowledge_db(config)
    store = _store_for_project(project, config, kb)
    item = store.get_item(alignment_id)
    if item is None:
        parser.error(f"Item not found: {alignment_id}")
    from review_ui.validator_api import validate_candidate_text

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
    if args.project is None:
        parser.error("--save (or 'save') requires --project <workspace>")
    alignment_id = str(args.alignment_id or "").strip()
    if not alignment_id:
        parser.error("--save requires --alignment-id <alignment_id>")
    project = args.project.resolve()
    config = build_config(args)
    kb = _knowledge_db(config)
    store = _store_for_project(project, config, kb)
    try:
        updated = store.save_proposal(alignment_id, str(args.proposal or ""))
    except KeyError as exc:
        parser.error(str(exc))
    q = store.get_queue()
    payload = {
        "saved": True,
        "item": updated,
        "stats": {"total": q["total"], "resolved": q["resolved"], "pending": q["pending"]},
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(f"saved=True alignment_id={alignment_id} resolved={q['resolved']}/{q['total']}")
    return 0


def _handle_revalidate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.project is None:
        parser.error("--revalidate (or 'revalidate') requires --project <workspace>")
    project = args.project.resolve()
    config = build_config(args)
    kb = _knowledge_db(config)
    store = _store_for_project(project, config, kb)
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
    if args.project is None:
        parser.error("--queue (or 'queue') requires --project <workspace>")
    project = args.project.resolve()
    config = build_config(args)
    kb = _knowledge_db(config)
    store = _store_for_project(project, config, kb)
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
    if args.project is None:
        parser.error("--show (or 'show') requires --project <workspace>")
    alignment_id = str(args.show or "").strip()
    if not alignment_id:
        parser.error("--show requires an alignment_id (e.g. --show p1_b1:s1)")
    project = args.project.resolve()
    config = build_config(args)
    kb = _knowledge_db(config)
    store = _store_for_project(project, config, kb)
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
        else:
            parser.error(f"Unsupported --promote-kind: {kind!r}")
    except ValueError as exc:
        parser.error(str(exc))

    reval_res: dict[str, Any] | None = None
    if args.project is not None and args.revalidate:
        project = args.project.resolve()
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
    if args.project is None:
        parser.error("--redraft (or 'redraft') requires --project <workspace>")
    alignment_id = str(args.redraft_id or "").strip()
    if not alignment_id:
        parser.error("--redraft requires --redraft-id <alignment_id>")
    project = args.project.resolve()
    config = build_config(args)
    _attach_providers(config, project)
    translator_fn = config.get("translator")
    if not callable(translator_fn):
        if config.get("mock_mode"):
            target_lang = str(config.get("target_language") or "hu").upper()

            def translator_fn(seg: dict[str, Any], _g: Any = None) -> str:
                return f"[{target_lang}] {seg.get('source_text', '')}"

        else:
            parser.error("--redraft requires --model with credentials (or --mock-mode)")
    kb = _knowledge_db(config)
    store = _store_for_project(project, config, kb)
    try:
        redraft_res = store.redraft_item(
            alignment_id,
            translator_fn,
            max_examples=int(args.few_shot_max_examples or 3),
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
            f"qa_passed={redraft_res['validation']['passed']} "
            f"few_shot_used={redraft_res['few_shot_used']} auto_applied={auto_applied}"
        )
    return 0


def _handle_propagate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.project is None:
        parser.error("--propagate (or 'propagate') requires --project <workspace>")
    if not (args.propagate_from or args.propagate_term or args.propagate_forbidden):
        parser.error(
            "--propagate requires at least one of --propagate-from, --propagate-term, "
            "or --propagate-forbidden"
        )
    project = args.project.resolve()
    config = build_config(args)
    _attach_providers(config, project)
    kb = _knowledge_db(config)
    store = _store_for_project(project, config, kb)
    prop_res = store.propagate_fixes(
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
    if args.project is None:
        parser.error("--export-decisions-only (or 'export-decisions') requires --project <workspace>")
    project = args.project.resolve()
    config = build_config(args)
    kb = _knowledge_db(config)
    store = _store_for_project(project, config, kb)
    dec_res = store.export_decisions_json()
    if args.json:
        print(json.dumps(dec_res, ensure_ascii=False, sort_keys=True))
    else:
        print(f"decisions_path={dec_res['decisions_path']} exported={dec_res['exported_segments']}")
    return 0


def _handle_export(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.project is None:
        parser.error("--export-only (or 'export') requires --project <workspace>")
    project = args.project.resolve()
    config = build_config(args)
    archived_pdf = project / "project" / "artifacts" / "p1_extract" / "source.pdf"
    if not config.get("source_pdf") and archived_pdf.is_file():
        config["source_pdf"] = str(archived_pdf)
    _attach_providers(config, project)
    kb = _knowledge_db(config)
    store = _store_for_project(project, config, kb)
    try:
        export_res = store.finalize_and_export(pipeline_config=config)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    payload = {"status": "complete", "passed": True, "exit_code": 0, "export": export_res}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(f"status=complete results_dir={export_res['results_dir']}")
    return 0


def main(argv: list[str] | None = None, *, prog: str = "python -m p0_core") -> int:
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    if args.kb_stats or args.command == "kb-stats":
        return _handle_kb_stats(args)
    if args.validate or args.command == "validate":
        return _handle_validate(args, parser)
    if args.save or args.command == "save":
        return _handle_save(args, parser)
    if args.promote or args.command == "promote":
        return _handle_promote(args, parser)
    if args.revalidate or args.command == "revalidate":
        return _handle_revalidate(args, parser)
    if args.queue or args.command == "queue":
        return _handle_queue(args, parser)
    if args.show or args.command == "show":
        return _handle_show(args, parser)
    if args.redraft or args.command == "redraft":
        return _handle_redraft(args, parser)
    if args.propagate or args.command == "propagate":
        return _handle_propagate(args, parser)
    if args.export_decisions_only or args.command == "export-decisions":
        return _handle_export_decisions(args, parser)
    if args.export_only or args.command == "export":
        return _handle_export(args, parser)

    if args.source_path is None:
        parser.error("--source (or --source-pdf) is required unless --export-only is set")
    source_path = args.source_path.resolve()
    ext = source_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        parser.error(
            f"Unsupported file extension {ext!r}; supported: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    project = args.project.resolve() if args.project is not None else source_path.with_suffix("")
    project.mkdir(parents=True, exist_ok=True)
    if not args.mock_mode and not args.model:
        parser.error(
            "No provider configured: pass --model with credentials or --mock-mode "
            "for offline skeleton mode"
        )
    config = build_config(args)
    if not config.get("mock_mode"):
        config.update(build_provider_callables(config, project))
    if ext in DIGITAL_EXTENSIONS:
        result = _run_digital_workflow(
            project, source_path, config, resume=args.resume, run_id=args.run_id,
        )
    else:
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
        if getattr(result, "review_tsv", None):
            print(f"review_tsv={result.review_tsv}")
    return int(result.exit_code)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    sys.exit(main())
