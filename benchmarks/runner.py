"""CLI entry point for QA benchmark validation, evaluation, diffing, and calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from benchmarks.adapter import QualityEngineAdapter
from benchmarks.cache import BenchmarkCache
from benchmarks.metrics import compute_metrics, diff_reports, format_markdown_report
from benchmarks.schema import BenchmarkReport, load_dataset, validate_dataset
from benchmarks.sweep import sweep_policy_thresholds
from p0_core.llm import SEMANTIC_JUDGE_SYSTEM, build_provider_callables

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "dataset"
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "reports" / "cache.sqlite3"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cmd_validate(args: argparse.Namespace) -> int:
    summary = validate_dataset(args.dataset)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cases, files = load_dataset(args.dataset)
    cache = None if args.no_cache else BenchmarkCache(args.cache)
    cfg: dict[str, Any] = {
        "source_language": "en",
        "target_language": "hu",
        "semantic_evaluate_all": bool(getattr(args, "semantic_evaluate_all", False)),
        "enable_reverse_translation": bool(getattr(args, "reverse_translation", False)),
    }
    model_id = "deterministic"
    prompt_hash = "none"
    if args.mode == "full":
        if getattr(args, "model", None):
            cfg["llm_model"] = args.model
        if getattr(args, "strong_model", None):
            cfg["llm_strong_model"] = args.strong_model
        if not cfg.get("llm_model") and cfg.get("llm_strong_model"):
            cfg["llm_model"] = cfg["llm_strong_model"]
        if getattr(args, "provider", None):
            cfg["llm_provider"] = args.provider
        if getattr(args, "base_url", None):
            cfg["llm_base_url"] = args.base_url
        cfg.update(build_provider_callables(cfg))
        model_id = str(cfg.get("llm_strong_model") or cfg.get("llm_model") or "deterministic")
        prompt_hash = hashlib.sha256(SEMANTIC_JUDGE_SYSTEM.encode("utf-8")).hexdigest()[:16]
    adapter = QualityEngineAdapter(
        config=cfg,
        cache=cache,
        model_id=model_id,
        prompt_hash=prompt_hash,
        analyzer_backend=getattr(args, "analyzer", "auto"),
        huspacy_model=getattr(args, "huspacy_model", "hu_core_news_lg"),
    )
    results = tuple(
        adapter.evaluate_case(
            case,
            mode=args.mode,
            eval_repair=args.eval_repair,
            use_cache=not args.no_cache,
        )
        for case in cases
    )
    metrics = compute_metrics(results)
    report = BenchmarkReport(
        mode=args.mode,
        policy_digest=adapter.policy_digest,
        dataset_files=files,
        results=results,
        metrics=metrics,
    )
    if args.out:
        _write_json(Path(args.out), report.to_dict())
    md = format_markdown_report(metrics, mode=args.mode)
    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    before = json.loads(Path(args.before).read_text(encoding="utf-8"))
    after = json.loads(Path(args.after).read_text(encoding="utf-8"))
    delta = diff_reports(before, after)
    print(json.dumps(delta, indent=2, ensure_ascii=False))
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    report = BenchmarkReport.from_dict(raw)
    pareto = sweep_policy_thresholds(report.results)[: args.top]
    payload = [c.to_dict() for c in pareto]
    if args.out:
        _write_json(Path(args.out), {"pareto_candidates": payload})
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.runner",
        description="QA benchmark & threshold calibration runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate JSONL dataset schema and invariants.")
    p_val.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR))
    p_val.set_defaults(func=_cmd_validate)

    p_eval = sub.add_parser("eval", help="Run QA engine against the benchmark dataset.")
    p_eval.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR))
    p_eval.add_argument("--mode", choices=("deterministic", "full"), default="deterministic")
    p_eval.add_argument("--eval-repair", action="store_true")
    p_eval.add_argument("--cache", default=str(DEFAULT_CACHE_PATH))
    p_eval.add_argument("--no-cache", action="store_true")
    p_eval.add_argument("--out", default="")
    p_eval.add_argument("--md-out", default="")
    p_eval.add_argument("--model", default=None, help="LLM model for --mode full semantic judge.")
    p_eval.add_argument("--strong-model", default=None, help="Strong LLM model for --mode full semantic judge.")
    p_eval.add_argument("--provider", choices=("openai", "openrouter"), default=None)
    p_eval.add_argument("--base-url", default=None)
    p_eval.add_argument("--reverse-translation", action="store_true")
    p_eval.add_argument("--semantic-evaluate-all", action="store_true")
    p_eval.add_argument(
        "--analyzer",
        choices=("auto", "huspacy", "deterministic"),
        default="auto",
        help="Hungarian morphological analyzer backend (default: auto).",
    )
    p_eval.add_argument(
        "--huspacy-model",
        default="hu_core_news_lg",
        help="HuSpaCy model name when --analyzer is auto or huspacy.",
    )
    p_eval.set_defaults(func=_cmd_eval)

    p_diff = sub.add_parser("diff", help="Diff two JSON benchmark reports.")
    p_diff.add_argument("before")
    p_diff.add_argument("after")
    p_diff.set_defaults(func=_cmd_diff)

    p_sweep = sub.add_parser("sweep", help="Grid-search QualityPolicy thresholds on cached results.")
    p_sweep.add_argument("--input", required=True)
    p_sweep.add_argument("--top", type=int, default=10)
    p_sweep.add_argument("--out", default="")
    p_sweep.set_defaults(func=_cmd_sweep)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
