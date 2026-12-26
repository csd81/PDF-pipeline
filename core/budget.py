"""API usage aggregation, cost validation, and spend-ceiling enforcement."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.config import BudgetConfig
from core.errors import BudgetExceededError, ConfigurationError
from core.run_log import append_event


def logs_dir(project: Path | str) -> Path:
    return Path(project) / "project" / "logs"


def validate_provider_cost(raw: Any) -> float | None:
    """Return a validated cost, or None when billing metadata is absent."""
    if raw is None:
        return None
    try:
        cost = float(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError("invalid_provider_cost") from exc
    if not math.isfinite(cost) or cost < 0:
        raise ConfigurationError("invalid_provider_cost")
    return cost


def _parse_api_event(line: str, run_id: str | None) -> dict[str, Any] | None:
    if not line.strip():
        return None
    try:
        event = json.loads(line)
    except ValueError:
        return None
    valid = isinstance(event, dict) and event.get("event") == "api_call"
    if valid and run_id and event.get("run_id") != run_id:
        valid = False
    return event if valid else None


def _event_numbers(event: Mapping[str, Any]) -> tuple[int, int, int, float, float] | None:
    try:
        in_tok = int(event.get("input_tokens") or 0)
        out_tok = int(event.get("output_tokens") or 0)
        tot_tok = int(event.get("total_tokens") or (in_tok + out_tok))
        cost = float(event.get("cost_usd") or 0.0)
        latency = float(event.get("latency_s") or 0.0)
    except (TypeError, ValueError):
        return None
    return in_tok, out_tok, tot_tok, cost, latency


def _update_bucket(
    bucket: dict[str, Any], tokens: int, cost: float, cache_hit: bool, cost_unknown: bool,
) -> None:
    bucket["calls"] += 1
    bucket["tokens"] += tokens
    bucket["cost_usd"] = round(bucket["cost_usd"] + cost, 12)
    if "cache_hits" in bucket:
        bucket["cache_hits"] += 1 if cache_hit else 0
    if cost_unknown:
        bucket["cost_unknown_calls"] += 1


def aggregate_api_usage(project: Path | str, run_id: str | None = None) -> dict[str, Any]:
    """Aggregate api_call events from project/logs/run.jsonl."""
    summary: dict[str, Any] = {
        "provider_calls": 0,
        "cache_hits": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
        "total_latency_s": 0.0,
        "cost_unknown_calls": 0,
        "by_phase": {},
        "by_provider": {},
    }
    log_path = logs_dir(project) / "run.jsonl"
    if not log_path.is_file():
        return summary

    for line in log_path.read_text(encoding="utf-8").splitlines():
        event = _parse_api_event(line, run_id)
        if event is None:
            continue
        numbers = _event_numbers(event)
        if numbers is None:
            continue
        in_tok, out_tok, tot_tok, cost, latency = numbers
        cache_hit = bool(event.get("cache_hit", False))
        cost_unknown = bool(event.get("cost_unknown", event.get("cost_usd") is None))
        phase = str(event.get("phase") or "unknown")
        provider = str(event.get("provider") or "callable")

        summary["provider_calls"] += 1
        summary["cache_hits"] += 1 if cache_hit else 0
        summary["input_tokens"] += in_tok
        summary["output_tokens"] += out_tok
        summary["total_tokens"] += tot_tok
        summary["total_cost_usd"] = round(summary["total_cost_usd"] + cost, 12)
        summary["total_latency_s"] = round(summary["total_latency_s"] + latency, 4)
        if cost_unknown:
            summary["cost_unknown_calls"] += 1

        p_bucket = summary["by_phase"].setdefault(
            phase, {"calls": 0, "tokens": 0, "cost_usd": 0.0, "cache_hits": 0,
                    "cost_unknown_calls": 0},
        )
        _update_bucket(p_bucket, tot_tok, cost, cache_hit, cost_unknown)
        prov_bucket = summary["by_provider"].setdefault(
            provider, {"calls": 0, "tokens": 0, "cost_usd": 0.0, "cost_unknown_calls": 0}
        )
        _update_bucket(prov_bucket, tot_tok, cost, cache_hit, cost_unknown)

    return summary


def record_api_call(  # noqa: PLR0913
    project: Path | str,
    *,
    phase: str,
    run_id: str | None = None,
    provider: str = "callable",
    model: str = "custom",
    prompt_version: str = "v1",
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float | None = 0.0,
    latency_s: float = 0.0,
    cache_hit: bool = False,
    budget_usd: float | None = None,
    attempts: int = 1,
    source_language: str = "",
    target_language: str = "",
    secret_values: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Record a single provider call event and enforce optional budget ceiling."""
    validated_cost = validate_provider_cost(cost_usd)
    event = {
        "event": "api_call",
        "phase": phase,
        "run_id": str(run_id or ""),
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": int(input_tokens) + int(output_tokens),
        "cost_usd": round(validated_cost, 12) if validated_cost is not None else None,
        "cost_unknown": validated_cost is None,
        "latency_s": round(float(latency_s), 4),
        "cache_hit": bool(cache_hit),
        "attempts": int(attempts),
        "source_language": str(source_language or ""),
        "target_language": str(target_language or ""),
    }
    append_event(logs_dir(project), event, secret_values=secret_values)
    if budget_usd is not None:
        if not math.isfinite(float(budget_usd)):
            raise ConfigurationError("invalid_budget_usd")
        spent = budget_spent(project, str(run_id or "") or None)
        if spent > float(budget_usd):
            raise BudgetExceededError(
                f"API cost ${spent:.4f} exceeded budget ceiling ${float(budget_usd):.4f}"
            )
    return event


def budget_spent(project: Path | str, run_id: str | None = None) -> float:
    usage = aggregate_api_usage(project, run_id=run_id)
    return float(usage.get("total_cost_usd") or 0.0)


def budget_before(project: Path | str, config: Mapping[str, Any]) -> None:
    """Fail closed before calling a provider if cumulative spend has reached budget_usd."""
    budget = BudgetConfig.from_mapping(config).budget_usd
    if budget is None:
        if config.get("budget_usd") not in (None, ""):
            raise ConfigurationError("invalid_budget_usd")
        return
    if budget <= 0:
        raise BudgetExceededError(f"API budget exhausted: budget ceiling ${budget:.4f}")
    run_id = str(config.get("run_id") or "") or None
    spent = budget_spent(project, run_id)
    if spent >= budget - 1e-9:
        raise BudgetExceededError(
            f"API budget exhausted: spent ${spent:.4f}, budget ${budget:.4f}"
        )


__all__ = [
    "aggregate_api_usage",
    "budget_before",
    "budget_spent",
    "logs_dir",
    "record_api_call",
    "validate_provider_cost",
]
