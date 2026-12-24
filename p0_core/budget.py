"""API usage aggregation, cost validation, and pre-call budget admission."""
from __future__ import annotations

import re

import json
import math
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from p0_core.config import BudgetConfig, ProviderConfig
from p0_core.errors import BudgetExceededError, ConfigurationError
from p0_core.run_log import append_event

_BUDGET_CONDITION = threading.Condition()
_BUDGET_INFLIGHT: dict[tuple[str, str], float] = {}
_BUDGET_ESTIMATE: dict[tuple[str, str], float] = {}
_BUDGET_PROBE: set[tuple[str, str]] = set()
_BUDGET_BLOCKED: set[tuple[str, str]] = set()
_BUDGET_SPENT: dict[tuple[str, str], float] = {}
_BUDGET_LEDGER: dict[tuple[str, str], tuple[int, float, bool]] = {}


def logs_dir(project: Path | str) -> Path:
    return Path(project) / "project" / "logs"


def budget_key(project: Path | str, config: Mapping[str, Any]) -> tuple[str, str]:
    return (str(Path(project).resolve()), str(config.get("run_id") or ""))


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


def aggregate_api_usage(project: Path | str, run_id: str | None = None) -> dict[str, Any]:
    """Aggregate api_call events from project/logs/run.jsonl."""
    log_path = logs_dir(project) / "run.jsonl"
    summary: dict[str, Any] = {
        "provider_calls": 0,
        "cache_hits": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
        "total_latency_s": 0.0,
        "cost_unknown_calls": 0,
        "unknown_cost_calls": 0,
        "by_phase": {},
        "by_provider": {},
    }
    if not log_path.is_file():
        return summary

    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") != "api_call":
            continue
        if run_id and event.get("run_id") != run_id:
            continue

        try:
            in_tok = int(event.get("input_tokens") or 0)
            out_tok = int(event.get("output_tokens") or 0)
            tot_tok = int(event.get("total_tokens") or (in_tok + out_tok))
            cost = float(event.get("cost_usd") or 0.0)
            lat = float(event.get("latency_s") or 0.0)
        except (TypeError, ValueError):
            continue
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
        summary["total_latency_s"] = round(summary["total_latency_s"] + lat, 4)
        if cost_unknown:
            summary["cost_unknown_calls"] += 1
            summary["unknown_cost_calls"] += 1

        p_bucket = summary["by_phase"].setdefault(
            phase, {"calls": 0, "tokens": 0, "cost_usd": 0.0, "cache_hits": 0,
                    "cost_unknown_calls": 0},
        )
        p_bucket["calls"] += 1
        p_bucket["tokens"] += tot_tok
        p_bucket["cost_usd"] = round(p_bucket["cost_usd"] + cost, 12)
        p_bucket["cache_hits"] += 1 if cache_hit else 0
        if cost_unknown:
            p_bucket["cost_unknown_calls"] += 1

        prov_bucket = summary["by_provider"].setdefault(
            provider, {"calls": 0, "tokens": 0, "cost_usd": 0.0, "cost_unknown_calls": 0}
        )
        prov_bucket["calls"] += 1
        prov_bucket["tokens"] += tot_tok
        prov_bucket["cost_usd"] = round(prov_bucket["cost_usd"] + cost, 12)
        if cost_unknown:
            prov_bucket["cost_unknown_calls"] += 1

    return summary


def record_api_call(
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
    cache_key = budget_key(project, {"run_id": run_id})
    with _BUDGET_CONDITION:
        append_event(logs_dir(project), event, secret_values=secret_values)
        if validated_cost is not None and cache_key in _BUDGET_SPENT:
            _BUDGET_SPENT[cache_key] = round(_BUDGET_SPENT[cache_key] + validated_cost, 12)
    if budget_usd is not None:
        if not math.isfinite(float(budget_usd)):
            raise ConfigurationError("invalid_budget_usd")
        spent = budget_spent(project, str(run_id or ""))
        if spent > float(budget_usd):
            raise BudgetExceededError(
                f"API cost ${spent:.4f} exceeded budget ceiling ${float(budget_usd):.4f}"
            )
    return event


def estimate_call_cost(config: Mapping[str, Any]) -> float | None:
    budget = BudgetConfig.from_mapping(config)
    if budget.estimated_call_cost_usd is not None:
        retries = ProviderConfig.from_mapping(config).max_retries
        return max(0.0, budget.estimated_call_cost_usd) * (1 + retries)
    pricing = budget.pricing
    max_out = budget.max_output_tokens
    if max_out is not None and pricing is not None:
        if "input" not in pricing or "output" not in pricing:
            return None
        try:
            out_rate = float(pricing.get("output"))
            in_rate = float(pricing.get("input"))
            if not (math.isfinite(out_rate) and math.isfinite(in_rate)) or out_rate < 0 or in_rate < 0:
                return None
            est_in = budget.estimated_input_tokens if budget.estimated_input_tokens is not None else float(max_out)
            retries = ProviderConfig.from_mapping(config).max_retries
            estimated = ((est_in * in_rate) + (float(max_out) * out_rate)) / 1e6 * (1 + retries)
            return estimated if math.isfinite(estimated) and estimated >= 0 else None
        except (TypeError, ValueError):
            return None
    return None


_DATA_IMAGE_RE = re.compile(r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]+")


def with_request_estimate(config: Mapping[str, Any], args: tuple[Any, ...]) -> Mapping[str, Any]:
    if config.get("estimated_input_tokens") not in (None, ""):
        return config
    try:
        serialized = json.dumps(args, ensure_ascii=False, default=str)
        scrubbed = _DATA_IMAGE_RE.sub("<image>", serialized)
        # Conservative byte bound plus reserve for hidden system prompts; image
        # payloads additionally carry a conservative per-image reserve.
        tokens = max(1, len(scrubbed.encode("utf-8")) + 512)
        if "snapshot_path" in serialized or "image_url" in serialized or "<image>" in scrubbed:
            tokens += 2048
    except (TypeError, ValueError):
        return config
    return {**dict(config), "estimated_input_tokens": tokens}


def budget_spent(project: Path | str, run_id: str) -> float:
    key = budget_key(project, {"run_id": run_id})
    with _BUDGET_CONDITION:
        if key in _BUDGET_SPENT:
            return _BUDGET_SPENT[key]
    usage = aggregate_api_usage(project, run_id=run_id)
    spent = float(usage.get("total_cost_usd") or 0.0)
    with _BUDGET_CONDITION:
        _BUDGET_SPENT.setdefault(key, spent)
        return _BUDGET_SPENT[key]


def budget_ledger(project: Path | str, run_id: str) -> tuple[float, bool]:
    """Read persisted unresolved reservations and blocked-probe markers incrementally."""
    log_path = logs_dir(project) / "run.jsonl"
    key = budget_key(project, {"run_id": run_id})
    with _BUDGET_CONDITION:
        offset, reserved, blocked = _BUDGET_LEDGER.get(key, (0, 0.0, False))
        if not log_path.is_file():
            _BUDGET_LEDGER.pop(key, None)
            return 0.0, False
        try:
            with log_path.open("rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                if size < offset:
                    offset, reserved, blocked = 0, 0.0, False
                if size == offset:
                    return round(reserved, 12), blocked
                handle.seek(offset)
                data = handle.read(size - offset)
        except OSError:
            return round(reserved, 12), blocked
        # Only consume complete lines; a concurrent append may be partial.
        complete_end = data.rfind(b"\n")
        if complete_end < 0:
            return round(reserved, 12), blocked
        chunk = data[: complete_end + 1]
        target_run = str(run_id or "")
        for line in chunk.decode("utf-8", "replace").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if str(event.get("run_id") or "") != target_run:
                continue
            if event.get("event") == "budget_reservation":
                try:
                    amount = float(event.get("reservation_usd") or 0.0)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(amount) and amount > 0:
                    reserved += amount
            elif event.get("event") == "budget_blocked":
                blocked = True
        _BUDGET_LEDGER[key] = (offset + len(chunk), reserved, blocked)
        return round(reserved, 12), blocked


def _persist_budget_event(key: tuple[str, str], event_name: str, **fields: Any) -> None:
    append_event(logs_dir(key[0]), {
        "event": event_name, "run_id": key[1], **fields,
    })


def budget_before(project: Path | str, config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Lightweight pre-call budget admission with a single first-call probe.

    The first budgeted call probes actual cost; concurrent callers wait until
    that probe records its cost, then use that cost as their in-flight estimate.
    """
    budget_settings = BudgetConfig.from_mapping(config)
    budget = budget_settings.budget_usd
    if budget is None:
        if config.get("budget_usd") not in (None, ""):
            raise ConfigurationError("invalid_budget_usd")
        return None
    if budget <= 0:
        raise BudgetExceededError(f"API budget exhausted: budget ceiling ${budget:.4f}")
    key = budget_key(project, config)
    run_id = str(config.get("run_id") or "")
    with _BUDGET_CONDITION:
        while True:
            spent = budget_spent(project, run_id)
            if spent >= budget - 1e-9:
                raise BudgetExceededError(
                    f"API budget exhausted: spent ${spent:.4f}, budget ${budget:.4f}"
                )
            if key in _BUDGET_PROBE:
                _BUDGET_CONDITION.wait(timeout=0.5)
                continue
            ledger_reserved, ledger_blocked = budget_ledger(project, run_id)
            inflight = float(_BUDGET_INFLIGHT.get(key, 0.0))
            estimate = estimate_call_cost(config)
            if estimate is None:
                estimate = _BUDGET_ESTIMATE.get(key)
            if estimate is None:
                if spent + ledger_reserved + inflight >= budget - 1e-9:
                    raise BudgetExceededError(
                        f"API budget exhausted: no room for unestimated probe "
                        f"(spent ${spent:.4f}, reserved ${ledger_reserved + inflight:.4f}, budget ${budget:.4f})"
                    )
                if budget_settings.strict_budget_admission:
                    raise BudgetExceededError(
                        "API budget estimate missing: configure estimated_call_cost_usd "
                        "or llm_max_output_tokens + llm_pricing_usd_per_million"
                    )
                if key in _BUDGET_BLOCKED or ledger_blocked:
                    raise BudgetExceededError(
                        "API billing outcome unknown for previous probe; configure an estimate "
                        "before further budgeted requests"
                    )
                _BUDGET_PROBE.add(key)
                return {"key": key, "probe": True, "estimate": None, "budget": budget}
            if spent + ledger_reserved + inflight + estimate > budget + 1e-9:
                raise BudgetExceededError(
                    f"API budget admission exceeded: spent ${spent:.4f}, "
                    f"reserved ${ledger_reserved + inflight:.4f}, estimate ${estimate:.4f}, budget ${budget:.4f}"
                )
            _BUDGET_INFLIGHT[key] = inflight + estimate
            _BUDGET_BLOCKED.discard(key)
            return {
                "key": key, "probe": False, "estimate": estimate, "budget": budget,
                "max_retries": ProviderConfig.from_mapping(config).max_retries,
            }


def budget_after(ticket: dict[str, Any] | None, actual_cost: float | None,
                 attempts: int = 1) -> None:
    if not ticket:
        return
    key = ticket["key"]
    persist_event: tuple[str, dict[str, Any]] | None = None
    with _BUDGET_CONDITION:
        if ticket.get("probe"):
            _BUDGET_PROBE.discard(key)
            if actual_cost is not None:
                _BUDGET_ESTIMATE[key] = max(0.0, float(actual_cost))
                _BUDGET_BLOCKED.discard(key)
            else:
                # No estimate and no billing result: do not allow another probe.
                _BUDGET_BLOCKED.add(key)
                persist_event = ("budget_blocked", {})
        else:
            estimate = float(ticket.get("estimate") or 0.0)
            active_before = float(_BUDGET_INFLIGHT.get(key, 0.0))
            active_after = max(0.0, active_before - estimate)
            if active_after:
                _BUDGET_INFLIGHT[key] = active_after
            else:
                _BUDGET_INFLIGHT.pop(key, None)
            if actual_cost is None:
                # Unknown billing outcome: keep the full estimate as a persisted reservation.
                if estimate > 0:
                    persist_event = ("budget_reservation", {
                        "reservation_usd": estimate, "reason": "unknown_cost",
                    })
            else:
                max_retries = max(0, int(ticket.get("max_retries") or 0))
                retry_reserve = 0.0
                if attempts > 1 and max_retries > 0:
                    retry_reserve = estimate * float(attempts - 1) / float(1 + max_retries)
                if retry_reserve > 0:
                    persist_event = ("budget_reservation", {
                        "reservation_usd": retry_reserve, "reason": "retry_uncertain",
                    })
        if persist_event is not None:
            _persist_budget_event(key, persist_event[0], **persist_event[1])
        _BUDGET_CONDITION.notify_all()


__all__ = [
    "aggregate_api_usage",
    "budget_after",
    "budget_before",
    "budget_key",
    "budget_ledger",
    "budget_spent",
    "estimate_call_cost",
    "logs_dir",
    "record_api_call",
    "validate_provider_cost",
    "with_request_estimate",
]
