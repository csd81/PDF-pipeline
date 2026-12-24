"""Backwards-compatible facade re-exporting budget and execution helpers."""
from __future__ import annotations

from p0_core.budget import (  # noqa: F401
    _BUDGET_BLOCKED,
    _BUDGET_CONDITION,
    _BUDGET_ESTIMATE,
    _BUDGET_INFLIGHT,
    _BUDGET_LEDGER,
    _BUDGET_PROBE,
    _BUDGET_SPENT,
    aggregate_api_usage,
    budget_after as _budget_after,
    budget_before as _budget_before,
    budget_key as _budget_key,
    budget_ledger as _budget_ledger,
    budget_spent as _budget_spent,
    estimate_call_cost as _estimate_call_cost,
    logs_dir as _logs_dir,
    record_api_call,
    validate_provider_cost as _validate_provider_cost,
    with_request_estimate as _with_request_estimate,
)
from p0_core.execution import (  # noqa: F401
    DEFAULT_MAX_WORKERS,
    _TRANSIENT_CODES,
    _is_transient,
    call_with_policy as _call_with_policy,
    invoke_tracked_callable,
    invoke_tracked_mapping,
    release_run_api_semaphore,
    run_bounded,
)

__all__ = [
    "DEFAULT_MAX_WORKERS",
    "aggregate_api_usage",
    "invoke_tracked_callable",
    "invoke_tracked_mapping",
    "record_api_call",
    "release_run_api_semaphore",
    "run_bounded",
]
