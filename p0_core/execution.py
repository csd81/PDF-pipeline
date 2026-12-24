"""Timeout/retry execution, bounded concurrency, and tracked provider calls."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from p0_core.budget import (
    budget_after,
    budget_before,
    record_api_call,
    validate_provider_cost,
    with_request_estimate,
)
from p0_core.config import ProviderConfig
from p0_core.protocols import validate_text_provider_result
from p0_core.redaction import collect_secret_values

DEFAULT_MAX_WORKERS = 10
_TRANSIENT_CODES = frozenset({408, 429, 500, 502, 503, 504})

_API_SEMAPHORES_LOCK = threading.Lock()
_API_SEMAPHORES: dict[tuple[str, str, int], threading.BoundedSemaphore] = {}


def _api_semaphore(project: Path | str, config: Mapping[str, Any], max_workers: int) -> threading.BoundedSemaphore:
    """Return a shared per-(project, run_id, cap) semaphore limiting global API concurrency."""
    limit = max(1, int(max_workers or DEFAULT_MAX_WORKERS))
    key = (str(Path(project).resolve()), str(config.get("run_id") or ""), limit)
    with _API_SEMAPHORES_LOCK:
        sem = _API_SEMAPHORES.get(key)
        if sem is None:
            sem = threading.BoundedSemaphore(limit)
            _API_SEMAPHORES[key] = sem
        return sem


def release_run_api_semaphore(project: Path | str, run_id: str) -> None:
    """Drop cached semaphores for a completed orchestration run."""
    root = str(Path(project).resolve())
    target_run = str(run_id or "")
    with _API_SEMAPHORES_LOCK:
        stale = [k for k in _API_SEMAPHORES if k[0] == root and k[1] == target_run]
        for k in stale:
            _API_SEMAPHORES.pop(k, None)


def _is_transient(exc: BaseException) -> bool:
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(exc, "code", None)
    if isinstance(code, int) and code in _TRANSIENT_CODES:
        return True
    return isinstance(exc, (TimeoutError, ConnectionError))


def call_with_policy(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    timeout_s: float | None,
    max_retries: int,
    backoff_s: float,
) -> tuple[Any, int, float]:
    """Call a provider with optional timeout and transient-only retry/backoff."""
    started = time.monotonic()
    attempts = 0
    while True:
        attempts += 1
        timed_out = False
        try:
            if timeout_s is not None and timeout_s > 0:
                pool = ThreadPoolExecutor(max_workers=1)
                try:
                    raw = pool.submit(fn, *args).result(timeout=timeout_s)
                except TimeoutError:
                    timed_out = True
                    raise
                finally:
                    pool.shutdown(wait=False)
            else:
                raw = fn(*args)
            return raw, attempts, time.monotonic() - started
        except Exception as exc:  # noqa: BLE001 - provider boundary
            # A timed-out worker thread cannot be cancelled; retrying would
            # leave a duplicate provider call running in the background.
            if timed_out or attempts > max_retries or not _is_transient(exc):
                raise
            time.sleep(max(0.0, backoff_s) * (2 ** (attempts - 1)))


def _invoke_tracked(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    project: Path | str,
    phase: str,
    config: Mapping[str, Any],
    default_provider: str,
    default_model: str,
    prompt_version: str,
    extract_result: Callable[[Any], tuple[Any, Mapping[str, Any]]],
) -> Any:
    provider = ProviderConfig.from_mapping(config)
    timeout_raw = config.get("provider_timeout_s")
    timeout_s = provider.timeout_s if timeout_raw not in (None, "") else None
    with _api_semaphore(project, config, provider.max_workers):
        ticket = budget_before(project, with_request_estimate(config, args))
        actual_cost: float | None = None
        attempts = 1
        try:
            raw, attempts, latency_s = call_with_policy(
                fn, args, timeout_s=timeout_s, max_retries=provider.max_retries, backoff_s=provider.backoff_s,
            )
            value, usage = extract_result(raw)
            budget_raw = config.get("budget_usd")
            budget_usd = float(budget_raw) if budget_raw is not None else None
            actual_cost = validate_provider_cost(usage.get("cost_usd"))
            record_api_call(
                project,
                phase=phase,
                run_id=str(config.get("run_id") or ""),
                provider=str(usage.get("provider") or config.get("provider") or default_provider),
                model=str(usage.get("model") or config.get("model") or default_model),
                prompt_version=str(usage.get("prompt_version") or prompt_version),
                input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0),
                cost_usd=actual_cost,
                latency_s=float(usage.get("latency_s") or latency_s),
                cache_hit=bool(usage.get("cache_hit", False)),
                budget_usd=budget_usd,
                attempts=attempts,
                source_language=str(usage.get("source_language") or config.get("source_language") or ""),
                target_language=str(usage.get("target_language") or config.get("target_language") or ""),
                secret_values=collect_secret_values(config),
            )
            return value
        finally:
            budget_after(ticket, actual_cost, attempts)


def invoke_tracked_callable(
    fn: Callable[..., Any],
    *args: Any,
    project: Path | str,
    phase: str,
    config: Mapping[str, Any],
    default_provider: str = "callable",
    default_model: str = "custom",
    prompt_version: str = "v1",
) -> str:
    """Invoke a provider callable returning text and log its usage."""
    return _invoke_tracked(
        fn, args, project=project, phase=phase, config=config,
        default_provider=default_provider, default_model=default_model,
        prompt_version=prompt_version, extract_result=validate_text_provider_result,
    )


def invoke_tracked_mapping(
    fn: Callable[..., Any],
    *args: Any,
    project: Path | str,
    phase: str,
    config: Mapping[str, Any],
    default_provider: str = "callable",
    default_model: str = "custom",
    prompt_version: str = "v1",
) -> Any:
    """Invoke a provider callable returning a mapping and log its usage."""
    def _extract_mapping(raw: Any) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        if not isinstance(raw, Mapping):
            raise TypeError("provider_result_invalid_mapping")
        usage = raw.get("usage") if isinstance(raw.get("usage"), Mapping) else {}
        return raw, usage

    return _invoke_tracked(
        fn, args, project=project, phase=phase, config=config,
        default_provider=default_provider, default_model=default_model,
        prompt_version=prompt_version, extract_result=_extract_mapping,
    )


def run_bounded(func: Callable[..., Any], items: list[Any], max_workers: Any = None) -> list[Any]:
    """Bounded task submission with cancellation on first failure, preserving order."""
    if max_workers is None:
        max_workers = DEFAULT_MAX_WORKERS
    try:
        workers = max(1, int(max_workers))
    except (TypeError, ValueError):
        workers = DEFAULT_MAX_WORKERS
    if workers <= 1 or len(items) <= 1:
        return [func(item) for item in items]
    workers = min(workers, len(items))
    results: list[Any] = [None] * len(items)
    iterator = iter(enumerate(items))
    futures: dict[Any, int] = {}
    pool = ThreadPoolExecutor(max_workers=workers)

    def fill() -> None:
        while len(futures) < workers:
            try:
                index, item = next(iterator)
            except StopIteration:
                return
            futures[pool.submit(func, item)] = index

    try:
        fill()
        while futures:
            done, _ = wait(list(futures), return_when=FIRST_COMPLETED)
            error: BaseException | None = None
            for future in done:
                index = futures.pop(future)
                if future.cancelled():
                    continue
                try:
                    results[index] = future.result()
                except BaseException as exc:  # noqa: BLE001 - propagate first failure
                    error = exc
            if error is not None:
                for pending in list(futures):
                    pending.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                raise error
            fill()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return results


__all__ = [
    "DEFAULT_MAX_WORKERS",
    "call_with_policy",
    "invoke_tracked_callable",
    "invoke_tracked_mapping",
    "release_run_api_semaphore",
    "run_bounded",
]
