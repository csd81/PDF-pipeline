"""Optional progress reporting helpers for long-running phases and UI jobs."""
from __future__ import annotations

from collections.abc import Callable

ProgressCallback = Callable[[str], None]


def notify_progress(callback: ProgressCallback | None, message: str) -> None:
    """Invoke a progress callback without letting reporter failures abort work."""
    if not callable(callback):
        return
    try:
        callback(str(message))
    except Exception:  # noqa: BLE001 - progress reporting must not break pipeline
        return


__all__ = ["ProgressCallback", "notify_progress"]
