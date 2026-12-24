"""Filesystem capacity preflight helpers."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

from p0_core.errors import InsufficientDiskSpaceError

DEFAULT_WRITE_SAFETY_BYTES = 0


def _existing_ancestor(path: Path) -> Path:
    candidate = path
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent
    return candidate


def disk_capacity_status(path: Path | str, *, disk_usage_fn: Callable[[Path], Any] | None = None) -> dict[str, int]:
    """Return free/used/total bytes for the filesystem containing path."""
    target = Path(path)
    anchor = target if target.is_dir() else _existing_ancestor(target)
    usage = (disk_usage_fn or shutil.disk_usage)(anchor)
    if isinstance(usage, dict):
        total = int(usage.get("total") or usage.get("total_bytes") or 0)
        used = int(usage.get("used") or usage.get("used_bytes") or 0)
        free = int(usage.get("free") or usage.get("free_bytes") or 0)
    else:
        total = int(usage[0])
        used = int(usage[1])
        free = int(usage[2])
    return {"total_bytes": total, "used_bytes": used, "free_bytes": free}


def ensure_disk_capacity(path: Path | str, required_bytes: int = 0, *, safety_bytes: int = DEFAULT_WRITE_SAFETY_BYTES,
                         disk_usage_fn: Callable[[Path], Any] | None = None) -> dict[str, int]:
    """Raise InsufficientDiskSpaceError unless the write fits free space."""
    required = max(0, int(required_bytes))
    safety = max(0, int(safety_bytes))
    status = disk_capacity_status(path, disk_usage_fn=disk_usage_fn)
    available = status["free_bytes"]
    if available < required + safety:
        raise InsufficientDiskSpaceError(
            f"Insufficient free disk space: need {required + safety} bytes, have {available}",
            required_bytes=required + safety, available_bytes=available, path=str(path),
        )
    return status


__all__ = ["DEFAULT_WRITE_SAFETY_BYTES", "disk_capacity_status", "ensure_disk_capacity"]
