"""Thread- and process-safe path locks backed by ``filelock``."""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock

_LOCKS: dict[str, FileLock] = {}
_LOCKS_GUARD = threading.Lock()


def path_lock(path: Path | str) -> FileLock:
    """Return the shared reentrant lock for a filesystem path or logical key."""
    key = str(Path(path).resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock_file = Path(key + ".lock")
            try:
                lock_file.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise RuntimeError(f"lockfile_open_failed: {lock_file}") from exc
            lock = FileLock(str(lock_file))
            _LOCKS[key] = lock
        return lock


@contextmanager
def locked_path(path: Path | str) -> Iterator[None]:
    """Serialize access to a shared path across threads and processes."""
    with path_lock(path):
        yield


__all__ = ["locked_path", "path_lock"]
