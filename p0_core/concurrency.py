"""Thread- and process-safe locks for shared p0_core registries and manifests."""
from __future__ import annotations

import os
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

try:  # pragma: no cover - platform dependent
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]
try:  # pragma: no cover - platform dependent
    import msvcrt
except ImportError:  # pragma: no cover
    msvcrt = None  # type: ignore[assignment]

_CREATE_GUARD = threading.Lock()
_LOCKS: "weakref.WeakValueDictionary[str, _PathLock]" = weakref.WeakValueDictionary()


class _PathLock:
    """Reentrant per-path lock combining an in-process RLock and flock."""

    def __init__(self, key: str) -> None:
        self.path = Path(key)
        self._thread_lock = threading.RLock()
        self._local = threading.local()

    @contextmanager
    def acquire(self) -> Iterator[None]:
        # The RLock serializes threads; reentrant entry by the owning thread is
        # tracked separately so nested acquisition does not re-open the lockfile.
        with self._thread_lock:
            depth = int(getattr(self._local, "depth", 0))
            handle = getattr(self._local, "handle", None)
            if depth == 0:
                if fcntl is None and msvcrt is None:
                    raise RuntimeError("cross_process_lock_unavailable")
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    handle = self.path.open("a+")
                except OSError as exc:
                    raise RuntimeError(f"lockfile_open_failed: {self.path}") from exc
                try:
                    if fcntl is not None:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                    else:  # pragma: no cover - Windows fallback
                        handle.seek(0, os.SEEK_END)
                        if handle.tell() == 0:
                            handle.write("\0")
                            handle.flush()
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                except OSError as exc:
                    try:
                        handle.close()
                    except OSError:
                        pass
                    raise RuntimeError(f"cross_process_lock_failed: {self.path}") from exc
                self._local.handle = handle
            self._local.depth = depth + 1
            try:
                yield
            finally:
                remaining = int(getattr(self._local, "depth", 1)) - 1
                self._local.depth = remaining
                if remaining == 0:
                    handle = getattr(self._local, "handle", None)
                    self._local.handle = None
                    if handle is not None:
                        try:
                            if fcntl is not None:
                                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                            elif msvcrt is not None:  # pragma: no cover - Windows fallback
                                handle.seek(0)
                                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
                        try:
                            handle.close()
                        except OSError:
                            pass

    def __enter__(self) -> "_PathLock":
        cm = self.acquire()
        cm.__enter__()
        stack = getattr(self._local, "cm_stack", None)
        if stack is None:
            stack = []
            self._local.cm_stack = stack
        stack.append(cm)
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        stack = getattr(self._local, "cm_stack", None)
        cm = stack.pop() if stack else None
        if cm is not None:
            return bool(cm.__exit__(exc_type, exc, tb))
        return False


def path_lock(path: Path | str) -> _PathLock:
    """Return the shared lock object for a filesystem path or logical key."""
    key = str(Path(path).resolve())
    with _CREATE_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = _PathLock(key + ".lock")
            _LOCKS[key] = lock
        return lock


@contextmanager
def locked_path(path: Path | str) -> Iterator[None]:
    """Serialize access to a shared path across threads and processes."""
    with path_lock(path).acquire():
        yield


__all__ = ["locked_path", "path_lock"]
