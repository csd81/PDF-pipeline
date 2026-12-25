"""Shared versioned canonical serialization and atomic I/O helpers.

All phases use this module for stable canonical hashes, SHA-256 byte/text
hashing, JSON reads and atomic staged writes. Canonical serialization is
versioned so hashes remain an explicit contract rather than accidental
`json.dumps` settings in one phase.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

CANONICAL_JSON_VERSION = 1
_FILE_HASH_CACHE_LIMIT = 4096
_FILE_HASH_CACHE: "OrderedDict[tuple[int, int, int, int, int], str]" = OrderedDict()
_FILE_HASH_CACHE_LOCK = threading.Lock()


def _stat_signature(stat_result: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        int(stat_result.st_dev),
        int(stat_result.st_ino),
        int(stat_result.st_size),
        int(stat_result.st_mtime_ns),
        int(stat_result.st_ctime_ns),
    )


def clear_file_hash_cache() -> None:
    """Drop memoized file digests (primarily for isolated tests/tools)."""
    with _FILE_HASH_CACHE_LOCK:
        _FILE_HASH_CACHE.clear()


def canonical_json_bytes(payload: Any, *, version: int = CANONICAL_JSON_VERSION) -> bytes:
    if version != CANONICAL_JSON_VERSION:
        raise ValueError(f"Unsupported canonical JSON version: {version!r}")
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def canonical_json_hash(payload: Any, *, version: int = CANONICAL_JSON_VERSION) -> str:
    return hashlib.sha256(canonical_json_bytes(payload, version=version)).hexdigest()


def canonical_json_text(payload: Any, *, version: int = CANONICAL_JSON_VERSION) -> str:
    return canonical_json_bytes(payload, version=version).decode("utf-8")


def sha256_bytes(data: bytes | bytearray | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    return hashlib.sha256(raw).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


class Sha256Hasher:
    """Incremental SHA-256 wrapper for streaming copy/extract operations."""

    __slots__ = ("_digest",)

    def __init__(self) -> None:
        self._digest = hashlib.sha256()

    def update(self, data: bytes | bytearray | memoryview) -> "Sha256Hasher":
        self._digest.update(data)
        return self

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def new_sha256_hasher() -> Sha256Hasher:
    return Sha256Hasher()


def sha256_file(
    path: Path | str,
    chunk_size: int = 1024 * 1024,
    *,
    use_cache: bool = True,
) -> str:
    """Return the SHA-256 of a file, reusing stat-bound verified digests.

    Cache entries are keyed by inode identity, size, mtime and ctime. Any
    external write or replacement therefore invalidates the cached digest and
    forces a fresh byte read; unchanged committed artifacts are not rehashed.
    """
    target = Path(path)
    try:
        before = target.stat()
    except OSError:
        raise
    signature = _stat_signature(before)
    if use_cache:
        with _FILE_HASH_CACHE_LOCK:
            cached = _FILE_HASH_CACHE.get(signature)
            if cached is not None:
                _FILE_HASH_CACHE.move_to_end(signature)
                return cached
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
        after = os.fstat(stream.fileno())
    value = digest.hexdigest()
    if use_cache and _stat_signature(after) == signature:
        with _FILE_HASH_CACHE_LOCK:
            _FILE_HASH_CACHE[signature] = value
            _FILE_HASH_CACHE.move_to_end(signature)
            while len(_FILE_HASH_CACHE) > _FILE_HASH_CACHE_LIMIT:
                _FILE_HASH_CACHE.popitem(last=False)
    return value


def write_bytes_atomic(path: Path | str, data: bytes) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        os.chmod(tmp, 0o644)
        with tmp.open("wb") as stream:
            stream.write(bytes(data))
            stream.flush()
            if not os.environ.get("PYTEST_CURRENT_TEST"):
                os.fsync(stream.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return target


def write_text_atomic(path: Path | str, text: str) -> Path:
    return write_bytes_atomic(path, str(text).encode("utf-8"))


def write_json(path: Path | str, payload: Any, *, compact: bool = True) -> Path:
    """Write a JSON artifact atomically, compact by default for machine output."""
    if compact:
        data = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    else:
        data = json.dumps(
            payload, ensure_ascii=False, indent=2, sort_keys=True
        ).encode("utf-8")
    return write_bytes_atomic(path, data)


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iter_jsonl_objects(path: Path | str) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON dict objects from a UTF-8 JSONL file, skipping blank/malformed lines."""
    target = Path(path)
    if not target.is_file():
        return
    try:
        with target.open("r", encoding="utf-8-sig") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield row
    except (OSError, UnicodeDecodeError):
        return


__all__ = [
    "CANONICAL_JSON_VERSION",
    "canonical_json_bytes",
    "canonical_json_hash",
    "canonical_json_text",
    "clear_file_hash_cache",
    "iter_jsonl_objects",
    "new_sha256_hasher",
    "read_json",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
    "write_bytes_atomic",
    "write_json",
    "write_text_atomic",
]
