"""SQLite cache for benchmark case evaluations (zero-cost re-runs & sweeps)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def compute_cache_key(
    *,
    case_id: str,
    target_hu: str,
    mode: str,
    model_id: str,
    prompt_hash: str,
    policy_digest: str,
    analyzer_id: str = "deterministic",
) -> str:
    """Deterministic SHA-256 cache key scoped to content, model, prompt, policy, and analyzer."""
    payload = (
        f"{case_id}|{target_hu}|{mode}|{model_id}|{prompt_hash}|{policy_digest}|{analyzer_id}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class BenchmarkCache:
    """Persistent SQLite key-value store for serialized CaseRunResult payloads."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def get(self, cache_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM benchmark_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def put(self, cache_key: str, payload: dict[str, Any]) -> None:
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO benchmark_cache (cache_key, payload_json)
                VALUES (?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (cache_key, serialized),
            )

    def clear(self) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM benchmark_cache")
            return cursor.rowcount
