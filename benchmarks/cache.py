"""JSON-file cache for benchmark case evaluations (zero-dependency re-runs & sweeps)."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

from core.concurrency import locked_path
from core.io_utils import read_json, write_json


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
    """Persistent JSON dictionary cache for serialized CaseRunResult payloads."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict[str, Any]:
        if not self._db_path.is_file():
            return {}
        try:
            data = read_json(self._db_path)
        except (OSError, ValueError):
            return {}
        return dict(data) if isinstance(data, dict) else {}

    def _save(self, data: dict[str, Any]) -> None:
        write_json(self._db_path, data, compact=True)

    def get(self, cache_key: str) -> dict[str, Any] | None:
        entry = self._load().get(cache_key)
        if isinstance(entry, dict) and isinstance(entry.get("payload"), dict):
            return entry["payload"]
        return None

    def put(self, cache_key: str, payload: dict[str, Any]) -> None:
        with locked_path(self._db_path):
            data = self._load()
            data[cache_key] = {
                "payload": payload,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self._save(data)

    def clear(self) -> int:
        with locked_path(self._db_path):
            data = self._load()
            count = len(data)
            if count:
                self._save({})
            elif not self._db_path.exists():
                self._save({})
            return count
