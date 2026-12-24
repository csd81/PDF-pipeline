"""Simple append-only JSONL run logger (replaces dual SQLite+outbox bloat)."""
from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from p0_core.concurrency import locked_path
from p0_core.redaction import is_secret_key, redact_text, REDACTED


def _sanitize(value: Any, secret_values: tuple[str, ...] = ()) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): (REDACTED if is_secret_key(str(k)) else _sanitize(v, secret_values))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize(v, secret_values) for v in value]
    if isinstance(value, str):
        return redact_text(value, secret_values)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_text(str(value), secret_values)


def append_event(logs_dir: Path | str, event: Mapping[str, Any], *,
                 secret_values: list[str] | tuple[str, ...] = ()) -> None:
    log_file = Path(logs_dir) / "run.jsonl"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    secrets = tuple(str(v) for v in secret_values if str(v))
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_sanitize(dict(event), secrets),
    }
    line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    with locked_path(log_file):
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(line)
