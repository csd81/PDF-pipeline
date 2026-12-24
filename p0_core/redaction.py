"""Secret-aware redaction for configuration fingerprints and diagnostics.

Configuration values under credential-like keys must never be persisted,
hashed verbatim, logged or echoed in error paths. Redaction is deliberately
structural (key based) and fail-closed for objects it cannot inspect safely:
unknown objects are represented by their type identity rather than ``repr``.
"""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import Any

REDACTED = "<redacted>"

_SECRET_KEY_FRAGMENTS = (
    "password",
    "passwd",
    "pwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "access_key",
    "private_key",
    "credential",
    "authorization",
    "cookie",
    "session_key",
    "client_key",
)


_USAGE_METRIC_KEYS = frozenset({
    "tokens",
    "token_count",
    "token_usage",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "max_tokens",
    "llm_max_output_tokens",
    "estimated_input_tokens",
})


def is_secret_key(key: Any) -> bool:
    """Return True when a configuration/metadata key names sensitive data."""
    normalized = str(key).strip().lower().replace("-", "_").replace(" ", "_")
    if not normalized:
        return False
    if normalized in _USAGE_METRIC_KEYS:
        # Token-count usage metrics are not credentials and must remain intact
        # for accounting/log inspection.
        return False
    return any(fragment in normalized for fragment in _SECRET_KEY_FRAGMENTS)


def redact_value(value: Any) -> Any:
    """Return a JSON-compatible copy with credential-like values removed."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, functools.partial):
        return {
            "__partial__": redact_value(value.func),
            "args": [REDACTED for _ in value.args],
            "keywords": {
                str(key): REDACTED for key in sorted(value.keywords or {}, key=str)
            },
        }
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key in sorted(value, key=str):
            name = str(key)
            result[name] = REDACTED if is_secret_key(name) else redact_value(value[key])
        return result
    if isinstance(value, (list, tuple)):
        return [redact_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [redact_value(item) for item in sorted(value, key=lambda item: str(item))]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes_length__": len(bytes(value))}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields: dict[str, Any] = {}
        for item in dataclasses.fields(value):
            fields[item.name] = (
                REDACTED if is_secret_key(item.name)
                else redact_value(getattr(value, item.name))
            )
        return {
            "__dataclass__": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": fields,
        }
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, dict) and type(value).__module__ == "types":
        return {
            "__namespace__": f"{type(value).__module__}.{type(value).__qualname__}",
            "attributes": {
                str(key): (
                    REDACTED if is_secret_key(key) else redact_value(item)
                )
                for key, item in sorted(attributes.items(), key=lambda pair: str(pair[0]))
            },
        }
    return {
        "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
    }


def redact_structure(value: Any, secret_values: list[str] | tuple[str, ...] = ()) -> Any:
    """Recursively redact known secret text in diagnostic structures."""
    if isinstance(value, Mapping):
        return {str(key): redact_structure(item, secret_values) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_structure(item, secret_values) for item in value]
    if isinstance(value, str):
        return redact_text(value, secret_values)
    return value


def collect_secret_values(value: Any) -> list[str]:
    """Collect scalar values stored under sensitive keys for text redaction."""
    collected: list[str] = []

    def visit(item: Any, *, secret: bool) -> None:
        if isinstance(item, functools.partial):
            for nested in item.args:
                visit(nested, secret=True)
            for nested in (item.keywords or {}).values():
                visit(nested, secret=True)
            return
        if isinstance(item, Mapping):
            for key, nested in item.items():
                visit(nested, secret=secret or is_secret_key(key))
            return
        if isinstance(item, (list, tuple, set, frozenset)):
            for nested in item:
                visit(nested, secret=secret)
            return
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            for field in dataclasses.fields(item):
                visit(getattr(item, field.name), secret=secret or is_secret_key(field.name))
            return
        attributes = getattr(item, "__dict__", None)
        if isinstance(attributes, dict) and type(item).__module__ == "types":
            for key, nested in attributes.items():
                visit(nested, secret=secret or is_secret_key(key))
            return
        if secret and isinstance(item, (str, int, float)) and not isinstance(item, bool):
            text = str(item)
            if text:
                collected.append(text)

    visit(value, secret=False)
    # Longest first so prefixes cannot partially mask longer credentials.
    return sorted(set(collected), key=len, reverse=True)


def redact_text(text: str, secret_values: list[str] | tuple[str, ...] = ()) -> str:
    """Replace any known secret value occurrences in a diagnostic string."""
    if not text or not secret_values:
        return text
    result = str(text)
    for value in sorted((str(v) for v in secret_values if str(v)), key=len, reverse=True):
        result = result.replace(value, REDACTED)
    return result
