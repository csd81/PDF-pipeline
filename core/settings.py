"""Shared JSON default settings loaded by CLI and web UI entrypoints."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.errors import ConfigurationError

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = REPO_ROOT / "settings.json"

# Accept concise CLI-style keys as well as canonical internal config keys.
_SETTING_ALIASES: dict[str, str] = {
    "model": "llm_model",
    "provider": "llm_provider",
    "base_url": "llm_base_url",
    "api": "llm_api",
    "api_key_env": "llm_api_key_env",
    "service_tier": "llm_service_tier",
    "effort": "llm_effort",
    "max_output_tokens": "llm_max_output_tokens",
    "strong_model": "llm_strong_model",
    "strong_provider": "llm_strong_provider",
    "strong_base_url": "llm_strong_base_url",
    "strong_api_key_env": "llm_strong_api_key_env",
    "strong_api": "llm_strong_api",
    "source_lang": "source_language",
    "target_lang": "target_language",
}


def normalize_settings(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return canonical settings keys while preserving server-only settings."""
    normalized: dict[str, Any] = {}
    for raw_key, value in raw.items():
        key = str(raw_key).strip()
        if not key or key.startswith("_"):
            continue
        canonical = _SETTING_ALIASES.get(key, key)
        if key in _SETTING_ALIASES and canonical in normalized:
            # Canonical config key already present takes precedence over an alias.
            continue
        normalized[canonical] = value
    return normalized


def settings_path(path: Path | str | None = None) -> Path:
    if path is not None:
        return Path(path)
    override = os.environ.get("PIPELINE_SETTINGS_FILE")
    return Path(override) if override else DEFAULT_SETTINGS_PATH


def load_settings(path: Path | str | None = None) -> dict[str, Any]:
    """Load the shared settings JSON; missing files yield an empty mapping."""
    target = settings_path(path)
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"invalid_settings_file: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigurationError("settings_file_must_be_json_object")
    return normalize_settings(raw)


__all__ = [
    "DEFAULT_SETTINGS_PATH",
    "REPO_ROOT",
    "load_settings",
    "normalize_settings",
    "settings_path",
]
