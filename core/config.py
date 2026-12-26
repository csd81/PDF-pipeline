"""Typed configuration groups shared by implementations, validation and fingerprints.

The pipeline still accepts plain mappings at its public boundaries; these
Pydantic v2 models define the single source of truth for defaults, validation,
and key names so phase code and resume fingerprints cannot drift apart.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict


def _coerce_finite_float(value: Any, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _coerce_int(value: Any, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and not math.isfinite(value):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() in {"1", "true", "yes", "on"}


OptionalFiniteFloat = Annotated[float | None, BeforeValidator(lambda v: _coerce_finite_float(v, None))]
OptionalInt = Annotated[int | None, BeforeValidator(lambda v: _coerce_int(v, None))]


class _FrozenConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", arbitrary_types_allowed=True)


class SemanticConfig(_FrozenConfig):
    min_length_ratio: float = 0.60
    max_length_ratio: float = 2.0
    similarity_threshold: float = 0.35
    sample_rate: float = 0.0
    evaluate_all: bool = False
    flag_untranslated_copy: bool = False
    reverse_translate_all: bool = True
    require_independent_semantic_qa: bool = True

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> SemanticConfig:
        return cls(
            min_length_ratio=_coerce_finite_float(config.get("semantic_min_length_ratio"), 0.60),
            max_length_ratio=_coerce_finite_float(config.get("semantic_max_length_ratio"), 2.0),
            similarity_threshold=_coerce_finite_float(config.get("semantic_similarity_threshold"), 0.35),
            sample_rate=max(0.0, min(1.0, _coerce_finite_float(config.get("semantic_sample_rate"), 0.0))),
            evaluate_all=_coerce_bool(config.get("semantic_evaluate_all"), False),
            flag_untranslated_copy=_coerce_bool(config.get("flag_untranslated_copy"), False),
            reverse_translate_all=_coerce_bool(config.get("reverse_translate_all"), True),
            require_independent_semantic_qa=_coerce_bool(
                config.get("require_independent_semantic_qa"), True
            ),
        )


SEMANTIC_CONFIG_KEYS: tuple[str, ...] = (
    "semantic_min_length_ratio", "semantic_max_length_ratio",
    "semantic_similarity_threshold", "semantic_sample_rate",
    "semantic_evaluate_all", "flag_untranslated_copy", "reverse_translate_all",
    "require_independent_semantic_qa",
)

PROVIDER_CONFIG_KEYS: tuple[str, ...] = (
    "provider_timeout_s",
    "provider_max_retries",
    "provider_retry_backoff_s",
    "provider_max_workers",
)

LLM_CONFIG_KEYS: tuple[str, ...] = (
    "llm_model",
    "llm_base_url",
    "llm_provider",
    "llm_api_key",
    "llm_api_key_env",
    "llm_prompt_version",
    "llm_temperature",
    "llm_transport",
    "llm_api",
    "llm_service_tier",
    "llm_effort",
    "llm_max_output_tokens",
)

BUDGET_CONFIG_KEYS: tuple[str, ...] = (
    "budget_usd",
    "llm_pricing_usd_per_million",
)

class ProviderConfig(_FrozenConfig):
    timeout_s: float = 240.0
    max_retries: int = 0
    backoff_s: float = 0.5
    max_workers: int = 10

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> ProviderConfig:
        return cls(
            timeout_s=_coerce_finite_float(config.get("provider_timeout_s"), 240.0),
            max_retries=max(0, _coerce_int(config.get("provider_max_retries"), 0)),
            backoff_s=max(0.0, _coerce_finite_float(config.get("provider_retry_backoff_s"), 0.5)),
            max_workers=max(1, _coerce_int(config.get("provider_max_workers"), 10)),
        )


class BudgetConfig(_FrozenConfig):
    budget_usd: OptionalFiniteFloat = None
    max_output_tokens: OptionalInt = None
    pricing: Mapping[str, Any] | None = None

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> BudgetConfig:
        pricing = config.get("llm_pricing_usd_per_million")
        return cls(
            budget_usd=config.get("budget_usd"),
            max_output_tokens=config.get("llm_max_output_tokens"),
            pricing=pricing if isinstance(pricing, Mapping) else None,
        )


class RuntimeConfig(_FrozenConfig):
    """Shared stage and CLI runtime defaults (SSOT across ingest, translate, export)."""

    source_language: str = "en"
    target_language: str = "hu"
    render_dpi: int = 72
    glossary_mining_max_chars: int = 12000
    glossary_mining_max_terms: int = 30

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any] | None) -> RuntimeConfig:
        cfg = config or {}
        return cls(
            source_language=str(cfg.get("source_language") or "en"),
            target_language=str(cfg.get("target_language") or "hu"),
            render_dpi=max(1, _coerce_int(cfg.get("render_dpi"), 72)),
            glossary_mining_max_chars=max(
                200, _coerce_int(cfg.get("glossary_mining_max_chars"), 12000)
            ),
            glossary_mining_max_terms=max(
                1, _coerce_int(cfg.get("glossary_mining_max_terms"), 30)
            ),
        )


def is_pure_mock(config: Mapping[str, Any] | None, *, extra_callables: tuple[str, ...] = ()) -> bool:
    """True when mock_mode is enabled and no active provider callables are configured."""
    cfg = config or {}
    return bool(cfg.get("mock_mode")) and not any(
        callable(cfg.get(key)) for key in ("translator", *extra_callables)
    )


__all__ = [
    "BUDGET_CONFIG_KEYS", "BudgetConfig", "LLM_CONFIG_KEYS", "PROVIDER_CONFIG_KEYS",
    "ProviderConfig", "RuntimeConfig", "SEMANTIC_CONFIG_KEYS", "SemanticConfig",
    "is_pure_mock",
]
