"""Typed configuration groups shared by implementations, validation and fingerprints.

The pipeline still accepts plain mappings at its public boundaries; these
frozen dataclasses define the single source of truth for defaults and key names
so phase code and resume fingerprints cannot drift apart.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any


def _float(config: Mapping[str, Any], key: str, default: float) -> float:
    value = config.get(key)
    if value is None or value == "":
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _finite_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int(config: Mapping[str, Any], key: str, default: int) -> int:
    value = config.get(key)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _bool(config: Mapping[str, Any], key: str, default: bool) -> bool:
    value = config.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class SemanticConfig:
    min_length_ratio: float = 0.60
    max_length_ratio: float = 2.0
    similarity_threshold: float = 0.35
    sample_rate: float = 0.0
    evaluate_all: bool = False
    flag_untranslated_copy: bool = False
    reverse_translate_all: bool = True
    require_independent_semantic_qa: bool = True

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "SemanticConfig":
        return cls(
            min_length_ratio=_float(config, "semantic_min_length_ratio", cls.min_length_ratio),
            max_length_ratio=_float(config, "semantic_max_length_ratio", cls.max_length_ratio),
            similarity_threshold=_float(config, "semantic_similarity_threshold", cls.similarity_threshold),
            sample_rate=max(0.0, min(1.0, _float(config, "semantic_sample_rate", cls.sample_rate))),
            evaluate_all=_bool(config, "semantic_evaluate_all", cls.evaluate_all),
            flag_untranslated_copy=_bool(config, "flag_untranslated_copy", cls.flag_untranslated_copy),
            reverse_translate_all=_bool(config, "reverse_translate_all", cls.reverse_translate_all),
            require_independent_semantic_qa=_bool(
                config, "require_independent_semantic_qa", cls.require_independent_semantic_qa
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
    "strict_budget_admission",
    "estimated_call_cost_usd",
    "estimated_input_tokens",
    "llm_pricing_usd_per_million",
)

VERIFICATION_CONFIG_KEYS: tuple[str, ...] = (
    "min_visual_similarity",
    "visual_similarity_width",
    "verification_render_dpi",
)


@dataclass(frozen=True)
class ProviderConfig:
    timeout_s: float = 240.0
    max_retries: int = 0
    backoff_s: float = 0.5
    max_workers: int = 10

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "ProviderConfig":
        timeout_s = _finite_float(config.get("provider_timeout_s"))
        if timeout_s is None:
            timeout_s = cls.timeout_s
        return cls(
            timeout_s=timeout_s,
            max_retries=max(0, _int(config, "provider_max_retries", cls.max_retries)),
            backoff_s=max(0.0, _float(config, "provider_retry_backoff_s", cls.backoff_s)),
            max_workers=max(1, _int(config, "provider_max_workers", cls.max_workers)),
        )


@dataclass(frozen=True)
class BudgetConfig:
    budget_usd: float | None = None
    strict_budget_admission: bool = False
    estimated_call_cost_usd: float | None = None
    estimated_input_tokens: float | None = None
    max_output_tokens: int | None = None
    pricing: Mapping[str, Any] | None = None

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "BudgetConfig":
        budget = _finite_float(config.get("budget_usd"))
        estimated = _finite_float(config.get("estimated_call_cost_usd"))
        raw_tokens = config.get("llm_max_output_tokens")
        try:
            max_out = int(raw_tokens) if raw_tokens not in (None, "") else None
        except (TypeError, ValueError):
            max_out = None
        if isinstance(raw_tokens, float) and not math.isfinite(raw_tokens):
            max_out = None
        est_in = _finite_float(config.get("estimated_input_tokens"))
        pricing = config.get("llm_pricing_usd_per_million")
        return cls(
            budget_usd=budget,
            strict_budget_admission=_bool(config, "strict_budget_admission", cls.strict_budget_admission),
            estimated_call_cost_usd=estimated,
            estimated_input_tokens=est_in,
            max_output_tokens=max_out,
            pricing=pricing if isinstance(pricing, Mapping) else None,
        )


@dataclass(frozen=True)
class VerificationConfig:
    min_visual_similarity: float | None = None
    visual_similarity_width: int = 80
    verification_render_dpi: int = 144

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "VerificationConfig":
        return cls(
            min_visual_similarity=_finite_float(config.get("min_visual_similarity")),
            visual_similarity_width=max(1, _int(config, "visual_similarity_width", cls.visual_similarity_width)),
            verification_render_dpi=max(1, _int(config, "verification_render_dpi", cls.verification_render_dpi)),
        )


def field_names(cls: type) -> tuple[str, ...]:
    return tuple(item.name for item in fields(cls))


__all__ = [
    "BUDGET_CONFIG_KEYS", "BudgetConfig", "LLM_CONFIG_KEYS", "PROVIDER_CONFIG_KEYS",
    "ProviderConfig", "SEMANTIC_CONFIG_KEYS", "SemanticConfig",
    "VERIFICATION_CONFIG_KEYS", "VerificationConfig", "field_names",
]
