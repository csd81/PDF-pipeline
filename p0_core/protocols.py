"""Typed provider/service protocols used across phase packages."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ProviderUsage:
    provider: str = "callable"
    model: str = "custom"
    prompt_version: str = "v1"
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_hit: bool = False
    source_language: str = ""
    target_language: str = ""


@dataclass(frozen=True)
class ProviderTextResult:
    text: str
    usage: ProviderUsage = field(default_factory=ProviderUsage)


@dataclass(frozen=True)
class VisionRegionResult:
    id: str
    kind: str
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    text: str = ""


def validate_text_provider_result(raw: Any) -> tuple[str, Mapping[str, Any]]:
    if isinstance(raw, str):
        return raw, {}
    if isinstance(raw, Mapping):
        text = raw.get("text")
        if not isinstance(text, str):
            raise TypeError("provider_result_missing_text")
        usage = raw.get("usage")
        return text, usage if isinstance(usage, Mapping) else {}
    raise TypeError("provider_result_invalid_type")


def validate_vision_provider_result(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("regions"), list):
        raise TypeError("provider_result_invalid_vision_mapping")
    return dict(raw)


@runtime_checkable
class TranslationProvider(Protocol):
    def __call__(
        self,
        segment: Mapping[str, Any],
        glossary: Mapping[str, Any] | None = None,
    ) -> str | Mapping[str, Any]: ...


@runtime_checkable
class ProofreadingProvider(Protocol):
    def __call__(self, segment: Mapping[str, Any]) -> str | Mapping[str, Any]: ...


@runtime_checkable
class VisionProvider(Protocol):
    def __call__(self, page: Mapping[str, Any]) -> Mapping[str, Any]: ...


@runtime_checkable
class ReverseTranslationProvider(Protocol):
    def __call__(self, target_text: str, source_language: str, target_language: str) -> str | Mapping[str, Any]: ...


@runtime_checkable
class TexCompiler(Protocol):
    def __call__(self, tex_path: Path) -> bytes: ...


__all__ = [
    "ProofreadingProvider", "ProviderTextResult", "ProviderUsage",
    "ReverseTranslationProvider", "TexCompiler", "TranslationProvider",
    "VisionProvider", "VisionRegionResult", "validate_text_provider_result",
    "validate_vision_provider_result",
]
