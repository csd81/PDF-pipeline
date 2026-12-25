"""Typed provider/service protocols used across phase packages."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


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
    "ProofreadingProvider", "ReverseTranslationProvider", "TexCompiler",
    "TranslationProvider", "VisionProvider", "validate_text_provider_result",
]
