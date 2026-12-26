"""Stage package: lazily expose the stage ``phase`` object."""
from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    if name == "phase":
        from .implementation import phase
        return phase
    raise AttributeError(name)


__all__ = ["phase"]
