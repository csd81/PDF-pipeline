"""Composed structural validator for the translation stage."""
from __future__ import annotations

from typing import Any

from . import translation_validator as p6_val
from . import figure_validator as p7_val
from . import proofread_validator as p8_val


def validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed", "passed": False,
            "issues": [{"code": res.get("error") or "translate_failed"}],
        }
    issues: list[dict[str, Any]] = []
    if res.get("translate") is not None:
        issues.extend(p6_val.validate(res["translate"], config or {}).get("issues", []))
    if res.get("translate_v") is not None:
        issues.extend(res["translate_v"].get("issues", []))
    if res.get("proofread") is not None:
        issues.extend(p8_val.validate(res["proofread"], config).get("issues", []))
    if res.get("figures") is not None:
        issues.extend(p7_val.validate(res["figures"], config).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
