"""Composed QA evaluator for the translation stage."""
from __future__ import annotations

from typing import Any

from . import translation_qa as p6_qa
from . import figure_qa as p7_qa
from . import proofread_qa as p8_qa


def evaluate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed", "passed": False,
            "issues": [{"code": res.get("error") or "translate_qa_failed"}],
        }
    cfg = config or {}
    issues: list[dict[str, Any]] = []
    if res.get("translate") is not None:
        issues.extend(p6_qa.evaluate(res["translate"], cfg).get("issues", []))
    if res.get("translate_q") is not None:
        issues.extend(res["translate_q"].get("issues", []))
    if res.get("proofread") is not None:
        issues.extend(p8_qa.evaluate(res["proofread"], cfg).get("issues", []))
    if res.get("figures") is not None:
        issues.extend(p7_qa.evaluate(res["figures"], cfg).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
