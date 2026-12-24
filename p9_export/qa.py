from __future__ import annotations
from typing import Any
from . import build_qa, md_qa


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    build_res = res.get("build") if isinstance(res.get("build"), dict) else res
    issues.extend(build_qa.evaluate_page(build_res, page).get("issues", []))
    md = res.get("md")
    if isinstance(md, dict):
        issues.extend(md_qa.evaluate_page(md, page).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    if "build" in res and not res.get("passed"):
        return {"status": "failed", "passed": False,
                "issues": [{"code": res.get("error", "export_qa_failed")}]}
    issues: list[dict[str, Any]] = []
    build_res = res.get("build") if isinstance(res.get("build"), dict) else res
    issues.extend(build_qa.evaluate(build_res).get("issues", []))
    if isinstance(res.get("md"), dict):
        issues.extend(md_qa.evaluate(res["md"]).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
