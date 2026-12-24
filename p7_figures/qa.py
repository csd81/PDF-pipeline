from __future__ import annotations
from pathlib import Path
import re
from typing import Any
from p0_core.io_utils import sha256_file
from p0_core.gates import QAReport
from p0_core.schema import is_visual_kind

_CAPTION_RE = re.compile(r"^\s*(?:fig(?:ure)?\.?)\s*\d+\b", re.IGNORECASE)


def evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    for failure in res.get("fit_failures", []):
        if failure.get("page") == pno or failure.get("figure_id") in (res.get("doc", {}).get("figures") or {}):
            owner_page = (res["doc"].get("figures") or {}).get(failure.get("figure_id"), {}).get("page")
            if owner_page == pno:
                issues.append({"code": failure.get("code", "fit_failure"), "page": pno, "id": failure.get("figure_id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "figure_qa_failed"}]}
    doc = res["doc"]
    model = res["model"]
    issues: list[dict[str, Any]] = []
    for failure in res.get("fit_failures", []):
        issues.append({"code": failure.get("code", "fit_failure"), "id": failure.get("figure_id"),
                       "label_id": failure.get("label_id")})
    figures = doc.get("figures") or {}
    visual_ids: set[str] = set()
    for page in model.get("pages", []):
        for obj in page.get("objects", []):
            kind = str(obj.get("kind") or "").casefold()
            is_visual = is_visual_kind(kind) and not (
                kind == "visual" and not str(obj.get("text") or "").strip() and not obj.get("labels")
            )
            is_caption_owner = (
                not is_visual and obj.get("id") in figures
                and bool(_CAPTION_RE.match(str(obj.get("text") or "")))
            )
            if not is_visual and not is_caption_owner:
                continue
            visual_ids.add(obj["id"])
            labels = obj.get("labels") if isinstance(obj.get("labels"), list) else []
            entry = figures.get(obj["id"])
            if not labels:
                if not isinstance(entry, dict):
                    issues.append({"code": "visual_asset_missing", "id": obj["id"]})
                continue
            if not isinstance(entry, dict):
                issues.append({"code": "figure_missing_from_output", "id": obj["id"]})
                continue
            expected_ids = {
                str(lbl.get("label_id")) for lbl in labels
                if isinstance(lbl, dict) and lbl.get("label_id")
            }
            entry_ids = {
                str(lbl.get("label_id")) for lbl in entry.get("labels", []) or []
                if isinstance(lbl, dict) and lbl.get("label_id")
            }
            if not expected_ids.issubset(entry_ids):
                issues.append({"code": "label_coverage_mismatch", "id": obj["id"]})
            if entry.get("disposition") == "non_linguistic":
                issues.append({"code": "untranslated_visual_label", "id": obj["id"]})
            if any(lbl.get("disposition") == "translated" and str(lbl.get("target_text") or "").strip()
                   for lbl in entry.get("labels", []) if isinstance(lbl, dict)):
                asset = entry.get("asset_file")
                path = Path(res.get("out_dir", "")) / str(asset or "")
                if not asset or not path.is_file():
                    issues.append({"code": "rendered_figure_missing", "id": obj["id"]})
    for object_id, figure in figures.items():
        if object_id not in visual_ids:
            issues.append({"code": "unexpected_figure", "id": object_id})
            continue
        if not isinstance(figure, dict):
            continue
        source_asset = figure.get("source_asset")
        if (isinstance(source_asset, dict) and source_asset.get("sha256")
                and figure.get("disposition") == "non_linguistic"
                and not figure.get("cropped_to_bbox")):
            asset = figure.get("asset_file")
            path = Path(res.get("out_dir", "")) / str(asset or "")
            if asset and path.is_file() and sha256_file(path) != source_asset.get("sha256"):
                issues.append({"code": "non_linguistic_figure_altered", "id": object_id})
    qa_fn = (config or {}).get("figure_qa")
    if callable(qa_fn) and res.get("passed", True):
        custom = QAReport.from_value(qa_fn(doc)).to_dict()
        issues.extend(custom.get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
