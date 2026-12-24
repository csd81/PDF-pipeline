from __future__ import annotations
from pathlib import Path
from typing import Any
from p0_core.io_utils import sha256_file
from p0_core.numeric_validation import numeric__equal
from p0_core.pre_translation import check_protected_and_glossary
from p0_core.quality_adapter import quality_hard_issues


def _check_figure(res: dict[str, Any], object_id: str, figure: dict[str, Any], page: dict[str, Any],
                  issues: list[dict[str, Any]]) -> None:
    doc = res["doc"]
    source_lang = str(doc.get("source_language") or "en")
    target_lang = str(doc.get("target_language") or "hu")
    min_font = float(res.get("min_font_size") or 6.0)
    if figure.get("page") != page.get("page"):
        issues.append({"code": "figure_page_mismatch", "id": object_id})
    fig_box = figure.get("bbox")
    if not isinstance(fig_box, list) or len(fig_box) != 4:
        issues.append({"code": "invalid_figure_bbox", "id": object_id})
        return
    width, height = float(page.get("width") or 0), float(page.get("height") or 0)
    if width and height and (fig_box[0] < -1 or fig_box[1] < -1 or fig_box[2] > width + 1 or fig_box[3] > height + 1):
        issues.append({"code": "figure_bbox_out_of_bounds", "id": object_id})
    labels = figure.get("labels")
    if not isinstance(labels, list):
        issues.append({"code": "invalid_labels_list", "id": object_id})
        labels = []
    seen: set[str] = set()
    for label in labels:
        if not isinstance(label, dict):
            issues.append({"code": "invalid_label", "id": object_id})
            continue
        lid = label.get("label_id")
        if not lid or lid in seen:
            issues.append({"code": "invalid_or_duplicate_label_id", "id": object_id, "label_id": lid})
        seen.add(str(lid))
        source_text = str(label.get("source_text") or "")
        target_text = str(label.get("target_text") or "")
        if source_text.strip() and not target_text.strip():
            issues.append({"code": "empty_label_translation", "id": object_id, "label_id": lid})
        if not numeric__equal(source_text, target_text, source_lang=source_lang, target_lang=target_lang):
            issues.append({"code": "numeric_mismatch", "id": object_id, "label_id": lid})
        lbox = label.get("bbox")
        if not isinstance(lbox, list) or len(lbox) != 4:
            issues.append({"code": "invalid_label_bbox", "id": object_id, "label_id": lid})
        else:
            if (lbox[0] < fig_box[0] - 1 or lbox[1] < fig_box[1] - 1
                    or lbox[2] > fig_box[2] + 1 or lbox[3] > fig_box[3] + 1):
                issues.append({"code": "label_not_contained", "id": object_id, "label_id": lid})
        if label.get("disposition") == "protected" and target_text != source_text:
            issues.append({"code": "protected_label_altered", "id": object_id, "label_id": lid})
        if label.get("disposition") == "translated" and target_text.strip():
            if float(label.get("font_size") or 0) < min_font - 1e-6:
                issues.append({"code": "label_font_too_small", "id": object_id, "label_id": lid})
            lines = label.get("lines")
            if not isinstance(lines, list) or not lines or " ".join(lines).split() != target_text.split():
                issues.append({"code": "label_lines_mismatch", "id": object_id, "label_id": lid})
    asset_file = figure.get("asset_file")
    if asset_file:
        out_dir = res.get("out_dir")
        path = Path(out_dir) / str(asset_file) if out_dir else None
        if path is None or not path.is_file():
            issues.append({"code": "missing_figure_asset", "id": object_id})
        else:
            header = path.read_bytes()[:12]
            suffix = path.suffix.lower()
            if suffix == ".png" and not header.startswith(b"\x89PNG\r\n\x1a\n"):
                issues.append({"code": "invalid_figure_asset_png", "id": object_id})
            elif suffix in {".jpg", ".jpeg"} and not header.startswith(b"\xff\xd8\xff"):
                issues.append({"code": "invalid_figure_asset", "id": object_id})
            elif sha256_file(path) != figure.get("asset_sha256"):
                issues.append({"code": "figure_asset_hash_mismatch", "id": object_id})
    elif figure.get("disposition") == "translated":
        issues.append({"code": "missing_rendered_figure", "id": object_id})


def _model_owner(res: dict[str, Any], object_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    for page in res["model"].get("pages", []):
        for obj in page.get("objects", []):
            if obj.get("id") == object_id:
                return obj, page
    return None, None


def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    for object_id, figure in (res["doc"].get("figures") or {}).items():
        if isinstance(figure, dict) and figure.get("page") == pno:
            _check_figure(res, object_id, figure, page, issues)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "figure_translation_failed"}]}
    doc = res["doc"]
    model = res["model"]
    issues: list[dict[str, Any]] = []
    if not doc.get("lock_id") or doc.get("lock_id") != res.get("expected_lock_id"):
        issues.append({"code": "lock_id_missing"})
    figures = doc.get("figures")
    if not isinstance(figures, dict):
        issues.append({"code": "figures_not_mapping"})
        figures = {}
    if doc.get("page_count") != model.get("page_count"):
        issues.append({"code": "page_count_mismatch"})
    for object_id, figure in figures.items():
        owner, page = _model_owner(res, object_id)
        if owner is None or page is None:
            issues.append({"code": "figure_owner_missing", "id": object_id})
            continue
        if not isinstance(figure, dict):
            issues.append({"code": "invalid_figure_entry", "id": object_id})
            continue
        _check_figure(res, object_id, figure, page, issues)
    for failure in res.get("fit_failures", []):
        issues.append({**failure, "code": failure.get("code", "fit_failure")})
    for failure in res.get("verification_failures", []):
        issues.append({**failure, "code": failure.get("code", "figure_verification_failed")})
    label_segments = [
        {"segment_id": str(label.get("label_id") or ""), "source_text": str(label.get("source_text") or ""),
         "target_text": str(label.get("target_text") or "")}
        for figure in figures.values() if isinstance(figure, dict)
        for label in figure.get("labels", []) or [] if isinstance(label, dict)
    ]
    if label_segments:
        effective_glossary = (
            res.get("glossary") or doc.get("glossary") or (config or {}).get("glossary")
        )
        issues.extend(check_protected_and_glossary(
            label_segments, glossary=effective_glossary, decisions=res.get("decisions"),
        ))
        issues.extend(quality_hard_issues(
            label_segments, config or {}, source_language=str(doc.get("source_language") or "en"),
            target_language=str(doc.get("target_language") or "hu"),
            decisions=res.get("decisions"),
        ))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
