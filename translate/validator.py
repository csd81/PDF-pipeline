"""Consolidated structural validator and QA evaluator for the translation stage."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.config import RuntimeConfig, is_pure_mock
from pipeline.gates import QAReport
from core.io_utils import sha256_file
from core.numeric_validation import numeric__equal
from pipeline.pre_translation import (
    check_protected_and_glossary,
    extract_protected_tokens,
    scan_leaked_instructions,
)
from pipeline.quality_adapter import quality_hard_issues, quality_qa_issues, run_custom_evaluators
from core.schema import is_visual_object
from pipeline.semantic_qa import evaluate_semantic_qa, negation_mismatch
from .figure_implementation import FIGURE_CAPTION_RE

# --- translation_validator ---
def translation_val_validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "translation_failed"}]}
    cfg = config or {}
    rt = RuntimeConfig.from_mapping(cfg)
    source_lang = rt.source_language
    target_lang = rt.target_language
    issues: list[dict[str, Any]] = []
    src_ids = [s["segment_id"] for s in res["rich"]["segments"]]
    tgt_ids = [s["segment_id"] for s in res["doc"]["segments"]]
    if src_ids != tgt_ids:
        issues.append({"code": "segment_id_mismatch"})
    content_segments = [s for s in res["doc"]["segments"] if not s.get("furniture")]
    for s in content_segments:
        if s["source_text"].strip() and not s["target_text"].strip():
            issues.append({"code": "empty_translation", "id": s["segment_id"]})
    # Pure offline mock skeleton (no translator callable) emits placeholder targets
    # such as "[HU] <source>"; translation-fidelity gates are not meaningful for them.
    pure_mock = is_pure_mock(cfg)
    if not pure_mock:
        for s in content_segments:
            if not numeric__equal(s["source_text"], s["target_text"], source_lang=source_lang, target_lang=target_lang):
                issues.append({"code": "numeric_mismatch", "id": s["segment_id"]})
        effective_glossary = res.get("glossary") or res.get("doc", {}).get("glossary") or cfg.get("glossary")
        issues.extend(
            check_protected_and_glossary(
                content_segments,
                glossary=effective_glossary,
                decisions=res.get("decisions"),
            )
        )
        issues.extend(quality_hard_issues(
            content_segments, cfg, source_language=source_lang, target_language=target_lang,
            decisions=res.get("decisions"),
        ))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- translation_qa ---
def translation_qa_evaluate(res: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    doc = res["doc"]
    rt = RuntimeConfig.from_mapping(config)
    source_lang = str(doc.get("source_language") or rt.source_language)
    target_lang = str(doc.get("target_language") or rt.target_language)
    decisions = res.get("decisions") or {}

    sem = res.get("semantic_qa")
    pure_mock = is_pure_mock(config)
    if pure_mock and not isinstance(sem, dict):
        sem = {"status": "passed", "passed": True, "issues": [], "reverse_checked": []}
    if not isinstance(sem, dict):
        unoverridden = [
            seg for seg in doc.get("segments", [])
            if str(seg.get("segment_id") or "") not in decisions
            and str(seg.get("classification") or "translatable").strip().casefold() != "protected"
            and not seg.get("furniture")
        ]
        sem = evaluate_semantic_qa(
            unoverridden,
            source_language=source_lang,
            target_language=target_lang,
            config=config,
            project=res.get("project"),
            phase="translate",
            decisions=decisions,
        )
    issues = list(sem.get("issues", []))

    custom_issues, custom_passed = run_custom_evaluators(
        doc, config, ("translation_qa", "mqm_judge", "benchmark_evaluator"),
    )
    issues.extend(custom_issues)
    passed = bool(sem.get("passed")) and custom_passed

    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "issues": issues,
        "reverse_checked": sem.get("reverse_checked", []),
    }

# --- figure_validator ---
def figure_val__check_figure(res: dict[str, Any], object_id: str, figure: dict[str, Any], page: dict[str, Any],
                  issues: list[dict[str, Any]]) -> None:
    doc = res["doc"]
    rt = RuntimeConfig.from_mapping(None)
    source_lang = str(doc.get("source_language") or rt.source_language)
    target_lang = str(doc.get("target_language") or rt.target_language)
    min_font = float(res.get("min_font_size") or rt.min_readable_font_size)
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


def figure_val__model_owner(res: dict[str, Any], object_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    for page in res["model"].get("pages", []):
        for obj in page.get("objects", []):
            if obj.get("id") == object_id:
                return obj, page
    return None, None


def figure_val_validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    for object_id, figure in (res["doc"].get("figures") or {}).items():
        if isinstance(figure, dict) and figure.get("page") == pno:
            figure_val__check_figure(res, object_id, figure, page, issues)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def figure_val_validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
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
        owner, page = figure_val__model_owner(res, object_id)
        if owner is None or page is None:
            issues.append({"code": "figure_owner_missing", "id": object_id})
            continue
        if not isinstance(figure, dict):
            issues.append({"code": "invalid_figure_entry", "id": object_id})
            continue
        figure_val__check_figure(res, object_id, figure, page, issues)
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
            label_segments, config or {},
            source_language=str(doc.get("source_language") or RuntimeConfig.from_mapping(config).source_language),
            target_language=str(doc.get("target_language") or RuntimeConfig.from_mapping(config).target_language),
            decisions=res.get("decisions"),
        ))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- figure_qa ---
def figure_qa_evaluate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    for failure in res.get("fit_failures", []):
        if failure.get("page") == pno or failure.get("figure_id") in (res.get("doc", {}).get("figures") or {}):
            owner_page = (res["doc"].get("figures") or {}).get(failure.get("figure_id"), {}).get("page")
            if owner_page == pno:
                issues.append({"code": failure.get("code", "fit_failure"), "page": pno, "id": failure.get("figure_id")})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def figure_qa_evaluate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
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
            is_visual = is_visual_object(obj)
            is_caption_owner = (
                not is_visual and obj.get("id") in figures
                and bool(FIGURE_CAPTION_RE.match(str(obj.get("text") or "")))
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

# --- proofread_validator ---
def proofread_val_validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "proofread_failed"}]}
    cfg = config or {}
    doc = res["doc"]
    rt = RuntimeConfig.from_mapping(cfg)
    source_lang = str(doc.get("source_language") or rt.source_language)
    target_lang = str(doc.get("target_language") or rt.target_language)
    issues: list[dict[str, Any]] = []
    trans_ids = [s["segment_id"] for s in res["trans"]["segments"]]
    doc_ids = [s["segment_id"] for s in doc["segments"]]
    if trans_ids != doc_ids:
        issues.append({"code": "segment_id_mismatch"})
    content_segments = [s for s in doc["segments"] if not s.get("furniture")]
    trans_by_id = {str(t.get("segment_id") or ""): t for t in res["trans"].get("segments", []) if isinstance(t, dict)}
    pure_mock = is_pure_mock(cfg, extra_callables=("proofreader",))
    for s in content_segments:
        if s["segment_id"] in res["decisions"] and s["target_text"] != res["decisions"][s["segment_id"]]:
            issues.append({"code": "human_decision_overwritten", "id": s["segment_id"]})
        if s["source_text"].strip() and not s["target_text"].strip():
            issues.append({"code": "empty_translation", "id": s["segment_id"]})
        if pure_mock:
            continue
        if not numeric__equal(s["source_text"], s["target_text"], source_lang=source_lang, target_lang=target_lang):
            issues.append({"code": "numeric_mismatch", "id": s["segment_id"]})
        prior = trans_by_id.get(str(s["segment_id"]) or "")
        prior_target = str(prior.get("target_text") or "") if prior else ""
        if prior_target and prior_target != s["target_text"]:
            if not numeric__equal(prior_target, s["target_text"], source_lang=target_lang, target_lang=target_lang):
                issues.append({"code": "proofread_numeric_regression", "id": s["segment_id"]})
            if negation_mismatch(prior_target, s["target_text"], target_lang, target_lang):
                issues.append({"code": "proofread_negation_regression", "id": s["segment_id"]})
            for token in extract_protected_tokens(prior_target):
                raw_token = str(token.get("token") or "")
                if raw_token and raw_token not in s["target_text"]:
                    issues.append({"code": "proofread_protected_regression", "id": s["segment_id"], "token": raw_token})
                    break
    if not pure_mock:
        effective_glossary = (
            res.get("trans", {}).get("glossary") or doc.get("glossary") or cfg.get("glossary")
        )
        issues.extend(
            check_protected_and_glossary(
                content_segments,
                glossary=effective_glossary,
                decisions=res.get("decisions"),
            )
        )
        issues.extend(quality_hard_issues(
            content_segments, cfg, source_language=source_lang, target_language=target_lang,
            decisions=res.get("decisions"),
        ))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- proofread_qa ---
def proofread_qa_evaluate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "proofread_qa_failed"}]}
    cfg = config or {}
    issues: list[dict[str, Any]] = []
    doc = res["doc"]
    if doc.get("lock_id") != res["trans"].get("lock_id"):
        issues.append({"code": "lock_id_propagation_failed"})
    if len(doc.get("segments", [])) != len(res["trans"].get("segments", [])):
        issues.append({"code": "segment_count_mismatch"})
    for seg in doc.get("segments", []):
        if not isinstance(seg.get("section"), str):
            issues.append({"code": "missing_section_field", "id": seg.get("segment_id")})

    content_segments = [seg for seg in doc.get("segments", []) if not seg.get("furniture")]
    pure_mock = is_pure_mock(cfg, extra_callables=("proofreader",))
    if not pure_mock:
        decisions = res.get("decisions") or {}
        trans_by_id = {
            str(t.get("segment_id") or ""): str(t.get("target_text") or "")
            for t in (res.get("trans", {}).get("segments") or [])
            if isinstance(t, dict) and t.get("segment_id")
        }
        # Semantic evaluation already covers unchanged translation drafts; only
        # re-judge segments whose target text actually changed during proofreading.
        semantic_segments = [
            seg for seg in content_segments
            if str(seg.get("segment_id") or "") not in decisions
            and str(seg.get("classification") or "translatable").strip().casefold() != "protected"
            and (
                str(seg.get("segment_id") or "") not in trans_by_id
                or str(seg.get("target_text") or "") != trans_by_id[str(seg.get("segment_id") or "")]
            )
        ]
        sem = evaluate_semantic_qa(
            semantic_segments,
            source_language=str(doc.get("source_language") or RuntimeConfig.from_mapping(cfg).source_language),
            target_language=str(doc.get("target_language") or RuntimeConfig.from_mapping(cfg).target_language),
            config=cfg,
            project=res.get("project"),
            phase="translate",
            decisions=decisions,
        )
        issues.extend(sem.get("issues", []))
        issues.extend(quality_qa_issues(
            content_segments, cfg,
            source_language=str(doc.get("source_language") or RuntimeConfig.from_mapping(cfg).source_language),
            target_language=str(doc.get("target_language") or RuntimeConfig.from_mapping(cfg).target_language),
        ))
    for seg in content_segments:
        for leak in scan_leaked_instructions(seg.get("target_text")):
            issues.append({"code": leak["code"], "id": seg.get("segment_id"), "message": leak["message"]})

    custom_issues, custom_passed = run_custom_evaluators(
        doc, cfg, ("proofread_qa", "mqm_judge", "benchmark_evaluator"),
    )
    issues.extend(custom_issues)

    passed = not issues and custom_passed
    return {"status": "passed" if passed else "failed", "passed": passed, "issues": issues}


# ---------------------------------------------------------------------------
# Public stage gate entry points
# ---------------------------------------------------------------------------

validate_translation = translation_val_validate
evaluate_translation = translation_qa_evaluate
validate_figures = figure_val_validate
evaluate_figures = figure_qa_evaluate
validate_figure_page = figure_val_validate_page
evaluate_figure_page = figure_qa_evaluate_page
validate_proofread = proofread_val_validate
evaluate_proofread = proofread_qa_evaluate


def validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed", "passed": False,
            "issues": [{"code": res.get("error") or "translate_failed"}],
        }
    issues: list[dict[str, Any]] = []
    if res.get("translate") is not None:
        issues.extend(translation_val_validate(res["translate"], config or {}).get("issues", []))
    if res.get("translate_v") is not None:
        issues.extend(res["translate_v"].get("issues", []))
    if res.get("proofread_v") is not None:
        issues.extend(res["proofread_v"].get("issues", []))
    elif res.get("proofread") is not None:
        issues.extend(proofread_val_validate(res["proofread"], config).get("issues", []))
    if res.get("figures_v") is not None:
        issues.extend(res["figures_v"].get("issues", []))
    elif res.get("figures") is not None:
        issues.extend(figure_val_validate(res["figures"], config).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed", "passed": False,
            "issues": [{"code": res.get("error") or "translate_qa_failed"}],
        }
    cfg = config or {}
    issues: list[dict[str, Any]] = []
    if res.get("translate") is not None:
        issues.extend(translation_qa_evaluate(res["translate"], cfg).get("issues", []))
    if res.get("translate_q") is not None:
        issues.extend(res["translate_q"].get("issues", []))
    if res.get("proofread_q") is not None:
        issues.extend(res["proofread_q"].get("issues", []))
    elif res.get("proofread") is not None:
        issues.extend(proofread_qa_evaluate(res["proofread"], cfg).get("issues", []))
    if res.get("figures_q") is not None:
        issues.extend(res["figures_q"].get("issues", []))
    elif res.get("figures") is not None:
        issues.extend(figure_qa_evaluate(res["figures"], cfg).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


__all__ = [
    "evaluate", "evaluate_figure_page", "evaluate_figures", "evaluate_proofread",
    "evaluate_translation", "validate", "validate_figure_page", "validate_figures",
    "validate_proofread", "validate_translation",
]
