"""Consolidated structural validator and QA evaluator for the translation stage."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.config import RuntimeConfig, is_pure_mock
from core.geometry import validate_bbox_on_page
from core.io_utils import sha256_file
from core.numeric_validation import numeric__equal
from pipeline.pre_translation import (
    extract_protected_tokens,
    mask_protected,
    scan_leaked_instructions,
)
from quality.checks import quality_hard_issues, quality_qa_issues
from core.schema import is_visual_object
from pipeline.semantic_qa import evaluate_semantic_qa, negation_mismatch

def _validate_segment_texts(
    segments: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    source_lang: str,
    target_lang: str,
    glossary: Any,
    decisions: dict[str, str] | None,
) -> list[dict[str, Any]]:
    """Shared deterministic checks (numbers, protected tokens, glossary, hard QA)."""
    hard_cfg = dict(cfg)
    if glossary is not None:
        hard_cfg["glossary"] = glossary
    return quality_hard_issues(
        segments, hard_cfg,
        source_language=source_lang,
        target_language=target_lang,
        decisions=decisions,
    )


# --- translation_validator ---
def translation_val_validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "translation_failed"}]}
    cfg = config or {}
    rt = RuntimeConfig.from_mapping(cfg)
    issues: list[dict[str, Any]] = []
    src_ids = [s["segment_id"] for s in res["rich"]["segments"]]
    tgt_ids = [s["segment_id"] for s in res["doc"]["segments"]]
    if src_ids != tgt_ids:
        issues.append({"code": "segment_id_mismatch"})
    content_segments = [s for s in res["doc"]["segments"] if not s.get("furniture")]
    for s in content_segments:
        if s["source_text"].strip() and not s["target_text"].strip():
            issues.append({"code": "empty_translation", "id": s["segment_id"]})
    if not is_pure_mock(cfg):
        effective_glossary = res.get("glossary") or res.get("doc", {}).get("glossary") or cfg.get("glossary")
        issues.extend(
            _validate_segment_texts(
                content_segments,
                cfg,
                source_lang=rt.source_language,
                target_lang=rt.target_language,
                glossary=effective_glossary,
                decisions=res.get("decisions"),
            )
        )
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- translation_qa ---
def translation_qa_evaluate(res: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    doc = res["doc"]
    rt = RuntimeConfig.from_mapping(config)
    source_lang = str(doc.get("source_language") or rt.source_language)
    target_lang = str(doc.get("target_language") or rt.target_language)
    decisions = res.get("decisions") or {}

    sem = res.get("semantic_qa")
    if is_pure_mock(config) and not isinstance(sem, dict):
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
    passed = bool(sem.get("passed"))

    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "issues": issues,
        "reverse_checked": sem.get("reverse_checked", []),
    }

# --- figure_validator ---
def _check_figure(res: dict[str, Any], object_id: str, figure: dict[str, Any], page: dict[str, Any],
                  issues: list[dict[str, Any]]) -> None:
    if figure.get("page") != page.get("page"):
        issues.append({"code": "figure_page_mismatch", "id": object_id})
    fig_box = figure.get("bbox")
    if not isinstance(fig_box, list) or len(fig_box) != 4:
        issues.append({"code": "invalid_figure_bbox", "id": object_id})
        return
    width, height = float(page.get("width") or 0), float(page.get("height") or 0)
    if validate_bbox_on_page(fig_box, width, height) == "out_of_bounds":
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
        lbox = label.get("bbox")
        if not isinstance(lbox, list) or len(lbox) != 4:
            issues.append({"code": "invalid_label_bbox", "id": object_id, "label_id": lid})
        elif (lbox[0] < fig_box[0] - 1 or lbox[1] < fig_box[1] - 1
              or lbox[2] > fig_box[2] + 1 or lbox[3] > fig_box[3] + 1):
            issues.append({"code": "label_not_contained", "id": object_id, "label_id": lid})
        if label.get("disposition") == "protected" and target_text != source_text:
            issues.append({"code": "protected_label_altered", "id": object_id, "label_id": lid})
    asset_file = figure.get("asset_file")
    if asset_file:
        out_dir = res.get("out_dir")
        path = Path(out_dir) / str(asset_file) if out_dir else None
        if path is None or not path.is_file():
            issues.append({"code": "missing_figure_asset", "id": object_id})
        elif sha256_file(path) != figure.get("asset_sha256"):
            issues.append({"code": "figure_asset_hash_mismatch", "id": object_id})


def figure_val_validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "figure_translation_failed"}]}
    doc = res["doc"]
    model = res["model"]
    rt = RuntimeConfig.from_mapping(config)
    issues: list[dict[str, Any]] = []
    if not doc.get("lock_id") or doc.get("lock_id") != res.get("expected_lock_id"):
        issues.append({"code": "lock_id_missing"})
    figures = doc.get("figures")
    if not isinstance(figures, dict):
        issues.append({"code": "figures_not_mapping"})
        figures = {}
    if doc.get("page_count") != model.get("page_count"):
        issues.append({"code": "page_count_mismatch"})
    owner_by_id = {
        obj["id"]: page
        for page in model.get("pages", [])
        for obj in page.get("objects", [])
        if obj.get("id")
    }
    for object_id, figure in figures.items():
        page = owner_by_id.get(object_id)
        if page is None:
            issues.append({"code": "figure_owner_missing", "id": object_id})
            continue
        if not isinstance(figure, dict):
            issues.append({"code": "invalid_figure_entry", "id": object_id})
            continue
        _check_figure(res, object_id, figure, page, issues)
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
        issues.extend(
            _validate_segment_texts(
                label_segments,
                config or {},
                source_lang=str(doc.get("source_language") or rt.source_language),
                target_lang=str(doc.get("target_language") or rt.target_language),
                glossary=effective_glossary,
                decisions=res.get("decisions"),
            )
        )
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}

# --- figure_qa ---
def figure_qa_evaluate(res: dict[str, Any], _config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed", True):
        return {"status": "failed", "passed": False, "issues": [{"code": res.get("error") or "figure_qa_failed"}]}
    doc = res["doc"]
    model = res["model"]
    issues: list[dict[str, Any]] = []
    figures = doc.get("figures") or {}
    visual_ids: set[str] = set()
    for page in model.get("pages", []):
        for obj in page.get("objects", []):
            if not is_visual_object(obj):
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
        prior = trans_by_id.get(str(s["segment_id"]) or "")
        prior_target = str(prior.get("target_text") or "") if prior else ""
        if prior_target and prior_target != s["target_text"]:
            if not numeric__equal(
                mask_protected(prior_target), mask_protected(s["target_text"]),
                source_lang=target_lang, target_lang=target_lang,
            ):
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
            _validate_segment_texts(
                content_segments,
                cfg,
                source_lang=source_lang,
                target_lang=target_lang,
                glossary=effective_glossary,
                decisions=res.get("decisions"),
            )
        )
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

    passed = not issues
    return {"status": "passed" if passed else "failed", "passed": passed, "issues": issues}


def validate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed", "passed": False,
            "issues": [{"code": res.get("error") or "translate_failed"}],
        }
    cfg = config or {}
    issues: list[dict[str, Any]] = []
    for report_key, raw_key, fn in (
        ("translate_v", "translate", translation_val_validate),
        ("proofread_v", "proofread", proofread_val_validate),
        ("figures_v", "figures", figure_val_validate),
    ):
        if res.get(report_key) is not None:
            issues.extend(res[report_key].get("issues", []))
        elif res.get(raw_key) is not None:
            issues.extend(fn(res[raw_key], cfg).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed", "passed": False,
            "issues": [{"code": res.get("error") or "translate_qa_failed"}],
        }
    cfg = config or {}
    issues: list[dict[str, Any]] = []
    for report_key, raw_key, fn in (
        ("translate_q", "translate", translation_qa_evaluate),
        ("proofread_q", "proofread", proofread_qa_evaluate),
        ("figures_q", "figures", figure_qa_evaluate),
    ):
        if res.get(report_key) is not None:
            issues.extend(res[report_key].get("issues", []))
        elif res.get(raw_key) is not None:
            issues.extend(fn(res[raw_key], cfg).get("issues", []))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


__all__ = [
    "evaluate", "figure_qa_evaluate", "figure_val_validate",
    "proofread_qa_evaluate", "proofread_val_validate",
    "translation_qa_evaluate", "translation_val_validate", "validate",
]
