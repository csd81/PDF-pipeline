from __future__ import annotations
import tempfile
from pathlib import Path
from typing import Any
from p0_core.errors import BudgetExceededError
from p0_core.layout_adapter import validate_pdf_layout
from p0_core.phase_contract import resolve_resource_limits
from p0_core.pre_translation import extract_protected_tokens
from p0_core.text_utils import fuzzy_coverage_contains, math_coverage_key
from p0_core.usage_tracker import invoke_tracked_mapping, run_bounded


def _object_has_image(tex: str, oid: Any) -> bool:
    marker = f"% OBJ {oid}"
    start = tex.find(marker)
    if start < 0:
        return False
    end_candidates = [
        pos for pos in (
            tex.find("% OBJ ", start + len(marker)),
            tex.find("% NOTE ", start + len(marker)),
            tex.find("\\null", start + len(marker)),
            tex.find("\\clearpage", start + len(marker)),
        ) if pos >= 0
    ]
    end = min(end_candidates) if end_candidates else len(tex)
    return "\\includegraphics" in tex[start:end]


def _pdf_text(pdf_path: Any) -> tuple[str, str]:
    try:
        import pymupdf
        with pymupdf.open(str(pdf_path)) as doc:
            return "".join(page.get_text() for page in doc), ""
    except Exception as exc:  # noqa: BLE001 - verifier boundary
        return "", f"{type(exc).__name__}: {exc}"


def _render_ocr_page(pdf_path: Any, index: int, tmp_dir: Path) -> dict[str, Any]:
    import pymupdf
    with pymupdf.open(str(pdf_path)) as pdf:
        page = pdf[index - 1]
        snapshot = tmp_dir / f"page_{index:03d}.png"
        snapshot.write_bytes(page.get_pixmap(dpi=96).tobytes("png"))
        return {
            "page": index,
            "width": round(float(page.rect.width), 3),
            "height": round(float(page.rect.height), 3),
            "snapshot_path": str(snapshot),
            "reconstruction": True,
        }


def _ocr_comparison_issues(res: dict[str, Any], config: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not config:
        return []
    if "_ocr_comparison_issues" in res:
        return res["_ocr_comparison_issues"]
    caller = None
    for key in ("reconstruction_ocr_caller", "ocr_verifier", "vision_verifier", "reconstruction_verifier"):
        if callable(config.get(key)):
            caller = config.get(key)
            break
    if not callable(caller) or not res.get("passed"):
        res["_ocr_comparison_issues"] = []
        return []
    issues: list[dict[str, Any]] = []
    observed_parts: list[str] = []
    try:
        import pymupdf
        project = res.get("project")
        cpu_workers = resolve_resource_limits(config)["cpu"]
        api_workers = config.get("provider_max_workers") if project is not None else 1
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with pymupdf.open(str(res["pdf_path"])) as pdf:
                page_count = pdf.page_count
            payloads = run_bounded(
                lambda idx: _render_ocr_page(res["pdf_path"], idx, tmp_dir),
                list(range(1, page_count + 1)),
                cpu_workers,
            )

            def _ocr_one(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
                if project is not None:
                    response = invoke_tracked_mapping(
                        caller, payload, project=project, phase="p4_reconstruct",
                        config=config, default_provider="reconstruction_ocr", default_model="vision",
                    )
                else:
                    response = caller(payload)
                if not isinstance(response, dict) or not isinstance(response.get("regions"), list):
                    return {"code": "reconstruction_ocr_invalid_response", "page": payload["page"]}, ""
                text = " ".join(
                    str(region.get("text") or "") for region in response["regions"]
                    if isinstance(region, dict)
                )
                return None, text

            for issue, text in run_bounded(_ocr_one, payloads, api_workers):
                if issue is not None:
                    issues.append(issue)
                else:
                    observed_parts.append(text)
    except BudgetExceededError:
        raise
    except Exception:  # noqa: BLE001 - independent OCR verification fails closed
        issues.append({"code": "reconstruction_ocr_failed"})
    if not issues:
        observed_key = math_coverage_key(" ".join(observed_parts))
        objects = [o for p in res["model"].get("pages", []) for o in p.get("objects", []) if isinstance(o, dict)]
        missing = [
            str(o.get("id")) for o in objects
            if math_coverage_key(o.get("text"))
            and math_coverage_key(o.get("text")) not in observed_key
        ]
        if missing:
            issues.append({"code": "reconstruction_ocr_mismatch", "ids": missing})
    res["_ocr_comparison_issues"] = issues
    return issues

def _page_diagnostics(res: dict[str, Any], page: dict[str, Any]) -> list[dict[str, Any]]:
    if not res.get("passed"):
        return [{"code": res.get("error") or "reconstruction_qa_failed"}]
    try:
        tex = res["tex_path"].read_text(encoding="utf-8")
    except OSError:
        return [{"code": "missing_tex"}]
    issues: list[dict[str, Any]] = []
    objects = [o for o in page.get("objects", []) if isinstance(o, dict)]
    missing_ids = [o.get("id") for o in objects if f"% OBJ {o.get('id')}" not in tex]
    if missing_ids:
        issues.append({"code": "missing_object_in_tex", "ids": missing_ids})
    image_ids = {str(o.get("id")) for o in objects if _object_has_image(tex, o.get("id"))}
    missing_math = [
        {"id": o.get("id"), "token": token["token"]}
        for o in objects if str(o.get("id")) not in image_ids
        for token in extract_protected_tokens(o.get("text") or "")
        if token["kind"].startswith("math") and token["token"] not in tex
    ]
    if missing_math:
        issues.append({"code": "missing_math_in_tex", "tokens": missing_math})
    extracted, error = _pdf_text(res["pdf_path"])
    if error:
        issues.append({"code": "pdf_unreadable", "message": error})
    else:
        projected = math_coverage_key(extracted)
        missing_text = [
            o.get("id") for o in objects
            if str(o.get("id")) not in image_ids
            and math_coverage_key(o.get("text"))
            and not fuzzy_coverage_contains(math_coverage_key(o.get("text")), projected, 0.85 if len(math_coverage_key(o.get("text"))) <= 40 else 0.95)
        ]
        if missing_text:
            issues.append({"code": "missing_object_text_in_pdf", "ids": missing_text})
    return issues


def evaluate_page(res: dict[str, Any], page: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    issues = _page_diagnostics(res, page)
    page_ids = {str(o.get("id")) for o in page.get("objects", []) if isinstance(o, dict)}
    for issue in _ocr_comparison_issues(res, config):
        if issue.get("code") == "reconstruction_ocr_mismatch":
            ids = [ident for ident in issue.get("ids", []) if ident in page_ids]
            if ids:
                issues.append({**issue, "ids": ids})
        else:
            issues.append(issue)
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def evaluate(res: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("passed"):
        return {
            "status": "failed",
            "passed": False,
            "issues": [{"code": res.get("error") or "reconstruction_qa_failed"}],
        }
    try:
        tex = res["tex_path"].read_text(encoding="utf-8")
    except OSError:
        return {"status": "failed", "passed": False, "issues": [{"code": "missing_tex"}]}
    pages = res["model"].get("pages", [])
    objects = [o for p in pages for o in p.get("objects", [])]
    missing_ids = [o["id"] for o in objects if f"% OBJ {o['id']}" not in tex]
    image_ids = {str(o.get("id")) for o in objects if _object_has_image(tex, o.get("id"))}
    missing_math: list[dict[str, str]] = []
    for o in objects:
        if str(o["id"]) in image_ids:
            continue
        for token in extract_protected_tokens(o.get("text") or ""):
            if token["kind"].startswith("math") and token["token"] not in tex:
                missing_math.append({"id": o["id"], "token": token["token"]})
    extracted, error = _pdf_text(res["pdf_path"])
    issues: list[dict[str, Any]] = []
    if missing_ids:
        issues.append({"code": "missing_object_in_tex", "ids": missing_ids})
    if missing_math:
        issues.append({"code": "missing_math_in_tex", "tokens": missing_math})
    if error:
        issues.append({"code": "pdf_unreadable", "message": error})
    else:
        projected = math_coverage_key(extracted)
        missing_text = [
            o["id"] for o in objects
            if str(o["id"]) not in image_ids
            and math_coverage_key(o.get("text"))
            and not fuzzy_coverage_contains(math_coverage_key(o.get("text")), projected, 0.85 if len(math_coverage_key(o.get("text"))) <= 40 else 0.95)
        ]
        if missing_text:
            issues.append({"code": "missing_object_text_in_pdf", "ids": missing_text})
        if pages:
            marker_pages = [p.get("page") for p in pages]
            if any(f"% PAGE {pno}" not in tex for pno in marker_pages):
                issues.append({"code": "missing_page_markers"})
            if tex.count("\\clearpage") + 1 < len(pages):
                issues.append({"code": "reconstruction_page_count_too_low"})
            projection = {
                "pages": [
                    {**page, "objects": [{**o, "target_text": o.get("text", "")} for o in page.get("objects", [])]}
                    for page in pages
                ]
            }
            layout = validate_pdf_layout(res["pdf_path"], projection)
            if layout.get("issues"):
                issues.append({"code": "reconstruction_layout_fidelity_failed", "issues": layout["issues"][:5]})
    issues.extend(_ocr_comparison_issues(res, config))
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
