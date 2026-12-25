from __future__ import annotations
from core.config import RuntimeConfig, VerificationConfig
from core.errors import BudgetExceededError
import difflib
import os
from collections import Counter
from pathlib import Path
from typing import Any
from core.io_utils import (
    canonical_json_hash,
    read_json,
    sha256_file,
    write_bytes_atomic,
    write_json,
)
from core.numeric_validation import numeric__values
from pipeline.phase_helpers import committed_artifact_path
from core.progress import ProgressCallback, notify_progress
from core.protocols import VisionProvider
from pipeline.pre_translation import extract_protected_tokens
from core.schema import EQUATION_KINDS, kind_group
from core.text_utils import coverage_key, math_coverage_key, safe_filename_stem
from core.execution import invoke_tracked_mapping, run_bounded


def _extract_numbers(text: Any, lang: str = "en") -> list[str]:
    return numeric__values(text, lang)


def _missing_numbers(page_no: int, objects: list[dict[str, Any]], page_text: str,
                     lang: str = "en") -> list[dict[str, Any]]:
    """Check every numeric token from source objects appears in OCR text (multiset)."""
    available = Counter(_extract_numbers(page_text, lang))
    missing: list[dict[str, Any]] = []
    for obj in objects:
        for number in _extract_numbers(obj.get("text"), lang):
            if available[number] > 0:
                available[number] -= 1
            else:
                missing.append({"page": page_no, "id": str(obj.get("id") or ""), "number": number})
    return missing


def _score_visual_page(
    source_pdf: Path, recon_pdf: Path, index: int, source_page_no: int, target_width: int,
) -> dict[str, Any]:
    import pymupdf
    with pymupdf.open(str(source_pdf)) as src_doc, pymupdf.open(str(recon_pdf)) as rec_doc:
        if source_page_no < 1 or source_page_no > src_doc.page_count:
            return {"page": source_page_no, "score": 0.0}
        rec_page = rec_doc[index]
        src_page = src_doc[source_page_no - 1]
        sw, sh = float(src_page.rect.width), float(src_page.rect.height)
        rw, rh = float(rec_page.rect.width), float(rec_page.rect.height)
        if sw <= 0 or sh <= 0 or rw <= 0 or rh <= 0:
            return {"page": source_page_no, "score": 0.0}
        target_height = max(16, round(target_width * sh / sw))
        spix = src_page.get_pixmap(
            matrix=pymupdf.Matrix(target_width / sw, target_height / sh),
            colorspace=pymupdf.csGRAY, alpha=False,
        )
        rpix = rec_page.get_pixmap(
            matrix=pymupdf.Matrix(target_width / rw, target_height / rh),
            colorspace=pymupdf.csGRAY, alpha=False,
        )
        if not spix.samples or not rpix.samples or not spix.width or not rpix.width:
            return {"page": source_page_no, "score": 0.0}
        tw = min(target_width, spix.width, rpix.width)
        th = min(target_height, spix.height, rpix.height)
        total = 0
        count = 0
        for y in range(th):
            sy = min(spix.height - 1, y * spix.height // th)
            ry = min(rpix.height - 1, y * rpix.height // th)
            srow = sy * spix.stride
            rrow = ry * rpix.stride
            for x in range(tw):
                sx = min(spix.width - 1, x * spix.width // tw)
                rx = min(rpix.width - 1, x * rpix.width // tw)
                total += abs(spix.samples[srow + sx] - rpix.samples[rrow + rx])
                count += 1
        score = round(max(0.0, 1.0 - (total / count) / 255.0), 6) if count else 0.0
        return {"page": source_page_no, "score": score}


def _visual_similarity(source_pdf: Path, recon_pdf: Path, model: dict[str, Any],
                       target_width: int = 80, cpu_workers: int = 1) -> dict[str, Any]:
    """Low-resolution grayscale similarity between source and reconstruction pages."""
    try:
        import pymupdf
    except Exception as exc:  # noqa: BLE001 - verifier boundary
        return {"pages": [], "min": 0.0, "mean": 0.0, "error": type(exc).__name__}
    target_width = max(16, int(target_width or 80))
    model_pages = model.get("pages", []) if isinstance(model.get("pages"), list) else []
    try:
        with pymupdf.open(str(recon_pdf)) as rec_doc:
            rec_count = rec_doc.page_count
        tasks = [
            (index, int((model_pages[index] if index < len(model_pages) else {}).get("page") or index + 1))
            for index in range(rec_count)
        ]
        scores = run_bounded(
            lambda pair: _score_visual_page(source_pdf, recon_pdf, pair[0], pair[1], target_width),
            tasks,
            cpu_workers,
        )
    except Exception as exc:  # noqa: BLE001 - verifier boundary
        return {"pages": [], "min": 0.0, "mean": 0.0, "error": type(exc).__name__}
    values = [float(item.get("score") or 0.0) for item in scores]
    return {
        "pages": scores,
        "min": round(min(values), 6) if values else 0.0,
        "mean": round(sum(values) / len(values), 6) if values else 0.0,
    }

def _missing_in_order(
    objects: list[dict[str, Any]], text: str, min_coverage: float | None = None
) -> list[str]:
    """Sequentially locate every object text, enforcing order and duplicate counts.

    With min_coverage set (independent OCR verification), long objects tolerate
    small OCR substitution errors via local sequence alignment; shorter objects
    still require exact contiguous matches.
    """
    cursor = 0
    missing: list[str] = []
    for obj in objects:
        key = coverage_key(obj.get("text"))
        if not key:
            continue
        index = text.find(key, cursor)
        if index >= 0:
            cursor = index + len(key)
            continue
        if min_coverage is None or len(key) < 24:
            missing.append(obj["id"])
            continue
        window_end = min(len(text), cursor + len(key) + max(2000, len(key) // 2))
        window = text[cursor:window_end]
        matcher = difflib.SequenceMatcher(None, key, window, autojunk=False)
        blocks = [block for block in matcher.get_matching_blocks() if block.size]
        coverage = sum(block.size for block in blocks) / len(key)
        if coverage < min_coverage:
            missing.append(obj["id"])
            continue
        anchor = max(blocks, key=lambda block: block.size)
        offset = anchor.b - anchor.a
        tolerance = max(64, len(key) // 10)
        aligned = [
            block for block in blocks
            if abs((block.b - block.a) - offset) <= tolerance
        ]
        cursor += max(block.b + block.size for block in aligned)
    return missing


def _count_occurrences(text: str, key: str) -> int:
    count = 0
    cursor = 0
    while key:
        index = text.find(key, cursor)
        if index < 0:
            break
        count += 1
        cursor = index + len(key)
    return count


def _fuzzy_span(key: str, text: str, min_coverage: float) -> tuple[int, int] | None:
    matcher = difflib.SequenceMatcher(None, key, text, autojunk=False)
    anchor = matcher.find_longest_match(0, len(key), 0, len(text))
    if not anchor.size:
        return None
    margin = max(200, len(key) // 2)
    window_start = max(0, anchor.b - anchor.a - margin)
    window_end = min(len(text), anchor.b + (len(key) - anchor.a) + margin)
    window = text[window_start:window_end]
    local = difflib.SequenceMatcher(None, key, window, autojunk=False)
    blocks = [block for block in local.get_matching_blocks() if block.size]
    coverage = sum(block.size for block in blocks) / len(key)
    if coverage < min_coverage:
        return None
    start = window_start + min(block.b for block in blocks)
    end = window_start + max(block.b + block.size for block in blocks)
    return (start, end) if end > start else None


def _missing_any_order(
    objects: list[dict[str, Any]], text: str, min_coverage: float | None = None
) -> list[str]:
    """Match each object independently (layout reading order may differ from OCR order)."""
    groups: dict[str, list[str]] = {}
    for obj in objects:
        key = coverage_key(obj.get("text"))
        if key:
            groups.setdefault(key, []).append(str(obj["id"]))
    missing: list[str] = []
    fuzzy_text = text
    for key, ids in groups.items():
        available = _count_occurrences(text, key)
        if available >= len(ids):
            continue
        if available > 0:
            missing.extend(ids[available:])
            continue
        if min_coverage is None or len(key) < 24:
            missing.extend(ids)
            continue
        for ident in ids:
            span = _fuzzy_span(key, fuzzy_text, min_coverage)
            if span is None:
                missing.append(ident)
            else:
                start, end = span
                fuzzy_text = fuzzy_text[:start] + " " * (end - start) + fuzzy_text[end:]
    return missing


def _regions_text(response: Any) -> tuple[str, str]:
    if not isinstance(response, dict) or not isinstance(response.get("regions"), list):
        return "", "vision_response_invalid"
    # The vision provider returns regions in reading order (which preserves
    # multi-column flow). Re-sorting by raw (y, x) would interleave columns.
    texts = [
        str(region.get("text") or "")
        for region in response["regions"]
        if isinstance(region, dict)
    ]
    return " ".join(texts), ""


def _render_verify_page(
    pdf_path: Path, index: int, verification_dir: Path, dpi: int,
    *, render_snapshot: bool = True,
) -> tuple[dict[str, Any], str]:
    import pymupdf
    with pymupdf.open(str(pdf_path)) as pdf:
        page = pdf[index - 1]
        snapshot: Path | None = None
        snapshot_path: str | None = None
        if render_snapshot:
            pixmap = page.get_pixmap(dpi=max(1, int(dpi)))
            snapshot = verification_dir / f"reconstruction_page_{index:03d}.png"
            write_bytes_atomic(snapshot, pixmap.tobytes("png"))
            snapshot_path = str(snapshot)
        info = {
            "page": index,
            "width": round(float(page.rect.width), 3),
            "height": round(float(page.rect.height), 3),
            "snapshot_path": snapshot_path,
            "snapshot": snapshot,
        }
        return info, page.get_text()


def _native_text_and_pages(
    pdf_path: Path, verification_dir: Path, dpi: int = 144, cpu_workers: int = 1,
    *, render_snapshots: bool = True,
) -> tuple[list[dict[str, Any]], str, str]:
    import pymupdf
    verification_dir.mkdir(parents=True, exist_ok=True)
    try:
        with pymupdf.open(str(pdf_path)) as pdf:
            page_count = pdf.page_count
        results = run_bounded(
            lambda idx: _render_verify_page(
                pdf_path, idx, verification_dir, dpi, render_snapshot=render_snapshots,
            ),
            list(range(1, page_count + 1)),
            cpu_workers,
        )
    except Exception as exc:  # noqa: BLE001 - verifier boundary
        return [], "", f"{type(exc).__name__}: {exc}"
    pages = [item[0] for item in results]
    native_texts = [item[1] for item in results]
    return pages, "".join(native_texts), ""

def _decode_tex(rec_tex_text: str) -> str:
    decoded = rec_tex_text
    for escaped, plain in (
        ("\\textasciicircum{}", "^"), ("\\textasciitilde{}", "~"),
        ("\\textbackslash{}", "\\"), ("\\textless{}", "<"), ("\\textgreater{}", ">"),
    ):
        decoded = decoded.replace(escaped, plain)
    return decoded


def _vector_embedded_ids(rec_tex_text: str, objects: list[dict[str, Any]]) -> set[str]:
    embedded: set[str] = set()
    for obj in objects:
        oid = str(obj.get("id") or "")
        if not oid:
            continue
        safe_id = safe_filename_stem(oid)
        if f"{safe_id}_vector.pdf" in rec_tex_text:
            embedded.add(oid)
    return embedded


def _math_verification(
    rec_tex_text: str, objects: list[dict[str, Any]],
) -> tuple[set[str], list[str]]:
    vector_ids = _vector_embedded_ids(rec_tex_text, objects)
    rec_tex_key = math_coverage_key(_decode_tex(rec_tex_text))
    missing_math = [
        token["token"]
        for o in objects
        if str(o.get("id") or "") not in vector_ids
        for token in extract_protected_tokens(o.get("text") or "")
        if token["kind"].startswith("math") and token["token"] not in rec_tex_text
    ]
    math_symbols = frozenset("∂Σ∑∏∫√∞≈≠≤≥±∓→←↔")
    equation_ids: set[str] = set()
    for obj in objects:
        oid = str(obj.get("id") or "")
        kind = str(obj.get("kind") or "").casefold()
        text = str(obj.get("text") or "")
        if kind in EQUATION_KINDS or (len(text.strip()) <= 120 and any(ch in math_symbols for ch in text)):
            equation_ids.add(oid)
            if oid in vector_ids:
                continue
            key = math_coverage_key(text)
            if key and key not in rec_tex_key:
                missing_math.append(text or oid)
    return equation_ids, missing_math


def _verify_with_provider(
    project: Path, config: dict[str, Any], caller: VisionProvider,
    pages: list[dict[str, Any]], expected_source: str, base_failure: dict[str, Any],
    progress: ProgressCallback | None = None,
) -> tuple[str, str, int, list[str], dict[str, Any] | None]:
    total_pages = len(pages)

    def _verify_page(page: dict[str, Any]) -> dict[str, Any]:
        page_no = int(page.get("page") or 0)
        try:
            response = invoke_tracked_mapping(
                caller,
                {"page": page["page"], "width": page["width"], "height": page["height"],
                 "snapshot_path": page["snapshot_path"], "reconstruction": True,
                 "source_sha256": expected_source},
                project=project, phase="ingest", config=config,
                default_provider="verification_vision", default_model="vision",
            )
        except BudgetExceededError:
            raise
        except Exception as exc:  # noqa: BLE001 - provider failure fails closed
            notify_progress(progress, f"verification: page {page_no}/{total_pages} failed ({type(exc).__name__})")
            return {"error": "vision_verification_failed", "detail": type(exc).__name__}
        text, region_error = _regions_text(response)
        if region_error:
            notify_progress(progress, f"verification: page {page_no}/{total_pages} invalid response ({region_error})")
            return {"error": region_error}
        notify_progress(progress, f"verification: page {page_no}/{total_pages} complete")
        return {"text": text}

    results = run_bounded(_verify_page, pages, config.get("provider_max_workers"))
    chunks: list[str] = []
    for result in results:
        if result.get("error"):
            failure = {"passed": False, "error": result["error"], **base_failure}
            if result.get("detail"):
                failure["detail"] = result["detail"]
            return "", 0, [], [], failure
        chunks.append(result["text"])
    return "independent_vision_ocr", " ".join(chunks), len(chunks), chunks, None


def _check_verification_text(
    pages: list[dict[str, Any]], ocr_objects: list[dict[str, Any]],
    method: str, verified_text: str, chunks: list[str], expected_source: str,
    base_failure: dict[str, Any], missing_math: list[str], source_language: str = "en",
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any] | None]:
    min_coverage = 0.90 if method == "independent_vision_ocr" else None
    missing_numbers: list[dict[str, Any]] = []
    missing: list[str] = []
    if method == "independent_vision_ocr":
        mapped_source_pages = {
            str(page_info.get("source_page")) for page_info in pages
            if page_info.get("source_page") is not None
        }
        unaccounted = [
            str(o.get("id")) for o in ocr_objects
            if str(o.get("page") or "") not in mapped_source_pages
        ]
        if unaccounted:
            return [], [], {"passed": False, "error": "unmapped_source_objects", "missing": unaccounted,
                            "missing_math": missing_math, "missing_numbers": [],
                            "verification_method": method, **base_failure}
        for page_info, page_text in zip(pages, chunks):
            source_page = page_info.get("source_page")
            page_objects = [
                o for o in ocr_objects
                if source_page is not None and str(o.get("page") or "") == str(source_page)
            ]
            missing.extend(_missing_any_order(page_objects, coverage_key(page_text), min_coverage=min_coverage))
            missing_numbers.extend(_missing_numbers(
                int(source_page or 0), page_objects, page_text, lang=source_language,
            ))
    else:
        missing = _missing_in_order(ocr_objects, coverage_key(verified_text), min_coverage=min_coverage)
        missing_numbers.extend(_missing_numbers(0, ocr_objects, verified_text, lang=source_language))
    if missing or missing_math or missing_numbers:
        return [], [], {"passed": False, "error": "reconstruction_text_mismatch", "missing": missing,
                        "missing_math": missing_math, "missing_numbers": missing_numbers,
                        "verification_method": method, **base_failure}
    return missing, missing_numbers, None


def _check_visual_similarity(
    src_pdf: Path, rec_pdf: Path, model: dict[str, Any], config: dict[str, Any],
    base_failure: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    from pipeline.phase_contract import resolve_resource_limits

    verification = VerificationConfig.from_mapping(config)
    threshold = verification.min_visual_similarity
    if threshold is None or threshold <= 0:
        return {"skipped": True, "reason": "threshold_not_configured"}, None
    cpu_workers = resolve_resource_limits(config)["cpu"]
    visual_similarity = _visual_similarity(
        src_pdf, rec_pdf, model, verification.visual_similarity_width, cpu_workers=cpu_workers,
    )
    if threshold > 0 and visual_similarity.get("error"):
        return visual_similarity, {"passed": False, "error": "visual_similarity_failed",
                                   "visual_similarity": visual_similarity, **base_failure}
    if threshold > 0 and float(visual_similarity.get("min") or 0.0) < threshold:
        return visual_similarity, {"passed": False, "error": "visual_similarity_mismatch",
                                   "visual_similarity": visual_similarity, **base_failure}
    return visual_similarity, None


def _write_lock(
    out_dir: Path, src_model: Path, objects: list[dict[str, Any]], pages: list[dict[str, Any]],
    actual_source: str, rec_pdf: Path, rec_tex: Path, method: str, min_coverage: float | None,
    vision_pages: int, visual_similarity: dict[str, Any],
) -> tuple[Path, Path, dict[str, Any]]:
    locked_dir = out_dir / "locked"
    locked_dir.mkdir(parents=True, exist_ok=True)
    locked_model = locked_dir / "document_model.json"
    write_bytes_atomic(locked_model, src_model.read_bytes())
    os.chmod(locked_model, 0o444)
    lock_payload: dict[str, Any] = {
        "schema_version": 1, "status": "passed",
        "source_pdf_sha256": actual_source,
        "document_model_sha256": sha256_file(locked_model),
        "reconstruction_pdf_sha256": sha256_file(rec_pdf),
        "reconstruction_tex_sha256": sha256_file(rec_tex) if rec_tex.is_file() else "",
        "object_count": len(objects), "verified_objects": len(objects), "missing_objects": [],
        "page_count": len(pages), "vision_pages_verified": vision_pages,
        "ordering_verified": True, "duplicate_completeness_verified": True,
        "verification_method": method, "verification_min_coverage": min_coverage,
        "numbers_verified": True,
        "visual_similarity": visual_similarity,
    }
    lock_payload["lock_id"] = canonical_json_hash(lock_payload)
    lock_path = out_dir / "source_lock.json"
    write_json(lock_path, lock_payload)
    os.chmod(lock_path, 0o444)
    return lock_path, locked_model, lock_payload


def verify_and_lock(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, p1_dir: Path | None = None, p3_dir: Path | None = None, p4_dir: Path | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    p1_root = Path(p1_dir) if p1_dir is not None else committed_artifact_path(project, "ingest")
    p3_root = Path(p3_dir) if p3_dir is not None else committed_artifact_path(project, "ingest")
    p4_root = Path(p4_dir) if p4_dir is not None else committed_artifact_path(project, "ingest")
    src_model = p3_root / "document_model.json"
    src_pdf = p1_root / "source.pdf"
    rec_pdf = p4_root / "document.pdf"
    rec_tex = p4_root / "document.tex"
    model = read_json(src_model)
    expected_source = model.get("source_sha256")
    actual_source = sha256_file(src_pdf) if src_pdf.is_file() else ""
    objects = [o for p in model.get("pages", []) for o in p.get("objects", [])]
    rec_tex_text = rec_tex.read_text(encoding="utf-8") if rec_tex.is_file() else ""
    equation_ids, missing_math = _math_verification(rec_tex_text, objects)
    ocr_objects = [
        o for o in objects
        if str(o.get("id")) not in equation_ids
        and kind_group(o.get("kind")) != "figure"
        and str(o.get("kind") or "").casefold() != "visual"
    ]
    base_failure = {"model": model, "source_pdf": src_pdf, "src_model": src_model, "rec_pdf": rec_pdf}
    if not actual_source or actual_source != expected_source:
        return {"passed": False, "error": "source_hash_mismatch", **base_failure}

    from pipeline.phase_contract import resolve_resource_limits

    verification_dir = out_dir / "verification"
    verification_cfg = VerificationConfig.from_mapping(config)
    cpu_workers = resolve_resource_limits(config)["cpu"]
    caller: VisionProvider | None = next(
        (
            config.get(key)
            for key in (
                "verification_vision_caller", "reconstruction_ocr_caller",
                "ocr_verifier", "reconstruction_verifier",
            )
            if callable(config.get(key))
        ),
        None,
    )
    pages, extracted, pdf_error = _native_text_and_pages(
        rec_pdf, verification_dir,
        dpi=verification_cfg.verification_render_dpi,
        cpu_workers=cpu_workers,
        render_snapshots=callable(caller),
    )
    if pdf_error:
        return {"passed": False, "error": "reconstruction_pdf_unreadable", "missing": [], **base_failure}
    notify_progress(progress, f"verification: prepared {len(pages)} reconstruction page snapshot(s)")
    model_page_entries = [p for p in model.get("pages", []) if isinstance(p, dict)]
    model_page_count = int(model.get("page_count") or len(model_page_entries))
    if len(pages) != model_page_count:
        return {"passed": False, "error": "reconstruction_page_count_mismatch",
                "expected_pages": model_page_count, "actual_pages": len(pages), **base_failure}
    model_page_numbers = [
        int(model_page_entries[i].get("page") or i + 1) for i in range(min(len(model_page_entries), len(pages)))
    ]
    for index, page_info in enumerate(pages):
        page_info["source_page"] = model_page_numbers[index] if index < len(model_page_numbers) else None

    mock_mode = bool(config.get("mock_mode"))
    method, verified_text, vision_pages, chunks = "independent_vision_ocr", "", 0, []
    if callable(caller):
        method, verified_text, vision_pages, chunks, failure = _verify_with_provider(
            project, config, caller, pages, expected_source, base_failure,
            progress=progress,
        )
        if failure:
            return failure
    elif mock_mode:
        method, verified_text = "mock_native_extraction_text", extracted
    else:
        return {"passed": False, "error": "vision_verification_unavailable", **base_failure}

    min_coverage = 0.90 if method == "independent_vision_ocr" else None
    _missing, _missing_numbers, failure = _check_verification_text(
        pages, ocr_objects, method, verified_text, chunks, expected_source,
        base_failure, missing_math, source_language=RuntimeConfig.from_mapping(config).source_language,
    )
    if failure:
        return failure
    notify_progress(progress, f"verification: OCR coverage check passed ({vision_pages} page(s))")
    visual_similarity, failure = _check_visual_similarity(src_pdf, rec_pdf, model, config, base_failure)
    if failure:
        return failure

    lock_path, locked_model, lock_payload = _write_lock(
        out_dir, src_model, objects, pages, actual_source, rec_pdf, rec_tex,
        method, min_coverage, vision_pages, visual_similarity,
    )
    return {
        "passed": True, "lock_path": lock_path, "locked_model": locked_model,
        "lock": lock_payload,
        "verification_paths": [
            (f"verification_page_{p['page']:03d}", p["snapshot"])
            for p in pages if p.get("snapshot") is not None
        ],
        "missing_numbers": [], "visual_similarity": visual_similarity, **base_failure,
    }

from .verify_rich_text import export_rich_text  # noqa: E402,F401 - re-export for merged phase
