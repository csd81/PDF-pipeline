"""Post-compilation verification for rendered target PDFs in p9_export."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from p0_core.furniture import is_page_furniture
from p0_core.layout_adapter import validate_pdf_layout
from p0_core.numeric_validation import numeric__compare, numeric__values
from p0_core.pre_translation import extract_protected_tokens
from p0_core.quality import MISSING_GLYPH_CHARS
from p0_core.schema import kind_group
from p0_core.text_utils import coverage_key, fuzzy_coverage_contains, math_coverage_key
from p0_core.usage_tracker import run_bounded

def _inspect_single_pdf_page(pdf_path: Path, page_index: int) -> tuple[str, list[str], int, set[str]]:
    import pymupdf
    with pymupdf.open(str(pdf_path)) as pdf:
        page = pdf[page_index]
        text = page.get_text()
        blocks: list[str] = []
        for raw in page.get_text("blocks") or []:
            if isinstance(raw, (list, tuple)) and len(raw) >= 7 and int(raw[6]) == 0:
                block_text = str(raw[4] or "").strip()
                if block_text:
                    blocks.append(block_text)
        img_count = len(page.get_images(full=True) or [])
        fonts = {str(font[3]) for font in page.get_fonts() if len(font) > 3 and font[3]}
        return text, blocks, img_count, fonts


def _inspect_pdf(pdf_path: Path, *, cpu_workers: int = 1) -> dict[str, Any]:
    info: dict[str, Any] = {
        "text": "", "pages": [], "page_blocks": [], "image_counts": [], "fonts": [], "tofu": False, "missing_diacritics": [],
        "layout_issues": [], "error": "",
    }
    try:
        import pymupdf
        texts: list[str] = []
        page_blocks: list[list[str]] = []
        image_counts: list[int] = []
        fonts: set[str] = set()
        with pymupdf.open(str(pdf_path)) as pdf:
            page_count = pdf.page_count
        workers = max(1, int(cpu_workers or 1))
        page_results = run_bounded(
            lambda idx: _inspect_single_pdf_page(pdf_path, idx),
            list(range(page_count)),
            workers,
        )
        for text, blocks, img_count, page_fonts in page_results:
            texts.append(text)
            page_blocks.append(blocks)
            image_counts.append(img_count)
            fonts.update(page_fonts)
        info["text"] = "".join(texts)
        info["pages"] = texts
        info["page_blocks"] = page_blocks
        info["image_counts"] = image_counts
        info["fonts"] = sorted(fonts)
        info["tofu"] = any(ch in info["text"] for ch in MISSING_GLYPH_CHARS)
    except Exception as exc:  # noqa: BLE001 - verification boundary
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info

def _ordered_number_check(
    page_entries: list[tuple[str, str]], observed: str, lang: str = "auto",
) -> list[dict[str, str]]:
    """Verify digit values keep their per-object reading order on the page."""
    expected: list[tuple[str, str]] = []
    for ident, text in page_entries:
        for value in numeric__values(text, lang):
            expected.append((value, ident))
    observed_values = numeric__values(observed, lang)
    cursor = 0
    mismatches: list[dict[str, str]] = []
    for value, ident in expected:
        found = None
        for index in range(cursor, len(observed_values)):
            if observed_values[index] == value:
                found = index
                break
        if found is None:
            if value in observed_values[:cursor]:
                mismatches.append({"id": ident, "number": value, "code": "number_order_mismatch"})
            continue
        cursor = found + 1
    return mismatches


def _block_number_mismatches(
    page_entries: list[tuple[str, str]], blocks: list[str], lang: str = "auto",
) -> list[dict[str, str]]:
    """Compare numbers within the unique PDF block matching each object's text."""
    mismatches: list[dict[str, str]] = []
    if not blocks:
        return mismatches
    block_keys = [coverage_key(block) for block in blocks]
    for ident, text in page_entries:
        if not numeric__values(text, lang):
            continue
        key = math_coverage_key(text)
        if not key:
            continue
        matched = [i for i, bkey in enumerate(block_keys) if fuzzy_coverage_contains(key, bkey, 0.95)]
        if len(matched) != 1:
            continue
        comparison = numeric__compare(text, blocks[matched[0]], source_lang=lang, target_lang=lang)
        if not comparison.get("match"):
            mismatches.append({
                "id": ident,
                "expected": ",".join(str(v) for v in comparison.get("missing", [])),
                "observed": ",".join(str(v) for v in comparison.get("extra", [])),
                "code": "block_number_mismatch",
            })
    return mismatches


def _expected_page_entries(
    objects: list[dict[str, Any]], target_doc: dict[str, Any],
) -> tuple[list[list[tuple[str, str]]], list[dict[str, Any]]]:
    doc_pages = target_doc.get("pages", []) if isinstance(target_doc, dict) else []
    target_pages = list(doc_pages) if isinstance(doc_pages, list) else []
    furniture_ids = {
        str(obj.get("id"))
        for page in target_pages
        for obj in page.get("objects", [])
        if isinstance(obj, dict) and is_page_furniture(obj, page)
    }

    def _entries_for(page_objects: list[Any]) -> list[tuple[str, str]]:
        entries: list[tuple[str, str]] = []
        for obj in page_objects:
            if not isinstance(obj, dict) or str(obj.get("id")) in furniture_ids:
                continue
            figure = obj.get("figure") if isinstance(obj.get("figure"), dict) else {}
            has_asset = bool(figure.get("asset_path"))
            if not obj.get("vector_asset") and not (has_asset and kind_group(obj.get("kind")) == "figure"):
                entries.append((str(obj.get("id")), str(obj.get("target_text") or "")))
            for label in figure.get("labels", []) or []:
                if isinstance(label, dict):
                    entries.append((f"{obj.get('id')}:{label.get('label_id')}", str(label.get("target_text") or "")))
        return entries

    if target_pages:
        expected_by_page = [
            _entries_for(page.get("objects", []) if isinstance(page, dict) else [])
            for page in target_pages
        ]
    else:
        expected_by_page = [_entries_for(objects)]
    return expected_by_page, target_pages


_MATH_SYMBOL_CHARS = "≤≥≠≈±×÷·∂Σ∑∏∫√∞→←↔−⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹⁼⁽⁾ⁿ"
_MATH_SYMBOL_RE = re.compile("[" + re.escape(_MATH_SYMBOL_CHARS) + "]")


def _symbol_counts(text: Any) -> Counter[str]:
    return Counter(_MATH_SYMBOL_RE.findall(str(text or "")))


def _block_symbol_mismatches(
    page_entries: list[tuple[str, str]], blocks: list[str],
) -> list[dict[str, str]]:
    if not blocks:
        return []
    mismatches: list[dict[str, str]] = []
    block_keys = [coverage_key(block) for block in blocks]
    for ident, text in page_entries:
        expected = _symbol_counts(text)
        if not expected:
            continue
        key = math_coverage_key(text)
        if not key:
            continue
        matched = [i for i, bkey in enumerate(block_keys) if fuzzy_coverage_contains(key, bkey, 0.95)]
        if len(matched) != 1:
            continue
        observed = _symbol_counts(blocks[matched[0]])
        if expected != observed:
            mismatches.append({
                "id": ident, "code": "math_symbol_mismatch",
                "expected": " ".join(sorted(expected.elements())),
                "observed": " ".join(sorted(observed.elements())),
            })
    return mismatches


def _page_symbol_mismatches(page_entries: list[tuple[str, str]], observed: str) -> list[dict[str, str]]:
    expected: Counter[str] = Counter()
    for _ident, text in page_entries:
        expected.update(_symbol_counts(text))
    observed_counts = _symbol_counts(observed)
    mismatches: list[dict[str, str]] = []
    for sym, count in (expected - observed_counts).items():
        mismatches.append({"id": "page", "token": sym, "code": "math_symbol_mismatch", "side": "missing"})
    for sym, count in (observed_counts - expected).items():
        mismatches.append({"id": "page", "token": sym, "code": "math_symbol_mismatch", "side": "extra"})
    return mismatches


def _check_page_entries(
    page_entries: list[tuple[str, str]], observed: str, blocks: list[str],
    source_lang: str = "auto", target_lang: str = "auto",
) -> tuple[list[str], list[str], list[dict[str, str]], list[dict[str, str]],
           list[dict[str, str]], list[dict[str, str]]]:
    projected_page = math_coverage_key(observed)
    missing_ids: list[str] = []
    used_occurrences: dict[str, int] = {}
    for ident, text in page_entries:
        key = math_coverage_key(text)
        if not key:
            continue
        total = projected_page.count(key)
        used = used_occurrences.get(key, 0)
        if total > used:
            used_occurrences[key] = used + 1
            continue
        # Only fall back to fuzzy matching when the exact key is absent; if it
        # exists fewer times than expected, repeated-object coverage is missing.
        if total == 0 and fuzzy_coverage_contains(key, projected_page, 0.95):
            continue
        missing_ids.append(ident)
    missing_numbers: list[str] = []
    expected_joined = " ".join(text for _ident, text in page_entries)
    if expected_joined.strip() or observed.strip():
        comparison = numeric__compare(expected_joined, observed, source_lang=target_lang, target_lang=target_lang)
        if not comparison.get("match"):
            missing_numbers.extend(str(number) for number in comparison.get("missing", []))
            missing_numbers.extend(str(number) for number in comparison.get("extra", []))
    context = _ordered_number_check(page_entries, observed, target_lang)
    context.extend(_block_number_mismatches(page_entries, blocks, target_lang))
    symbol_mismatches = _block_symbol_mismatches(page_entries, blocks)
    if not symbol_mismatches:
        symbol_mismatches = _page_symbol_mismatches(page_entries, observed)
    observed_key = coverage_key(observed)
    observed_math = math_coverage_key(observed)
    missing_protected: list[dict[str, str]] = []
    missing_math: list[dict[str, str]] = []
    for ident, text in page_entries:
        for token in extract_protected_tokens(text):
            raw_token = str(token.get("token") or "")
            kind = str(token.get("kind") or "")
            if not raw_token:
                continue
            if kind.startswith("math"):
                present = math_coverage_key(raw_token) in observed_math
            else:
                present = raw_token in observed or (
                    bool(coverage_key(raw_token)) and coverage_key(raw_token) in observed_key
                )
            if not present:
                entry = {"id": ident, "token": raw_token}
                missing_protected.append(entry)
                if kind.startswith("math"):
                    missing_math.append(entry)
    return missing_ids, missing_numbers, context, missing_protected, missing_math, symbol_mismatches


def _check_figure_refs(
    pdf_path: Path, target_pages: list[dict[str, Any]], image_counts: list[int],
) -> list[str]:
    missing: list[str] = []
    expected_image_counts: list[int] = []
    for page in target_pages:
        expected_images = 0
        for obj in page.get("objects", []) if isinstance(page, dict) else []:
            if not isinstance(obj, dict):
                continue
            figure = obj.get("figure") if isinstance(obj.get("figure"), dict) else {}
            asset_path = figure.get("asset_path")
            if not isinstance(asset_path, str) or not asset_path:
                continue
            candidate = Path(pdf_path).parent / asset_path
            if not candidate.is_file():
                missing.append(str(obj.get("id")))
            if candidate.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}:
                expected_images += 1
        expected_image_counts.append(expected_images)
    for page_index, expected_images in enumerate(expected_image_counts):
        if expected_images > 0 and page_index < len(image_counts) and image_counts[page_index] < expected_images:
            missing.append(f"page:{page_index + 1}")
    return missing


def _verification_error(info: dict[str, Any], page_correspondence_ok: bool, missing_figure_refs: list[str],
                        missing_diacritics: list[str], missing_ids: list[str], missing_numbers: list[str],
                        number_context_mismatches: list[dict[str, str]], missing_protected: list[dict[str, str]],
                        missing_math: list[dict[str, str]],
                        symbol_mismatches: list[dict[str, str]]) -> str:
    if info["tofu"]:
        return "pdf_missing_glyph"
    if not page_correspondence_ok:
        return "target_pdf_page_correspondence_mismatch"
    if missing_figure_refs:
        return "target_pdf_figure_reference_mismatch"
    if missing_diacritics:
        return "pdf_missing_diacritics"
    if missing_ids:
        return "target_pdf_text_mismatch"
    if missing_numbers or number_context_mismatches:
        return "target_pdf_number_mismatch"
    if missing_protected or missing_math or symbol_mismatches:
        return "target_pdf_protected_content_mismatch"
    if info["layout_issues"]:
        return str(info["layout_issues"][0].get("code") or "pdf_layout_issue")
    return ""


def _verify_pdf(
    pdf_path: Path, objects: list[dict[str, Any]], target_doc: dict[str, Any],
    *, cpu_workers: int = 1,
) -> dict[str, Any]:
    info = _inspect_pdf(pdf_path, cpu_workers=cpu_workers)
    if info["error"]:
        return {"verified": False, "error": info["error"], "layout_issues": [],
                "missing_text_ids": [], "missing_diacritics": [], "missing_numbers": [],
                "number_context_mismatches": [], "missing_protected": [], "missing_math": [],
                "symbol_mismatches": [], "missing_figure_refs": []}
    layout = validate_pdf_layout(pdf_path, target_doc)
    info["layout_issues"] = layout["issues"]
    extracted = info["text"]
    source_language = str(target_doc.get("source_language") or "auto")
    target_language = str(target_doc.get("target_language") or "auto")
    page_texts = list(info.get("pages") or []) or [extracted]
    expected_by_page, target_pages = _expected_page_entries(objects, target_doc)
    page_correspondence_ok = not (target_pages and len(page_texts) != len(target_pages))
    page_blocks = list(info.get("page_blocks") or [])
    missing_ids: list[str] = []
    missing_numbers: list[str] = []
    number_context_mismatches: list[dict[str, str]] = []
    missing_protected: list[dict[str, str]] = []
    missing_math: list[dict[str, str]] = []
    symbol_mismatches: list[dict[str, str]] = []
    for page_index, page_entries in enumerate(expected_by_page):
        observed = page_texts[page_index] if page_index < len(page_texts) else ""
        blocks = page_blocks[page_index] if page_index < len(page_blocks) else []
        ids, numbers, context, protected, math_missing, symbols = _check_page_entries(
            page_entries, observed, blocks, source_lang=source_language, target_lang=target_language,
        )
        missing_ids.extend(ids)
        missing_numbers.extend(numbers)
        number_context_mismatches.extend(context)
        missing_protected.extend(protected)
        missing_math.extend(math_missing)
        symbol_mismatches.extend(symbols)
    missing_figure_refs = _check_figure_refs(pdf_path, target_pages, list(info.get("image_counts") or []))
    expected_texts = [entry for entries in expected_by_page for entry in entries]
    required_diacritics = sorted({
        ch for _ident, text in expected_texts
        for ch in unicodedata.normalize("NFC", text)
        if 0x00C0 <= ord(ch) <= 0x024F and ch.isalpha()
    })
    extracted_folded = unicodedata.normalize("NFC", extracted).casefold()
    missing_diacritics = [ch for ch in required_diacritics if ch.casefold() not in extracted_folded]
    verified = (page_correspondence_ok and not missing_ids and not missing_diacritics and not missing_numbers
                and not number_context_mismatches and not missing_protected and not missing_math
                and not symbol_mismatches
                and not missing_figure_refs and not info["tofu"] and not info["layout_issues"])
    error = _verification_error(
        info, page_correspondence_ok, missing_figure_refs, missing_diacritics, missing_ids,
        missing_numbers, number_context_mismatches, missing_protected, missing_math, symbol_mismatches,
    )
    return {
        "verified": verified, "error": error,
        "missing_text_ids": missing_ids, "missing_diacritics": missing_diacritics,
        "missing_numbers": missing_numbers, "number_context_mismatches": number_context_mismatches,
        "missing_protected": missing_protected, "missing_math": missing_math,
        "symbol_mismatches": symbol_mismatches,
        "missing_figure_refs": missing_figure_refs,
        "page_correspondence_ok": page_correspondence_ok,
        "layout_issues": info["layout_issues"],
        "layout_action": layout.get("action"), "layout_reasons": layout.get("reasons", []),
        "fonts": info["fonts"], "tofu": info["tofu"],
    }


verify_target_pdf = _verify_pdf
