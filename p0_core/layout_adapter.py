"""Adapter from PyMuPDF page extraction to the shared renderer-agnostic LayoutValidator."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from p0_core.quality import (
    BlockKind,
    BoundingBox,
    LayoutValidator,
    MISSING_GLYPH_CHARS,
    QualityPolicy,
    RenderedBlock,
    RenderedDocumentSnapshot,
    RenderedPage,
)
from p0_core.schema import kind_group
from p0_core.text_utils import coverage_key
import re

_MATH_SYMBOL_RE = re.compile(r"[=+\-−*/^_∑∏∫∂ΔΣ√≤≥≠≈±×÷·]")


def _block_kind(obj: dict[str, Any] | None) -> BlockKind:
    if obj is None:
        return BlockKind.PARAGRAPH
    group = kind_group(obj.get("kind"))
    if group == "figure":
        return BlockKind.FIGURE
    if group == "table":
        return BlockKind.TABLE
    if group == "equation":
        return BlockKind.EQUATION
    if group == "heading":
        return BlockKind.HEADING
    if group in {"caption", "note"}:
        return BlockKind.CAPTION
    return BlockKind.PARAGRAPH


def _issue_dict(issue: Any, segment_ids: set[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "code": issue.rule_id or issue.subtype,
        "source": "quality_layout",
        "category": issue.category.value,
        "subtype": issue.subtype,
        "severity": issue.severity.value,
        "hard_gate": bool(issue.is_hard_gate),
        "message": issue.explanation,
    }
    seg_id = str(issue.segment_id or "")
    if seg_id in segment_ids:
        payload["id"] = seg_id
    return payload


def _raw_pdf_layout_blocks(page: Any) -> list[tuple[Any, ...]]:
    raw_blocks: list[tuple[Any, ...]] = []
    for dict_block in page.get_text("dict").get("blocks", []):
        if int(dict_block.get("type") or 0) == 1:
            box = dict_block.get("bbox", (0, 0, 0, 0))
            raw_blocks.append((box[0], box[1], box[2], box[3], "", 0, 1))
            continue
        for line in dict_block.get("lines", []) or []:
            box = line.get("bbox", (0, 0, 0, 0))
            line_text = "".join(str(span.get("text") or "") for span in line.get("spans", []) or [])
            raw_blocks.append((box[0], box[1], box[2], box[3], line_text, 0, 0))
    return raw_blocks


def _match_layout_object(
    keyed: list[tuple[str, dict[str, Any]]], block_text: str,
    x0: float, y0: float, x1: float, y1: float,
) -> dict[str, Any] | None:
    bkey = coverage_key(block_text)
    matched: tuple[str, dict[str, Any]] | None = None
    best_score = -1.0
    line_area = max(1.0, (float(x1) - float(x0)) * (float(y1) - float(y0)))
    for okey, candidate in keyed:
        if not (okey and bkey and (okey in bkey or bkey in okey)):
            continue
        score = 0.0
        cbox = candidate.get("bbox")
        if isinstance(cbox, list) and len(cbox) == 4:
            try:
                cx0, cy0, cx1, cy1 = [float(v) for v in cbox]
                ix = min(float(x1), max(cx0, cx1)) - max(float(x0), min(cx0, cx1))
                iy = min(float(y1), max(cy0, cy1)) - max(float(y0), min(cy0, cy1))
                score = max(0.0, ix) * max(0.0, iy) / line_area
            except (TypeError, ValueError):
                score = 0.0
        if bkey == okey:
            score += 1.0
        if matched is None or score > best_score or (score == best_score and len(okey) > len(matched[0])):
            matched = (okey, candidate)
            best_score = score
    return matched[1] if matched is not None else None


def _snapshot_page(
    page: Any, page_no: int, page_objects: list[dict[str, Any]],
    fallback_objects: list[dict[str, Any]],
) -> RenderedPage:
    keyed = [
        (coverage_key(o.get("target_text")), o)
        for o in (page_objects or fallback_objects)
        if coverage_key(o.get("target_text"))
    ]
    rect = page.rect
    content = BoundingBox(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
    blocks: list[RenderedBlock] = []
    segment_block_index: dict[str, int] = {}
    for index, raw in enumerate(_raw_pdf_layout_blocks(page), 1):
        if len(raw) < 7:
            continue
        x0, y0, x1, y1, text, _number, btype = raw[:7]
        block_text = str(text or "")
        stripped = block_text.strip()
        obj = None
        figure_id = None
        if int(btype) == 1:
            kind = BlockKind.FIGURE
            segment_id = None
        else:
            obj = _match_layout_object(keyed, block_text, x0, y0, x1, y1)
            kind = _block_kind(obj)
            if (
                kind is not BlockKind.EQUATION
                and stripped
                and len(stripped) <= 8
                and not re.search(r"[A-Za-zÀ-ÿ]{3,}", stripped)
                and (
                    len(stripped) <= 3
                    or _MATH_SYMBOL_RE.search(stripped)
                    or not any(ch.isalpha() for ch in stripped)
                )
            ):
                continue
            segment_id = str(obj.get("id")) if obj is not None else None
            if kind is BlockKind.FIGURE and obj is not None:
                figure_id = str(obj.get("id"))
        block = RenderedBlock(
            block_id=f"p{page_no}_b{index}", page_number=page_no, kind=kind,
            bbox=BoundingBox(float(x0), float(y0), float(x1), float(y1)),
            text=block_text, segment_id=segment_id, figure_id=figure_id,
            has_missing_glyph=any(ch in block_text for ch in MISSING_GLYPH_CHARS),
        )
        if segment_id and segment_id in segment_block_index:
            prev_index = segment_block_index[segment_id]
            prev = blocks[prev_index]
            blocks[prev_index] = RenderedBlock(
                block_id=prev.block_id, page_number=prev.page_number, kind=prev.kind,
                bbox=BoundingBox(
                    min(prev.bbox.x0, block.bbox.x0), min(prev.bbox.y0, block.bbox.y0),
                    max(prev.bbox.x1, block.bbox.x1), max(prev.bbox.y1, block.bbox.y1),
                ),
                text=(prev.text + "\n" + block.text) if prev.text else block.text,
                segment_id=prev.segment_id, figure_id=prev.figure_id,
                has_missing_glyph=prev.has_missing_glyph or block.has_missing_glyph,
            )
        else:
            if segment_id:
                segment_block_index[segment_id] = len(blocks)
            blocks.append(block)
    return RenderedPage(page_number=page_no, content_bbox=content, blocks=tuple(blocks))


def snapshot_from_pdf(pdf_path: Path | str, target_doc: dict[str, Any]) -> RenderedDocumentSnapshot:
    """Adapt PyMuPDF extracted blocks into the quality package's layout snapshot."""
    import pymupdf

    target_pages = list(target_doc.get("pages", []))
    objects = [o for p in target_pages for o in p.get("objects", []) if isinstance(o, dict)]
    pages: list[RenderedPage] = []
    with pymupdf.open(str(pdf_path)) as pdf:
        for page_no, page in enumerate(pdf, 1):
            page_meta = target_pages[page_no - 1] if page_no - 1 < len(target_pages) else {}
            page_objects = [o for o in page_meta.get("objects", []) if isinstance(o, dict)]
            pages.append(_snapshot_page(page, page_no, page_objects, objects))
    lock_id = str(target_doc.get("lock_id") or "target")
    return RenderedDocumentSnapshot(document_id=lock_id, document_revision=lock_id, pages=tuple(pages))


def validate_pdf_layout(
    pdf_path: Path | str,
    target_doc: dict[str, Any],
    *,
    policy: QualityPolicy | None = None,
) -> dict[str, Any]:
    """Run the shared renderer-agnostic layout validator on a compiled PDF."""
    snapshot = snapshot_from_pdf(pdf_path, target_doc)
    result = LayoutValidator().validate_snapshot(snapshot, policy or QualityPolicy())
    segment_ids = {str(o.get("id")) for p in target_doc.get("pages", []) for o in p.get("objects", []) if isinstance(o, dict)}
    issues = [_issue_dict(issue, segment_ids) for issue in result.issues]
    return {
        "action": result.action.value,
        "reasons": list(result.reasons),
        "issues": issues,
        "hard_failure_count": sum(1 for issue in result.issues if issue.is_hard_gate),
        "release": result.action.value == "release",
    }


__all__ = ["snapshot_from_pdf", "validate_pdf_layout"]
