from __future__ import annotations
from core.errors import BudgetExceededError
import re
from pathlib import Path
from typing import Any
from core.decisions import load_decisions
from core.geometry import (
    bbox_area as _area, bbox_overlap_ratio as _overlap_ratio, parse_bbox,
    x_overlap_ratio as _x_overlap_ratio,
)
from core.io_utils import read_json, sha256_bytes, sha256_file, write_bytes_atomic, write_json
from core.layout_render import expand_figure_bbox, pdf_text_lines_with_text
from core.phase_contract import resolve_resource_limits
from core.phase_helpers import committed_artifact_path
from core.protocols import TranslationProvider, VisionProvider
from core.pre_translation import extract_protected_tokens, mask_protected
from core.text_utils import coverage_key, safe_filename_stem
from core.schema import is_visual_kind
from core.usage_tracker import invoke_tracked_callable, invoke_tracked_mapping, run_bounded

_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_CAPTION_RE = re.compile(r"^\s*(?:fig(?:ure)?\.?)\s*(\d+)\b", re.IGNORECASE)
_ANY_CAPTION_RE = re.compile(r"\bfig(?:ure)?\.?\s*(\d+)\b", re.IGNORECASE)


def _is_visual(obj: dict[str, Any]) -> bool:
    kind = str(obj.get("kind") or "").casefold()
    if not is_visual_kind(kind):
        return False
    if kind == "visual":
        # Raw vision "visual" hints are only figures when described content exists.
        return bool(str(obj.get("text") or "").strip() or obj.get("labels"))
    return True


def _caption_number(text: Any) -> str | None:
    match = _CAPTION_RE.match(str(text or ""))
    return match.group(1) if match else None


def _block_box(block: Any) -> list[float] | None:
    if not isinstance(block, dict):
        return None
    return parse_bbox(block.get("bbox"))
def _refine_figure_bbox(fig_box: list[float], blocks: list[Any]) -> list[float]:
    """Trim a visual bbox that overlaps the start of a caption below the figure."""
    trimmed = list(fig_box)
    for block in blocks:
        box = _block_box(block)
        if box is None or not _ANY_CAPTION_RE.search(str(block.get("text") or "")):
            continue
        if _x_overlap_ratio(fig_box, box) < 0.5:
            continue
        overlap = min(fig_box[3], box[3]) - max(fig_box[1], box[1])
        if overlap > 10 and fig_box[1] + 10 < box[1] < fig_box[3]:
            trimmed[3] = min(trimmed[3], box[1] - 1.0)
    return trimmed


def _native_caption_box(num: str, ref_box: list[float], blocks: list[Any]) -> list[float] | None:
    pattern = re.compile(rf"\bfig(?:ure)?\.?\s*{re.escape(num)}\b", re.IGNORECASE)
    candidates: list[tuple[float, list[float]]] = []
    for block in blocks:
        box = _block_box(block)
        if box is None or not pattern.search(str(block.get("text") or "")):
            continue
        ratio = _x_overlap_ratio(ref_box, box)
        if ratio > 0:
            candidates.append((ratio, box))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1][1]))
    return candidates[0][1]


def _caption_belongs_to_figure(caption_box: list[float], figure_box: list[float]) -> bool:
    if _x_overlap_ratio(caption_box, figure_box) < 0.5:
        return False
    gap = caption_box[1] - figure_box[3]
    return -15.0 <= gap <= 30.0


def _synthetic_figure_box(
    caption_box: list[float], blocks: list[Any], page_w: float, page_h: float
) -> list[float] | None:
    cap_x0, cap_y0, cap_x1, _cap_y1 = caption_box
    previous: list[float] = []
    for block in blocks:
        box = _block_box(block)
        if box is None or box[3] > cap_y0 + 2 or box[1] >= cap_y0:
            continue
        if _x_overlap_ratio(caption_box, box) >= 0.4:
            previous.append(box)
    top = max((box[3] for box in previous), default=cap_y0 - 120.0) + 1.0
    if cap_y0 - top < 25.0:
        return None
    box = [
        max(0.0, cap_x0 - 6.0),
        max(0.0, top),
        min(page_w or cap_x1 + 10.0, cap_x1 + 10.0),
        min(page_h or cap_y0 - 1.0, cap_y0 - 1.0),
    ]
    return box if box[3] - box[1] >= 25.0 and box[2] - box[0] >= 20.0 else None


def _source_asset(assets: list[dict[str, Any]], bbox: list[float]) -> dict[str, Any] | None:
    best: tuple[float, dict[str, Any]] | None = None
    for asset in assets:
        abox = asset.get("bbox")
        if asset.get("source_phase") != "ingest" or not isinstance(abox, list) or len(abox) != 4:
            continue
        try:
            box = [float(v) for v in abox]
            inter = max(0.0, min(bbox[2], box[2]) - max(bbox[0], box[0])) * max(
                0.0, min(bbox[3], box[3]) - max(bbox[1], box[1]),
            )
            union = _area(bbox) + _area(box) - inter
            ratio = inter / union if union > 0 else 0.0
        except (TypeError, ValueError):
            continue
        if ratio > 0 and (best is None or ratio > best[0]):
            best = (ratio, asset)
    return best[1] if best else None


def _has_letters(text: str) -> bool:
    return bool(_LETTER_RE.search(mask_protected(text)))


def _wrap_lines(text: str, font: Any, font_size: float, width: float) -> list[str] | None:
    lines: list[str] = []
    current = ""
    for word in text.split():
        if font.text_length(word, font_size) > width + 1e-6:
            return None
        candidate = f"{current} {word}".strip()
        if not current or font.text_length(candidate, font_size) <= width + 1e-6:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _orient_embedded_image(
    source_bytes: bytes, asset_box: list[float] | None, rotation: int, dpi: float = 144.0,
) -> bytes:
    """Rotate raw PDF XObject image bytes into upright page coordinate space when page is rotated."""
    rot = int(rotation or 0) % 360
    if rot == 0 or not source_bytes:
        return source_bytes
    try:
        import pymupdf
        if isinstance(asset_box, list) and len(asset_box) == 4:
            w = max(1.0, float(asset_box[2]) - float(asset_box[0]))
            h = max(1.0, float(asset_box[3]) - float(asset_box[1]))
        else:
            with pymupdf.open(stream=source_bytes) as probe:
                rect = probe[0].rect
                w, h = (
                    (float(rect.height), float(rect.width))
                    if rot in (90, 270)
                    else (float(rect.width), float(rect.height))
                )
        doc = pymupdf.open()
        try:
            page = doc.new_page(width=max(1.0, w), height=max(1.0, h))
            page.insert_image(
                pymupdf.Rect(0, 0, max(1.0, w), max(1.0, h)),
                stream=source_bytes,
                rotate=rot,
            )
            return page.get_pixmap(dpi=max(72, int(round(dpi)))).tobytes("png")
        finally:
            doc.close()
    except Exception:  # noqa: BLE001 - renderer boundary
        return source_bytes


def _crop_extracted_image(
    source_bytes: bytes, asset_box: list[float], fig_box: list[float], dpi: float,
    *, rotation: int = 0,
) -> bytes | None:
    """Crop an extracted embedded image (never a page snapshot) to the figure bbox."""
    try:
        import pymupdf
        ax0, ay0, ax1, ay1 = [float(v) for v in asset_box]
        asset_w, asset_h = max(1.0, ax1 - ax0), max(1.0, ay1 - ay0)
        clip_box = [
            max(0.0, min(asset_w, float(fig_box[0]) - ax0)),
            max(0.0, min(asset_h, float(fig_box[1]) - ay0)),
            max(0.0, min(asset_w, float(fig_box[2]) - ax0)),
            max(0.0, min(asset_h, float(fig_box[3]) - ay0)),
        ]
        if clip_box[2] <= clip_box[0] or clip_box[3] <= clip_box[1]:
            return None
        rot = int(rotation or 0) % 360
        doc = pymupdf.open()
        try:
            page = doc.new_page(width=asset_w, height=asset_h)
            page.insert_image(
                pymupdf.Rect(0, 0, asset_w, asset_h), stream=source_bytes, rotate=rot,
            )
            pixmap = page.get_pixmap(clip=pymupdf.Rect(*clip_box), dpi=max(72, int(round(dpi))))
            return pixmap.tobytes("png")
        finally:
            doc.close()
    except Exception:  # noqa: BLE001 - renderer boundary
        return None


def _native_asset_dpi(source_asset: dict[str, Any], fallback: float = 300.0) -> float:
    try:
        pixels = float(source_asset.get("width") or 0)
        box = source_asset.get("bbox")
        if pixels > 0 and isinstance(box, list) and len(box) == 4:
            width_pt = float(box[2]) - float(box[0])
            if width_pt > 0:
                return min(300.0, max(144.0, pixels / (width_pt / 72.0)))
    except (TypeError, ValueError):
        pass
    return fallback


def _fit_label(text: str, width: float, height: float, min_font: float) -> dict[str, Any] | None:
    try:
        import pymupdf
        font = pymupdf.Font("helv")
    except Exception:  # noqa: BLE001 - renderer boundary
        return None
    size = 12.0
    while size >= min_font - 1e-6:
        lines = _wrap_lines(text, font, size, max(width, 1.0))
        if lines is not None and len(lines) * size * 1.25 <= height + 1e-6:
            return {"lines": lines, "font_size": round(size, 2)}
        size -= 0.5
    return None


def _render_png(out_path: Path, fig_w: float, fig_h: float, source_bytes: bytes | None,
                placements: list[dict[str, Any]]) -> None:
    import pymupdf
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=max(1.0, fig_w), height=max(1.0, fig_h))
        if source_bytes:
            try:
                page.insert_image(pymupdf.Rect(0, 0, max(1.0, fig_w), max(1.0, fig_h)), stream=source_bytes)
            except (OSError, RuntimeError, TypeError, ValueError):
                pass
        for placement in placements:
            box = placement["render_bbox"]
            try:
                page.draw_rect(
                    pymupdf.Rect(*box), color=None, fill=(1, 1, 1), overlay=True,
                )
            except (OSError, RuntimeError, TypeError, ValueError):
                pass
        for placement in placements:
            box = placement["render_bbox"]
            try:
                page.insert_textbox(
                    pymupdf.Rect(*box), "\n".join(placement["lines"]),
                    fontsize=float(placement["font_size"]), fontname="helv",
                )
            except (OSError, RuntimeError, TypeError, ValueError):
                pass
        pixmap = page.get_pixmap(dpi=144)
        write_bytes_atomic(out_path, pixmap.tobytes("png"))
    finally:
        doc.close()


def _embedded_native_labels(oid: str, fig_box: list[float], blocks: list[Any],
                            existing: list[dict[str, Any]],
                            standalone_objects: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Derive missing figure labels from native text blocks inside the figure box."""
    if not blocks:
        return []
    standalone_boxes: list[list[float]] = []
    for obj in standalone_objects or []:
        if not isinstance(obj, dict) or _is_visual(obj):
            continue
        box = parse_bbox(obj.get("bbox"))
        if box is not None:
            standalone_boxes.append(box)
    existing_boxes: list[list[float]] = []
    existing_texts: set[str] = set()
    existing_ids: set[str] = set()
    for label in existing:
        if not isinstance(label, dict):
            continue
        lid = str(label.get("label_id") or "")
        if lid:
            existing_ids.add(lid)
        text = " ".join(str(label.get("text") or label.get("source_text") or "").split()).casefold()
        if text:
            existing_texts.add(text)
        box = label.get("bbox")
        if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
            existing_boxes.append([float(v) for v in box])
    fx0, fy0, fx1, fy1 = [float(v) for v in fig_box]
    added: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict) or block.get("furniture"):
            continue
        text = " ".join(str(block.get("text") or "").split())
        if not text or len(text) > 300 or not _has_letters(text):
            continue
        if _CAPTION_RE.match(text) or re.match(r"^\s*table\s+\d+", text, re.IGNORECASE):
            continue
        box = block.get("bbox")
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            continue
        bx = [float(v) for v in box]
        bx0, by0, bx1, by1 = [min(bx[0], bx[2]), min(bx[1], bx[3]), max(bx[0], bx[2]), max(bx[1], bx[3])]
        if bx0 < fx0 - 1.0 or by0 < fy0 - 1.0 or bx1 > fx1 + 1.0 or by1 > fy1 + 1.0:
            continue
        norm = text.casefold()
        if norm in existing_texts:
            continue
        if any(_overlap_ratio([bx0, by0, bx1, by1], eb) >= 0.5 for eb in existing_boxes):
            continue
        if any(_overlap_ratio([bx0, by0, bx1, by1], sb) >= 0.35 for sb in standalone_boxes):
            continue
        lid = f"{oid}_nl{len(added) + 1}"
        while lid in existing_ids:
            lid += "_x"
        existing_ids.add(lid)
        existing_texts.add(norm)
        existing_boxes.append([bx0, by0, bx1, by1])
        added.append({"label_id": lid, "text": text, "source_text": text, "bbox": [bx0, by0, bx1, by1],
                      "native_block_id": block.get("id")})
    return added


def _load_figure_context(
    project: Path, config: dict[str, Any],
    *, s1_dir: Path | None = None, context_path: Path | None = None,
) -> dict[str, Any]:
    if s1_dir is not None:
        s1_root = Path(s1_dir)
        source_pdf = s1_root / "source.pdf"
        extracted_path = s1_root / "extracted.json"
        p1_assets_dir = s1_root / "assets"
        model_path = s1_root / "locked" / "document_model.json"
        lock_path = s1_root / "source_lock.json"
    else:
        p7_dir = committed_artifact_path(project, "ingest")
        p1_dir = committed_artifact_path(project, "ingest")
        source_pdf = p1_dir / "source.pdf"
        extracted_path = p1_dir / "extracted.json"
        p1_assets_dir = p1_dir / "assets"
        model_path = p7_dir / "locked" / "document_model.json"
        lock_path = p7_dir / "source_lock.json"
    extracted = read_json(extracted_path) if extracted_path.is_file() else {}
    native_by_page: dict[int, list[Any]] = {}
    rotation_by_page: dict[int, int] = {}
    for page in extracted.get("pages", []):
        if not isinstance(page, dict):
            continue
        pno = int(page.get("page") or 0)
        rotation_by_page[pno] = int(page.get("rotation") or 0)
        blocks = list(page.get("blocks") or [])
        origin = page.get("origin")
        if (
            not page.get("origin_normalized")
            and isinstance(origin, (list, tuple))
            and len(origin) == 2
        ):
            try:
                dx, dy = float(origin[0]), float(origin[1])
            except (TypeError, ValueError):
                dx, dy = 0.0, 0.0
            if dx != 0.0 or dy != 0.0:
                normalized_blocks: list[Any] = []
                for blk in blocks:
                    box = parse_bbox(blk.get("bbox")) if isinstance(blk, dict) else None
                    if box is not None:
                        blk = {
                            **blk,
                            "bbox": [
                                round(box[0] - dx, 3),
                                round(box[1] - dy, 3),
                                round(box[2] - dx, 3),
                                round(box[3] - dy, 3),
                            ],
                        }
                    normalized_blocks.append(blk)
                blocks = normalized_blocks
        native_by_page[pno] = blocks
    model = read_json(model_path)
    lock = read_json(lock_path)
    ctx_file = (
        Path(context_path)
        if context_path is not None
        else committed_artifact_path(project, "translate", "context.json")
    )
    context = read_json(ctx_file) if ctx_file.is_file() else {}
    return {
        "source_pdf": source_pdf, "p1_assets_dir": p1_assets_dir,
        "native_by_page": native_by_page, "rotation_by_page": rotation_by_page,
        "model": model, "lock": lock,
        "glossary": dict(context.get("glossary") or config.get("glossary") or {}),
        "source_lang": str(context.get("source_lang") or config.get("source_language") or "en"),
        "target_lang": str(context.get("target_lang") or config.get("target_language") or "hu"),
        "decisions": load_decisions(project, config),
    }


def _figure_targets(
    page: dict[str, Any], blocks: list[Any], source_lines: list[tuple[list[float], str]],
) -> list[tuple[dict[str, Any], list[float]]]:
    page_w, page_h = float(page.get("width") or 0), float(page.get("height") or 0)
    objects = page.get("objects", [])
    targets: list[tuple[dict[str, Any], list[float]]] = []
    for obj in objects:
        if _is_visual(obj):
            if isinstance(obj.get("labels"), list) and obj.get("labels"):
                box = [float(v) for v in obj["bbox"]]
            else:
                box = _refine_figure_bbox([float(v) for v in obj["bbox"]], blocks)
                box = expand_figure_bbox(obj, objects, page_w, page_h, text_lines=source_lines)
            targets.append((obj, box))
    figure_boxes = [box for _obj, box in targets]
    for obj in objects:
        if _is_visual(obj):
            continue
        num = _caption_number(obj.get("text"))
        if not num:
            continue
        caption_box = _native_caption_box(num, [float(v) for v in obj["bbox"]], blocks)
        if caption_box is None:
            continue
        if any(_caption_belongs_to_figure(caption_box, figure_box) for figure_box in figure_boxes):
            continue
        box = _synthetic_figure_box(caption_box, blocks, page_w, page_h)
        if box is not None:
            targets.append((obj, box))
            figure_boxes.append(box)
    return targets


def _source_asset_payload(
    source_asset: dict[str, Any] | None, p1_assets_dir: Path, source_pdf: Path,
    pno: int, fig_box: list[float], *, rotation: int = 0,
) -> tuple[bytes | None, str | None, bytes | None]:
    if source_asset is None:
        return None, None, None
    candidate = p1_assets_dir / str(source_asset.get("source_file") or "")
    if not (candidate.is_file() and sha256_file(candidate) == source_asset.get("sha256")):
        return None, None, None
    raw_bytes = candidate.read_bytes()
    source_file = str(source_asset.get("source_file"))
    asset_box = source_asset.get("bbox")
    dpi = _native_asset_dpi(source_asset)
    cropped = None
    if (isinstance(asset_box, list) and len(asset_box) == 4
            and _area(asset_box) > 3.0 * max(_area(fig_box), 1.0)):
        cropped = _crop_extracted_image(
            raw_bytes, asset_box, fig_box, dpi, rotation=rotation,
        )
    oriented = _orient_embedded_image(
        raw_bytes, asset_box if isinstance(asset_box, list) else None, rotation, dpi,
    )
    if int(rotation or 0) % 360 != 0 and oriented is not raw_bytes:
        source_file = f"{Path(source_file).stem}.png"
    return oriented, source_file, cropped


def _fit_and_build_labels(
    oid: str,
    fig_box: list[float],
    label_specs: list[dict[str, Any]],
    translated_texts: list[str],
    min_font: float,
    page_w: float,
    page_h: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bool]:
    labels: list[dict[str, Any]] = []
    placements: list[dict[str, Any]] = []
    fit_failures: list[dict[str, Any]] = []
    any_translated = False
    for spec, target_text in zip(label_specs, translated_texts):
        label_id = spec["label_id"]
        source_text = spec["source_text"]
        disposition = spec["disposition"]
        raw = spec["raw"]
        if target_text != source_text:
            any_translated = True
        lbox = raw.get("bbox")
        if not (isinstance(lbox, list) and len(lbox) == 4):
            fit_failures.append({"figure_id": oid, "label_id": label_id, "code": "label_bbox_missing"})
            lbox = fig_box
        lbox = [float(v) for v in lbox]
        entry: dict[str, Any] = {
            "label_id": label_id, "source_text": source_text, "target_text": target_text,
            "bbox": lbox, "disposition": disposition,
        }
        if disposition == "translated" and target_text.strip():
            if (lbox[0] < fig_box[0] - 1 or lbox[1] < fig_box[1] - 1
                    or lbox[2] > fig_box[2] + 1 or lbox[3] > fig_box[3] + 1
                    or lbox[0] < -1 or lbox[1] < -1 or lbox[2] > page_w + 1 or lbox[3] > page_h + 1):
                fit_failures.append({"figure_id": oid, "label_id": label_id, "code": "label_not_contained"})
            else:
                width = max(1.0, lbox[2] - lbox[0])
                height = max(1.0, lbox[3] - lbox[1])
                fitted = _fit_label(target_text, width, height, min_font)
                if fitted is None:
                    fit_failures.append({"figure_id": oid, "label_id": label_id, "code": "label_text_overflow"})
                else:
                    entry["font_size"] = fitted["font_size"]
                    entry["lines"] = fitted["lines"]
                    placements.append({
                        "label_id": label_id, "lines": fitted["lines"],
                        "font_size": fitted["font_size"], "target_text": target_text,
                        "render_bbox": [lbox[0] - fig_box[0], lbox[1] - fig_box[1],
                                        lbox[2] - fig_box[0], lbox[3] - fig_box[1]],
                    })
        labels.append(entry)
    return labels, placements, fit_failures, any_translated


def _save_figure_asset(
    figures_dir: Path, safe_id: str, fig_box: list[float], source_bytes: bytes | None,
    source_file: str | None, cropped_bytes: bytes | None, placements: list[dict[str, Any]],
    any_translated: bool,
) -> tuple[Path, str, str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{safe_id}.png"
    if any_translated:
        background = cropped_bytes if cropped_bytes is not None else source_bytes
        _render_png(path, fig_box[2] - fig_box[0], fig_box[3] - fig_box[1], background, placements)
        return path, f"figures/{path.name}", sha256_file(path)
    if cropped_bytes is not None:
        write_bytes_atomic(path, cropped_bytes)
        return path, f"figures/{path.name}", sha256_bytes(cropped_bytes)
    path = figures_dir / f"{safe_id}{Path(source_file or '').suffix or '.bin'}"
    write_bytes_atomic(path, source_bytes or b"")
    return path, f"figures/{path.name}", sha256_bytes(source_bytes or b"")


def _batch_verify_figures(
    project: Path,
    config: dict[str, Any],
    verification_caller: VisionProvider | None,
    mock_mode: bool,
    verify_tasks: list[dict[str, Any]],
    target_lang: str,
) -> list[dict[str, Any]]:
    """Run all rendered figure visual verifications in a single bounded worker pool."""
    if not verify_tasks:
        return []
    if not callable(verification_caller):
        if mock_mode:
            return []
        return [{"figure_id": task["oid"], "code": "figure_verification_missing"} for task in verify_tasks]

    def _verify_one(task: dict[str, Any]) -> list[dict[str, Any]]:
        oid = task["oid"]
        fig_box = task["fig_box"]
        expected = task["expected"]
        try:
            response = invoke_tracked_mapping(
                verification_caller,
                {"page": task["pno"], "figure_id": oid, "snapshot_path": str(task["path"]),
                 "width": round(fig_box[2] - fig_box[0], 3),
                 "height": round(fig_box[3] - fig_box[1], 3),
                 "labels": expected, "target_language": target_lang},
                project=project, phase="translate", config=config,
                default_provider="figure_verification", default_model="vision",
            )
            regions = response.get("regions") if isinstance(response, dict) else []
            observed = coverage_key(" ".join(str(x.get("text") or "") for x in regions or [] if isinstance(x, dict)))
            missing_labels = [text for text in expected if coverage_key(text) and coverage_key(text) not in observed]
            if missing_labels:
                return [{"figure_id": oid, "code": "rendered_label_text_missing", "labels": missing_labels}]
            return []
        except BudgetExceededError:
            raise
        except Exception:  # noqa: BLE001 - verifier failure fails closed
            return [{"figure_id": oid, "code": "figure_visual_verification_failed"}]

    nested = run_bounded(_verify_one, verify_tasks, config.get("provider_max_workers"))
    return [failure for group in nested for failure in group]


def _collect_figure_jobs(
    ctx: dict[str, Any],
    out_dir: Path,
    translator: TranslationProvider | None,
    mock_mode: bool,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, dict[str, Any]]], dict[str, Any] | None]:
    """Collect figure targets and translatable label jobs across all pages."""
    model, decisions = ctx["model"], ctx["decisions"]
    glossary, target_lang = ctx["glossary"], ctx["target_lang"]
    figure_items: list[dict[str, Any]] = []
    translation_jobs: list[tuple[int, int, dict[str, Any]]] = []

    for page in model.get("pages", []):
        pno = int(page.get("page") or 0)
        page_w, page_h = float(page.get("width") or 0), float(page.get("height") or 0)
        assets = [a for a in page.get("assets") or [] if isinstance(a, dict)]
        blocks = ctx["native_by_page"].get(pno, [])
        rotation = int(ctx.get("rotation_by_page", {}).get(pno) or page.get("rotation") or 0)
        source_lines = pdf_text_lines_with_text(ctx["source_pdf"], pno) if ctx["source_pdf"].is_file() else []
        standalone_objects = [o for o in page.get("objects", []) if isinstance(o, dict)]

        for obj, fig_box in _figure_targets(page, blocks, source_lines):
            oid = str(obj["id"])
            raw_labels = list(obj.get("labels")) if isinstance(obj.get("labels"), list) else []
            source_asset = _source_asset(assets, fig_box)
            source_bytes, source_file, cropped_bytes = _source_asset_payload(
                source_asset, ctx["p1_assets_dir"], ctx["source_pdf"], pno, fig_box,
                rotation=rotation,
            )
            if raw_labels or source_bytes is not None:
                raw_labels.extend(_embedded_native_labels(
                    oid, fig_box, blocks, raw_labels, standalone_objects=standalone_objects,
                ))
            if not raw_labels and source_bytes is None:
                continue

            fig_idx = len(figure_items)
            label_specs: list[dict[str, Any]] = []
            translated_texts: list[str] = []
            for idx, raw in enumerate(raw_labels, 1):
                if not isinstance(raw, dict):
                    continue
                label_id = str(raw.get("label_id") or f"{oid}_l{idx}")
                source_text = str(raw.get("text") or raw.get("source_text") or "")
                target_text = source_text
                disposition = "protected"
                if label_id in decisions:
                    target_text = decisions[label_id]
                    disposition = "translated"
                elif _has_letters(source_text):
                    if callable(translator):
                        label_glossary_hits = {
                            term: value for term, value in glossary.items()
                            if str(term) and str(term).casefold() in source_text.casefold()
                        }
                        payload = {
                            "label_id": label_id, "text": source_text, "source_text": source_text,
                            "object_id": oid, "page": pno, "kind": obj.get("kind", "figure"),
                            "protected_tokens": extract_protected_tokens(source_text),
                            "glossary_hits": label_glossary_hits,
                        }
                        translation_jobs.append((fig_idx, len(label_specs), payload))
                        target_text = ""
                    elif mock_mode:
                        target_text = f"[{target_lang.upper()}] {source_text}"
                    else:
                        return [], [], {
                            "passed": False, "error": "figure_translator_missing",
                            "doc": {"schema_version": 1, "lock_id": ctx["lock"].get("lock_id", ""),
                                    "source_language": ctx["source_lang"], "target_language": target_lang,
                                    "page_count": model.get("page_count", 0), "figures": {}},
                            "model": model, "out_dir": out_dir, "asset_paths": [], "fit_failures": [],
                            "min_font_size": 6.0, "decisions": decisions,
                        }
                    disposition = "translated"
                label_specs.append({
                    "label_id": label_id, "source_text": source_text,
                    "disposition": disposition, "raw": raw,
                })
                translated_texts.append(target_text)

            figure_items.append({
                "oid": oid, "pno": pno, "obj": obj, "fig_box": fig_box,
                "page_w": page_w, "page_h": page_h,
                "source_asset": source_asset, "source_bytes": source_bytes,
                "source_file": source_file, "cropped_bytes": cropped_bytes,
                "label_specs": label_specs, "translated_texts": translated_texts,
            })
    return figure_items, translation_jobs, None


def translate_images(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, s1_dir: Path | None = None, context_path: Path | None = None,
) -> dict[str, Any]:
    ctx = _load_figure_context(project, config, s1_dir=s1_dir, context_path=context_path)
    model, lock, decisions = ctx["model"], ctx["lock"], ctx["decisions"]
    glossary, target_lang = ctx["glossary"], ctx["target_lang"]
    translator: TranslationProvider | None = config.get("figure_translator") or config.get("translator")
    min_font = float(config.get("min_readable_font_size") or 6.0)
    figures_dir = out_dir / "figures"
    figures: dict[str, Any] = {}
    fit_failures: list[dict[str, Any]] = []
    verification_caller: VisionProvider | None = (
        config.get("figure_verification_caller") or config.get("verification_vision_caller")
    )
    asset_paths: list[tuple[str, Path]] = []
    mock_mode = bool(config.get("mock_mode"))

    # 1. Collect all figure work items and translatable labels across all pages.
    figure_items, translation_jobs, error_res = _collect_figure_jobs(ctx, out_dir, translator, mock_mode)
    if error_res is not None:
        error_res["min_font_size"] = min_font
        return error_res

    # 2. Batch-translate all figure labels in a single bounded worker pool.
    if translation_jobs:
        def _translate_label(job: tuple[int, int, dict[str, Any]]) -> str:
            _fig_idx, _lbl_idx, payload = job
            return str(invoke_tracked_callable(
                translator, payload, glossary, project=project, phase="translate",
                config=config, default_provider="figure_translator", default_model="figure_translator",
            ))

        results = run_bounded(_translate_label, translation_jobs, config.get("provider_max_workers"))
        for (fig_idx, lbl_idx, _payload), translated in zip(translation_jobs, results):
            figure_items[fig_idx]["translated_texts"][lbl_idx] = translated

    # 3. Fit labels, render updated figure PNGs, and collect verification jobs in parallel.
    cpu_workers = resolve_resource_limits(config)["cpu"]

    def _render_figure_item(item: dict[str, Any]) -> dict[str, Any]:
        oid = item["oid"]
        pno = item["pno"]
        obj = item["obj"]
        fig_box = item["fig_box"]
        source_asset = item["source_asset"]
        source_bytes = item["source_bytes"]
        source_file = item["source_file"]
        cropped_bytes = item["cropped_bytes"]
        labels, placements, label_failures, any_translated = _fit_and_build_labels(
            oid, fig_box, item["label_specs"], item["translated_texts"],
            min_font, item["page_w"], item["page_h"],
        )
        disposition = "translated" if any_translated else ("protected" if labels else "non_linguistic")
        safe_id = safe_filename_stem(oid)
        asset_file = asset_sha = None
        asset_entry: tuple[str, Path] | None = None
        verify_task: dict[str, Any] | None = None
        if any_translated or cropped_bytes is not None or (source_bytes is not None and source_file is not None):
            path, asset_file, asset_sha = _save_figure_asset(
                figures_dir, safe_id, fig_box, source_bytes, source_file,
                cropped_bytes, placements, any_translated,
            )
            asset_entry = (f"figure_asset_{safe_id}", path)
            if any_translated:
                expected = [str(e.get("target_text") or "") for e in labels if e.get("disposition") == "translated"]
                verify_task = {
                    "pno": pno, "oid": oid, "path": path,
                    "fig_box": fig_box, "expected": expected,
                }
        figure_record = {
            "page": pno, "kind": obj.get("kind", "figure"), "bbox": fig_box,
            "disposition": disposition,
            "source_asset": {"file": source_file, "sha256": source_asset.get("sha256")} if source_asset else None,
            "asset_file": asset_file, "asset_sha256": asset_sha,
            "cropped_to_bbox": cropped_bytes is not None, "labels": labels,
        }
        return {
            "oid": oid,
            "figure_record": figure_record,
            "label_failures": label_failures,
            "asset_entry": asset_entry,
            "verify_task": verify_task,
        }

    verify_tasks: list[dict[str, Any]] = []
    for rendered in run_bounded(_render_figure_item, figure_items, cpu_workers):
        fit_failures.extend(rendered["label_failures"])
        if rendered["asset_entry"] is not None:
            asset_paths.append(rendered["asset_entry"])
        if rendered["verify_task"] is not None:
            verify_tasks.append(rendered["verify_task"])
        figures[rendered["oid"]] = rendered["figure_record"]

    # 4. Batch-verify all rendered figures in a single bounded worker pool.
    verification_failures = _batch_verify_figures(
        project, config, verification_caller, mock_mode, verify_tasks, target_lang,
    )

    out_path = out_dir / "figures.json"
    doc = {
        "schema_version": 1, "lock_id": lock.get("lock_id", ""),
        "source_language": ctx["source_lang"], "target_language": target_lang,
        "page_count": model.get("page_count", 0), "figures": figures,
    }
    write_json(out_path, doc)
    return {
        "passed": True, "path": out_path, "doc": doc, "model": model,
        "expected_lock_id": lock.get("lock_id", ""),
        "out_dir": out_dir, "asset_paths": asset_paths,
        "fit_failures": fit_failures, "verification_failures": verification_failures,
        "min_font_size": min_font, "decisions": decisions, "glossary": glossary,
    }
