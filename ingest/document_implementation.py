from __future__ import annotations
import re
from pathlib import Path
from typing import Any
from core.io_utils import read_json, write_json
from core.furniture import is_page_furniture
from core.geometry import (
    bbox_area as _area, bbox_overlap_ratio as _overlap, parse_bbox as _bbox,
)
from core.phase_helpers import committed_artifact_path
from core.schema import kind_group
from core.text_utils import alnum_tokens as _tokens, coverage_key


def _norm(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


def _text_represented(native_text: str, region_texts: list[str]) -> bool:
    nkey = coverage_key(native_text)
    ntokens = _tokens(native_text)
    for region_text in region_texts:
        rkey = coverage_key(region_text)
        if nkey and rkey and (nkey in rkey or rkey in nkey):
            return True
        if ntokens:
            rtokens = _tokens(region_text)
            if len(ntokens & rtokens) / len(ntokens) >= 0.5:
                return True
    return False


def _types_compatible(region: dict[str, Any]) -> bool:
    kind = str(region.get("kind") or "").strip().casefold()
    return bool(kind)


def _page_assets(page: dict[str, Any]) -> list[dict[str, Any]]:
    assets = []
    for image in page.get("images") or []:
        if isinstance(image, dict) and image.get("asset_file"):
            assets.append({
                "id": image.get("id"), "kind": "image", "bbox": image.get("bbox"),
                "width": image.get("width"), "height": image.get("height"),
                "sha256": image.get("sha256"), "source_phase": "ingest",
                "source_file": image.get("asset_file"),
            })
    return assets


def _decision_records(pno: int, objects: list[dict[str, Any]], native_blocks: list[dict[str, Any]],
                      *, strategy: str | None, vision_used: bool) -> list[dict[str, Any]]:
    """Build lean per-object reconciliation decisions with evidence IDs."""
    decisions: list[dict[str, Any]] = []
    matched_native: set[str] = set()
    native_index = [nb for nb in native_blocks if isinstance(nb, dict) and nb.get("id")]
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        oid = str(obj.get("id") or "")
        obox = _bbox(obj.get("bbox"))
        otext = _norm(obj.get("text"))
        native_ids: list[str] = []
        for nb in native_index:
            nid = str(nb.get("id") or "")
            if not nid or nid in native_ids:
                continue
            nbox = _bbox(nb.get("bbox"))
            ntext = _norm(nb.get("text"))
            if otext and ntext and (otext == ntext or _text_represented(ntext, [otext])):
                native_ids.append(nid)
            elif obox and nbox and _overlap(obox, nbox, margin=15.0) >= 0.25:
                native_ids.append(nid)
        matched_native.update(native_ids)
        did = f"p{pno}_d{len(decisions) + 1:04d}"
        vision_ids = [oid] if oid and vision_used else []
        if vision_used:
            resolution = "vision_precedence" if native_ids else "vision_only"
        else:
            resolution = str(strategy or "native_first")
        obj["decision_id"] = did
        obj["source_native_ids"] = list(native_ids)
        obj["source_vision_ids"] = list(vision_ids)
        decisions.append({
            "id": did, "object_id": oid or None, "kind": obj.get("kind"),
            "bbox": obj.get("bbox"), "native_ids": native_ids, "vision_ids": vision_ids,
            "resolution": resolution,
        })
    for nb in native_index:
        nid = str(nb.get("id") or "")
        if nid in matched_native or not _norm(nb.get("text")):
            continue
        did = f"p{pno}_d{len(decisions) + 1:04d}"
        decisions.append({
            "id": did, "object_id": None, "kind": nb.get("kind"), "bbox": nb.get("bbox"),
            "native_ids": [nid], "vision_ids": [], "resolution": "unresolved_native_only",
        })
    return decisions


def _visual_omissions(page: dict[str, Any], page_no: int, regions: list[dict[str, Any]],
                      config: dict[str, Any]) -> list[dict[str, Any]]:
    """Flag born-digital images not covered by any visual/table vision region."""
    if page.get("page_type") != "born_digital":
        return []
    width = float(page.get("width") or 0)
    height = float(page.get("height") or 0)
    page_area = width * height
    if page_area <= 0:
        return []
    min_ratio = float(config.get("min_visual_reconcile_area_ratio") or 0.002)
    omitted: list[dict[str, Any]] = []
    visual_regions = [
        r for r in regions
        if isinstance(r, dict) and not is_page_furniture(r, page)
        and kind_group(r.get("kind")) in {"figure", "table"}
    ]
    for image in page.get("images") or []:
        if not isinstance(image, dict) or not image.get("asset_file"):
            continue
        box = _bbox(image.get("bbox"))
        if not box or _area(box) < page_area * min_ratio or _area(box) >= page_area * 0.9:
            continue
        covered = any(
            _overlap(box, _bbox(region.get("bbox"))) >= 0.5
            for region in visual_regions
        )
        if not covered:
            omitted.append(image)
    return omitted


def _mark_furniture_regions(regions: list[dict[str, Any]], native_blocks: list[dict[str, Any]],
                            page: dict[str, Any]) -> None:
    native_furniture = [b for b in native_blocks if isinstance(b, dict) and b.get("furniture")]
    for region in regions:
        if not isinstance(region, dict):
            continue
        if is_page_furniture(region, page):
            region["furniture"] = True
            continue
        rtext = _norm(region.get("text"))
        rbox = _bbox(region.get("bbox"))
        for nb in native_furniture:
            if rtext and rtext == _norm(nb.get("text")):
                region["furniture"] = True
                break
            if rbox and _overlap(rbox, _bbox(nb.get("bbox"))) >= 0.5:
                region["furniture"] = True
                break


def _equation_boxes(regions: list[dict[str, Any]], native_blocks: list[dict[str, Any]]) -> list[list[float]]:
    boxes: list[list[float]] = []
    for block in native_blocks:
        native_text = str(block.get("text") or "")
        marker = re.search(r"\((\d+)\)", native_text)
        if not marker:
            continue
        token = f"({marker.group(1)})"
        if any(token in str(r.get("text") or "") and any(ch in str(r.get("text") or "") for ch in "∂ΣΔ")
               for r in regions if isinstance(r, dict)):
            bbox = _bbox(block.get("bbox"))
            if bbox:
                boxes.append(bbox)
    return boxes


def _native_block_represented(
    block: dict[str, Any], regions: list[dict[str, Any]], region_texts: list[str],
    page: dict[str, Any], equation_boxes: list[list[float]],
) -> tuple[bool, dict[str, Any] | None, float]:
    native_text = str(block.get("text") or "")
    nbox = _bbox(block.get("bbox"))
    text_regions = [r for r in regions if _norm(r.get("text"))]
    candidate_regions = text_regions or regions
    matches = [
        (region, _overlap(nbox, _bbox(region.get("bbox")), margin=15.0))
        for region in candidate_regions
    ]
    region, best_overlap = max(matches, key=lambda item: item[1]) if matches else (None, 0.0)
    contained = bool(region and _norm(region.get("text")) and _norm(native_text) == _norm(region.get("text")))
    represented = bool(
        contained or (region and best_overlap >= 0.25)
        or _text_represented(native_text, region_texts)
    )
    if not represented:
        figure_regions = [
            r for r in regions if kind_group(r.get("kind")) == "figure" and not _norm(r.get("text"))
        ]
        figure_overlap = max((_overlap(nbox, _bbox(r.get("bbox"))) for r in figure_regions), default=0.0)
        if figure_overlap >= 0.6:
            represented = True
    if not represented and ("=" in native_text or any(ch in native_text for ch in "∂ΣΔ")):
        marker = re.search(r"\((\d+)\)", native_text)
        if marker:
            token = f"({marker.group(1)})"
            if any(token in str(r.get("text") or "") and any(ch in str(r.get("text") or "") for ch in "∂ΣΔ")
                   for r in regions if isinstance(r, dict)):
                represented = True
    if not represented and "=" in native_text:
        max_gap = max(60.0, float(page.get("height") or 0.0) * 0.1)
        for region_candidate in regions:
            if kind_group(region_candidate.get("kind")) != "equation":
                continue
            rbox = _bbox(region_candidate.get("bbox"))
            if not nbox or not rbox:
                continue
            x_overlap = min(nbox[2], rbox[2]) - max(nbox[0], rbox[0])
            min_width = max(1.0, min(nbox[2] - nbox[0], rbox[2] - rbox[0]))
            if x_overlap / min_width < 0.5:
                continue
            vgap = max(0.0, max(nbox[1], rbox[1]) - min(nbox[3], rbox[3]))
            if vgap <= max_gap:
                represented = True
                break
    if not represented and ("=" in native_text or any(ch in native_text for ch in "∂ΣΔ")) and nbox:
        for ebox in equation_boxes:
            x_overlap = min(nbox[2], ebox[2]) - max(nbox[0], ebox[0])
            min_width = max(1.0, min(nbox[2] - nbox[0], ebox[2] - ebox[0]))
            vgap = max(0.0, max(nbox[1], ebox[1]) - min(nbox[3], ebox[3]))
            if x_overlap / min_width >= 0.5 and vgap <= 45.0:
                represented = True
                break
    return represented, region, best_overlap


def _check_native_blocks(
    pno: int, page: dict[str, Any], native_blocks: list[dict[str, Any]],
    regions: list[dict[str, Any]], region_texts: list[str],
    equation_boxes: list[list[float]], discrepancies: list[dict[str, Any]],
    unresolved: list[dict[str, Any]],
) -> None:
    for block in native_blocks:
        native_text = str(block.get("text") or "")
        if not _norm(native_text):
            continue
        represented, region, best_overlap = _native_block_represented(
            block, regions, region_texts, page, equation_boxes,
        )
        if not represented:
            unresolved.append({"page": pno, "code": "vision_omission", "native_id": block.get("id")})
            discrepancies.append({
                "page": pno, "code": "native_content_without_vision",
                "native_id": block.get("id"), "resolution": "unresolved",
            })
            continue
        if region is not None and best_overlap >= 0.25 and _norm(region.get("text")) != _norm(native_text):
            verified = bool(best_overlap >= 0.25 and _types_compatible(region) and _norm(region.get("text")))
            discrepancies.append({
                "page": pno, "code": "native_vision_text_mismatch",
                "native_id": block.get("id"), "region_id": region.get("id"),
                "resolution": "vision_precedence" if verified else "unresolved",
                "verified": verified,
                "verification": {
                    "method": "geometry_overlap", "overlap": round(best_overlap, 3),
                    "type_compatible": _types_compatible(region),
                },
            })
            if not verified:
                unresolved.append({
                    "page": pno, "code": "unverified_vision_disagreement",
                    "native_id": block.get("id"), "region_id": region.get("id"),
                })


def _check_vision_only_content(
    pno: int, regions: list[dict[str, Any]], native_blocks: list[dict[str, Any]],
    discrepancies: list[dict[str, Any]], unresolved: list[dict[str, Any]],
) -> None:
    native_texts = {_norm(b.get("text")) for b in native_blocks if _norm(b.get("text"))}
    native_boxes = [_bbox(b.get("bbox")) for b in native_blocks]
    for region in regions:
        key = _norm(region.get("text"))
        if not key or key in native_texts:
            continue
        rbox = _bbox(region.get("bbox"))
        spatially_matched = any(_overlap(nbox, rbox, margin=15.0) >= 0.25 for nbox in native_boxes if nbox)
        if not spatially_matched and not _text_represented(key, list(native_texts)):
            discrepancies.append({
                "page": pno, "code": "vision_only_content", "region_id": region.get("id"),
                "resolution": "vision_precedence" if _types_compatible(region) else "unresolved",
                "verified": _types_compatible(region),
                "verification": {"method": "region_schema_and_bounds", "type_compatible": _types_compatible(region)},
            })
            if not _types_compatible(region):
                unresolved.append({"page": pno, "code": "unverified_vision_only", "region_id": region.get("id")})


_IMAGE_LAYER_KINDS = frozenset({
    "figure", "diagram", "chart", "image", "photo", "photograph",
    "graphic", "drawing", "panel", "illustration", "logo",
})


def _bbox_iou(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _box_center_in(box: list[float] | None, outer: list[float] | None) -> bool:
    if not box or not outer:
        return False
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _union_boxes(boxes: list[list[float]]) -> list[float] | None:
    valid = [b for b in boxes if isinstance(b, list) and len(b) == 4]
    if not valid:
        return None
    return [
        min(b[0] for b in valid), min(b[1] for b in valid),
        max(b[2] for b in valid), max(b[3] for b in valid),
    ]


def _absorb_image_layer_text(
    objects: list[dict[str, Any]], assets: list[dict[str, Any]],
    native_blocks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Decide once whether OCR-ed figure text belongs to the image layer or text layer.

    Text regions whose center lies inside an embedded image asset matched to a
    figure object are attached as figure labels and removed from the standalone
    text objects so they are not rendered twice.
    """
    if not objects or not assets:
        return objects
    figure_bindings: list[tuple[dict[str, Any], list[float]]] = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        kind = str(obj.get("kind") or "").strip().casefold()
        if kind not in _IMAGE_LAYER_KINDS and kind != "visual":
            continue
        obox = _bbox(obj.get("bbox"))
        if not obox:
            continue
        best: tuple[float, list[float]] | None = None
        for asset in assets:
            if not isinstance(asset, dict):
                continue
            abox = _bbox(asset.get("bbox"))
            if not abox:
                continue
            score = _bbox_iou(obox, abox)
            if _box_center_in(obox, abox):
                score = max(score, 0.15)
            if score > 0.0 and (best is None or score > best[0]):
                best = (score, abox)
        if best is not None and best[0] >= 0.15:
            figure_bindings.append((obj, best[1]))
    if not figure_bindings:
        return objects
    native_boxes = [
        box for block in (native_blocks or [])
        if isinstance(block, dict) and (box := _bbox(block.get("bbox")))
    ]
    absorbed: set[int] = set()
    figure_ids = {id(obj) for obj, _ in figure_bindings}
    for obj in objects:
        if not isinstance(obj, dict) or id(obj) in figure_ids:
            continue
        kind = str(obj.get("kind") or "").strip().casefold()
        if kind in _IMAGE_LAYER_KINDS or kind == "visual":
            continue
        text = str(obj.get("text") or "").strip()
        obox = _bbox(obj.get("bbox"))
        if not text or not obox:
            continue
        if any(_bbox_iou(obox, nbox) >= 0.35 for nbox in native_boxes):
            continue
        owners = [
            (asset_box, fig)
            for fig, asset_box in figure_bindings
            if _box_center_in(obox, asset_box)
        ]
        if not owners:
            continue
        owners.sort(key=lambda item: _area(item[0]))
        fig = owners[0][1]
        labels = fig.setdefault("labels", [])
        if not isinstance(labels, list):
            labels = []
            fig["labels"] = labels
        existing = {
            (str(label.get("text") or "").strip(), tuple(_bbox(label.get("bbox")) or []))
            for label in labels if isinstance(label, dict)
        }
        if (text, tuple(obox)) not in existing:
            labels.append({
                "label_id": f"{fig.get('id')}_l{len(labels) + 1}",
                "text": text,
                "bbox": obox,
            })
        absorbed.add(id(obj))
    if not absorbed:
        return objects
    for fig, asset_box in figure_bindings:
        boxes = [_bbox(fig.get("bbox")), asset_box]
        boxes.extend(
            _bbox(label.get("bbox")) for label in fig.get("labels", [])
            if isinstance(label, dict)
        )
        merged = _union_boxes([box for box in boxes if box])
        if merged:
            fig["bbox"] = merged
    return [obj for obj in objects if id(obj) not in absorbed]


def _attach_native_font_metadata(
    regions: list[dict[str, Any]], native_blocks: list[dict[str, Any]],
) -> None:
    if not native_blocks:
        return
    for region in regions:
        if not isinstance(region, dict) or region.get("font_sizes"):
            continue
        rkey = _norm(region.get("text"))
        rbox = _bbox(region.get("bbox"))
        if not rkey:
            continue
        best: tuple[float, dict[str, Any]] | None = None
        for block in native_blocks:
            if not isinstance(block, dict) or not block.get("font_sizes"):
                continue
            bkey = _norm(block.get("text"))
            if not bkey or (bkey != rkey and bkey not in rkey and rkey not in bkey):
                continue
            bbox = _bbox(block.get("bbox"))
            score = _bbox_iou(rbox, bbox) if rbox and bbox else 0.0
            if best is None or score > best[0]:
                best = (score, block)
        if best is None:
            continue
        for key in ("font_names", "font_sizes", "primary_font_size", "primary_font_name"):
            if best[1].get(key) is not None:
                region[key] = best[1][key]


def _normalize_extracted_page_origin(page: dict[str, Any]) -> dict[str, Any]:
    if page.get("origin_normalized"):
        return page
    origin = page.get("origin")
    if not (isinstance(origin, (list, tuple)) and len(origin) == 2):
        return page
    try:
        dx, dy = float(origin[0]), float(origin[1])
    except (TypeError, ValueError):
        return page
    if dx == 0.0 and dy == 0.0:
        return page

    def _shift_items(items: Any) -> list[Any]:
        if not isinstance(items, list):
            return []
        shifted: list[Any] = []
        for item in items:
            if not isinstance(item, dict):
                shifted.append(item)
                continue
            box = _bbox(item.get("bbox"))
            if box is not None:
                item = {
                    **item,
                    "bbox": [
                        round(box[0] - dx, 3),
                        round(box[1] - dy, 3),
                        round(box[2] - dx, 3),
                        round(box[3] - dy, 3),
                    ],
                }
            shifted.append(item)
        return shifted

    return {
        **page,
        "origin_normalized": True,
        "blocks": _shift_items(page.get("blocks")),
        "images": _shift_items(page.get("images")),
    }


def _reconcile_page(
    p: dict[str, Any], vis_page: dict[str, Any] | None, config: dict[str, Any],
    discrepancies: list[dict[str, Any]], unresolved: list[dict[str, Any]],
) -> dict[str, Any]:
    p = _normalize_extracted_page_origin(p)
    pno = p["page"]
    native_blocks = list(p.get("blocks", []))
    base_page = {"page": pno, "width": p["width"], "height": p["height"], "assets": _page_assets(p)}
    if vis_page is None:
        unresolved.append({"page": pno, "code": "missing_vision_page"})
        decisions = _decision_records(
            pno, native_blocks, native_blocks, strategy="native_only", vision_used=False,
        )
        return {**base_page, "objects": native_blocks, "decisions": decisions}

    regions = list(vis_page.get("regions", []))
    visual_omissions: list[dict[str, Any]] = []
    if vis_page.get("vision_used"):
        visual_omissions = _visual_omissions(p, pno, regions, config)
        for image in visual_omissions:
            iid = image.get("id")
            discrepancies.append({
                "page": pno, "code": "native_visual_without_vision",
                "native_id": iid, "resolution": "unresolved",
            })
            unresolved.append({"page": pno, "code": "vision_omission_visual", "native_id": iid})

    if regions:
        objects = regions
        _mark_furniture_regions(regions, native_blocks, p)
        region_texts = [str(r.get("text") or "") for r in regions if _norm(r.get("text"))]
        equation_boxes = _equation_boxes(regions, native_blocks)
        _check_native_blocks(
            pno, p, native_blocks, regions, region_texts, equation_boxes, discrepancies, unresolved,
        )
        _check_vision_only_content(pno, regions, native_blocks, discrepancies, unresolved)
    elif any(_norm(b.get("text")) for b in native_blocks):
        objects = native_blocks
        unresolved.append({"page": pno, "code": "missing_vision_content"})
    else:
        objects = []

    if regions:
        _attach_native_font_metadata(objects, native_blocks)
    objects = _absorb_image_layer_text(objects, _page_assets(p), native_blocks)
    decisions = _decision_records(
        pno, objects, native_blocks,
        strategy=vis_page.get("strategy") or p.get("strategy") or ("native_only" if not regions else None),
        vision_used=bool(regions and (
            vis_page.get("vision_used") or vis_page.get("strategy") == "vision_ocr"
        )),
    )
    for image in visual_omissions:
        decisions.append({
            "id": f"p{pno}_d{len(decisions) + 1:04d}", "object_id": None, "kind": "image",
            "bbox": image.get("bbox"), "native_ids": [image.get("id")], "vision_ids": [],
            "resolution": "unresolved_native_only",
        })
    return {**base_page, "objects": objects, "decisions": decisions}


def reconcile(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, p1_dir: Path | None = None, p2_dir: Path | None = None,
) -> dict[str, Any]:
    p1_root = Path(p1_dir) if p1_dir is not None else committed_artifact_path(project, "ingest")
    p2_root = Path(p2_dir) if p2_dir is not None else committed_artifact_path(project, "ingest")
    ext = read_json(p1_root / "extracted.json")
    vis = read_json(p2_root / "vision.json")
    vis_by_page = {p["page"]: p for p in vis["pages"]}
    pages: list[dict[str, Any]] = []
    discrepancies: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for p in ext["pages"]:
        pages.append(_reconcile_page(p, vis_by_page.get(p["page"]), config, discrepancies, unresolved))
    doc = {
        "schema_version": 1,
        "source_sha256": ext["source_sha256"],
        "page_count": len(pages),
        "resolution_policy": "geometry_verified_vision_precedence",
        "pages": pages,
        "discrepancies": discrepancies,
        "unresolved": unresolved,
    }
    out_path = out_dir / "reconciled.json"
    write_json(out_path, doc)
    return {"path": out_path, "doc": doc, "extracted": ext}



def build_document(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, p1_dir: Path | None = None, p2_dir: Path | None = None,
    asset_path_prefix: str = "project/artifacts/ingest/assets",
) -> dict[str, Any]:
    from . import document_model as model_module
    rec_res = reconcile(project, out_dir, config, p1_dir=p1_dir, p2_dir=p2_dir)
    if not isinstance(rec_res, dict) or "doc" not in rec_res:
        return {"passed": False, "error": "reconcile_failed", "reconcile": rec_res}
    model_res = model_module.build_model(
        project, out_dir, config, reconciled_path=rec_res["path"],
        asset_path_prefix=asset_path_prefix,
    )
    return {
        "passed": True,
        "reconcile": rec_res,
        "model": model_res,
        "doc": model_res["model"],
        "reconciled_doc": rec_res["doc"],
        "extracted": rec_res.get("extracted", {}),
        "path": model_res["path"],
        "project": project,
        "out_dir": out_dir,
        "asset_dir": out_dir / "assets",
        "roundtrip_ok": model_res.get("roundtrip_ok", False),
    }
