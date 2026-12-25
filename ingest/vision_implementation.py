from __future__ import annotations
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from core.errors import BudgetExceededError
from core.geometry import bbox_overlap_ratio
from core.usage_tracker import DEFAULT_MAX_WORKERS, invoke_tracked_mapping, run_bounded
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from core.io_utils import read_json, sha256_bytes, write_bytes_atomic, write_json
from core.pdf_access import PdfAccessError, open_authenticated_pdf, resolve_pdf_password
from core.page_strategy import analyze_page, normalize_strategy
from core.phase_helpers import committed_artifact_path
from core.protocols import VisionProvider
from core.text_utils import alnum_tokens as _tokens, coverage_key


def _region_verified(region: dict[str, Any], verifier_regions: list[Any]) -> bool:
    rtext = str(region.get("text") or "")
    rkey = coverage_key(rtext)
    rtokens = _tokens(rtext)
    for other in verifier_regions:
        if not isinstance(other, dict):
            continue
        if bbox_overlap_ratio(region.get("bbox"), other.get("bbox")) >= 0.2:
            return True
        vtext = str(other.get("text") or "")
        vkey = coverage_key(vtext)
        if rkey and vkey and (rkey in vkey or vkey in rkey):
            return True
        if rtokens:
            vtokens = _tokens(vtext)
            if len(rtokens & vtokens) / len(rtokens) >= 0.35:
                return True
        if rkey and vkey:
            import difflib
            if difflib.SequenceMatcher(None, rkey, vkey, autojunk=False).ratio() >= 0.5:
                return True
    return False


def _normalize_regions(regions: list[Any], page_no: int, width: float, height: float) -> list[Any]:
    """Normalize page-local IDs and convert normalized 0..1 bboxes to PDF points."""
    normalized: list[Any] = []
    prefix = f"p{page_no}_"
    seen: set[str] = set()
    for index, region in enumerate(regions, 1):
        if not isinstance(region, dict):
            normalized.append(region)
            continue
        item = dict(region)
        raw_id = str(item.get("id") or "").strip() or f"r{index}"
        rid = raw_id if raw_id.startswith(prefix) else prefix + raw_id
        base = rid
        suffix = 2
        while rid in seen:
            rid = f"{base}_{suffix}"
            suffix += 1
        seen.add(rid)
        item["id"] = rid
        bbox = item.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                values = [float(v) for v in bbox]
            except (TypeError, ValueError):
                values = []
            if values:
                bx0, bx1 = sorted((values[0], values[2]))
                by0, by1 = sorted((values[1], values[3]))
                is_normalized = all(-0.01 <= v <= 1.01 for v in values)
                if width > 2 and height > 2 and is_normalized:
                    x0 = max(0.0, min(width, bx0 * width))
                    y0 = max(0.0, min(height, by0 * height))
                    x1 = max(0.0, min(width, bx1 * width))
                    y1 = max(0.0, min(height, by1 * height))
                else:
                    x0, y0, x1, y1 = bx0, by0, bx1, by1
                item["bbox"] = [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)]
        normalized.append(item)
    return normalized


def _native_regions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    for block in payload.get("blocks", []):
        if not isinstance(block, dict) or not str(block.get("text") or "").strip():
            continue
        region = dict(block)
        region.setdefault("kind", "paragraph")
        if not region.get("id") or not isinstance(region.get("bbox"), list):
            continue
        regions.append(region)
    return regions


def _render_single_page_payload(
    source_pdf: Path, password: str | None, extracted_page: dict[str, Any],
    snapshots_dir: Path, dpi: int, *, allow_snapshot: bool = True,
    always_render: bool = False,
) -> dict[str, Any]:
    idx = int(extracted_page["page"])
    with open_authenticated_pdf(source_pdf, password=password) as pdf:
        pdf_page = pdf[idx - 1]
        strategy_page = normalize_strategy({**extracted_page, **analyze_page(pdf_page)})
        payload = {
            **strategy_page, "page": idx,
            "width": round(float(pdf_page.rect.width), 3),
            "height": round(float(pdf_page.rect.height), 3),
            "snapshot_path": None,
            "snapshot_sha256": None,
            "snapshot_width_px": None,
            "snapshot_height_px": None,
            "snapshot_dpi": None,
        }
        # Render page snapshots only when a vision provider will actually use them,
        # unless the caller explicitly requests snapshots for every page.
        if not (always_render or (allow_snapshot and bool(strategy_page.get("needs_vision")))):
            return payload
        try:
            pixmap = pdf_page.get_pixmap(dpi=dpi)
            png = pixmap.tobytes("png")
            snapshot_path = snapshots_dir / f"page_{idx:03d}.png"
            write_bytes_atomic(snapshot_path, png)
        except Exception:  # noqa: BLE001 - renderer boundary
            return {"error": "page_render_failed", "page": idx}
        payload.update({
            "snapshot_path": str(snapshot_path),
            "snapshot_sha256": sha256_bytes(png),
            "snapshot_width_px": int(pixmap.width),
            "snapshot_height_px": int(pixmap.height),
            "snapshot_dpi": dpi,
        })
        return payload


def _render_page_payloads(
    project: Path, out_dir: Path, extracted: dict[str, Any], config: dict[str, Any],
    *, p1_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    from core.phase_contract import resolve_resource_limits

    p1_root = Path(p1_dir) if p1_dir is not None else committed_artifact_path(project, "ingest")
    source_pdf = p1_root / "source.pdf"
    dpi = int(config.get("render_dpi") or 72)
    snapshots_dir = out_dir / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    allow_snapshot = callable(config.get("vision_caller"))
    always_render = bool(config.get("always_render_snapshots", False))
    password = resolve_pdf_password(config)
    try:
        with open_authenticated_pdf(source_pdf, password=password) as pdf:
            source_count = int(extracted.get("source_page_count") or pdf.page_count)
            if pdf.page_count != source_count:
                return [], {"passed": False, "error": "source_page_count_changed"}
            if any(int(p.get("page") or 0) < 1 or int(p.get("page") or 0) > pdf.page_count
                   for p in extracted["pages"]):
                return [], {"passed": False, "error": "source_page_count_changed"}
        cpu_workers = resolve_resource_limits(config)["cpu"]
        rendered = run_bounded(
            lambda ep: _render_single_page_payload(
                source_pdf, password, ep, snapshots_dir, dpi,
                allow_snapshot=allow_snapshot, always_render=always_render,
            ),
            list(extracted["pages"]),
            cpu_workers,
        )
    except PdfAccessError as exc:
        return [], {"passed": False, "error": exc.code}
    for item in rendered:
        if item.get("error"):
            return [], {"passed": False, "error": item["error"], "page": item.get("page")}
    return rendered, None


def _analyze_payload(
    project: Path, config: dict[str, Any], payload: dict[str, Any], caller: VisionProvider | None,
) -> dict[str, Any]:
    if not payload.get("needs_vision"):
        return {"regions": _native_regions(payload), "page": payload["page"],
                "strategy": payload.get("strategy") or "native_first", "vision_used": False}
    if not callable(caller):
        return {"regions": _native_regions(payload), "page": payload["page"],
                "strategy": payload.get("strategy") or "vision_ocr", "vision_used": False}
    try:
        response = invoke_tracked_mapping(
            caller, payload, project=project, phase="ingest",
            config=config, default_provider="vision_caller", default_model="vision",
        )
    except BudgetExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - provider failure fails closed
        return {"error": "vision_call_failed", "page": payload["page"], "detail": type(exc).__name__}
    if not isinstance(response, Mapping):
        return {"error": "vision_response_invalid", "page": payload["page"]}
    regions = response.get("regions")
    if not isinstance(regions, list):
        return {"error": "vision_regions_invalid", "page": payload["page"]}
    return {"regions": regions, "page": payload["page"],
            "strategy": payload.get("strategy") or "vision_ocr", "vision_used": True}


def _uncertain_regions(regions: list[dict[str, Any]], payload: dict[str, Any]) -> list[dict[str, Any]]:
    native_key = coverage_key(" ".join(str(b.get("text") or "") for b in payload.get("blocks", [])))
    return [
        r for r in regions
        if isinstance(r, dict) and coverage_key(r.get("text"))
        and coverage_key(r.get("text")) not in native_key
    ]


def _build_page_record(
    payload: dict[str, Any], result: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    regions = _normalize_regions(
        result["regions"], int(payload["page"]),
        float(payload.get("width") or 0), float(payload.get("height") or 0),
    )
    snapshot = f"snapshots/page_{payload['page']:03d}.png" if payload.get("snapshot_path") else None
    page_doc = {
        "page": payload["page"],
        "snapshot": snapshot,
        "snapshot_sha256": payload.get("snapshot_sha256"),
        "snapshot_width_px": payload.get("snapshot_width_px"),
        "snapshot_height_px": payload.get("snapshot_height_px"),
        "snapshot_dpi": payload.get("snapshot_dpi"),
        "strategy": result.get("strategy") or payload.get("strategy"),
        "page_type": payload.get("page_type"),
        "vision_used": bool(result.get("vision_used")),
        "regions": regions,
    }
    uncertain = _uncertain_regions(regions, payload)
    needs_verify = bool(
        result.get("vision_used")
        and not (payload.get("is_blank") and not regions)
        and (uncertain or (payload.get("needs_vision") and not regions))
    )
    return page_doc, uncertain, needs_verify


def _verify_single_page(
    project: Path, config: dict[str, Any], verifier: VisionProvider,
    payload: dict[str, Any], uncertain: list[dict[str, Any]],
) -> dict[str, Any]:
    try:
        verified = invoke_tracked_mapping(
            verifier, dict(payload), project=project, phase="ingest",
            config=config, default_provider="vision_verifier", default_model="vision",
        )
    except BudgetExceededError:
        raise
    except Exception:  # noqa: BLE001 - independent verifier fails closed
        return {"error": "vision_verification_failed", "page": payload["page"]}
    verified_regions = verified.get("regions") or [] if isinstance(verified, Mapping) else []
    verified_regions = _normalize_regions(
        list(verified_regions), int(payload["page"]),
        float(payload.get("width") or 0), float(payload.get("height") or 0),
    )
    if not uncertain:
        code = "vision_regions_missing" if not verified_regions else "vision_primary_regions_missing"
        return {"page": payload["page"], "issues": [{"code": code, "page": payload["page"]}]}
    issues = [
        {"code": "vision_region_unverified", "page": payload["page"], "id": region.get("id")}
        for region in uncertain if not _region_verified(region, verified_regions)
    ]
    return {"page": payload["page"], "issues": issues}


def run_vision(
    project: Path, out_dir: Path, config: dict[str, Any],
    *, p1_dir: Path | None = None,
) -> dict[str, Any]:
    p1_root = Path(p1_dir) if p1_dir is not None else committed_artifact_path(project, "ingest")
    extracted = read_json(p1_root / "extracted.json")
    caller: VisionProvider | None = config.get("vision_caller")
    mock_mode = bool(config.get("mock_mode"))
    payloads, render_error = _render_page_payloads(project, out_dir, extracted, config, p1_dir=p1_root)
    if render_error:
        return render_error
    if any(bool(payload.get("needs_vision")) for payload in payloads) and not callable(caller) and not mock_mode:
        return {"passed": False, "error": "vision_provider_missing"}

    verifier: VisionProvider | None = config.get("vision_verifier") or config.get("verification_vision_caller")
    if not callable(verifier) and config.get("llm_model"):
        return {"passed": False, "error": "vision_verifier_missing"}
    if not callable(verifier):
        verifier = config.get("vision_caller")

    try:
        max_workers = max(1, int(config.get("provider_max_workers") or DEFAULT_MAX_WORKERS))
    except (TypeError, ValueError):
        max_workers = DEFAULT_MAX_WORKERS

    pages_by_idx: list[dict[str, Any] | None] = [None] * len(payloads)
    verify_issues_by_idx: list[list[dict[str, Any]]] = [[] for _ in payloads]

    # Stream each page's verification on a dedicated verify pool so queued
    # primary analyses cannot delay it behind other primary calls.
    analyze_workers = max(1, min(len(payloads), max_workers)) if payloads else 1
    verify_workers = max(1, min(len(payloads), max_workers)) if payloads else 1
    analyze_pool = ThreadPoolExecutor(max_workers=analyze_workers)
    verify_pool = ThreadPoolExecutor(max_workers=verify_workers)
    futures: dict[Any, tuple[str, int]] = {}

    def _abort_pools() -> None:
        for pending in list(futures):
            pending.cancel()
        futures.clear()
        analyze_pool.shutdown(wait=False, cancel_futures=True)
        verify_pool.shutdown(wait=False, cancel_futures=True)

    try:
        for idx, payload in enumerate(payloads):
            fut = analyze_pool.submit(_analyze_payload, project, config, payload, caller)
            futures[fut] = ("analyze", idx)

        while futures:
            done, _ = wait(list(futures), return_when=FIRST_COMPLETED)
            for fut in done:
                kind, idx = futures.pop(fut)
                try:
                    outcome = fut.result()
                except BaseException:
                    _abort_pools()
                    raise

                if outcome.get("error"):
                    error_result = {
                        **{k: v for k, v in outcome.items() if k != "error"},
                        "passed": False,
                        "error": outcome["error"],
                    }
                    _abort_pools()
                    return error_result

                if kind == "analyze":
                    page_doc, uncertain, needs_verify = _build_page_record(payloads[idx], outcome)
                    pages_by_idx[idx] = page_doc
                    if callable(verifier) and needs_verify:
                        v_fut = verify_pool.submit(
                            _verify_single_page, project, config, verifier, payloads[idx], uncertain,
                        )
                        futures[v_fut] = ("verify", idx)
                else:
                    verify_issues_by_idx[idx] = list(outcome.get("issues") or [])
    except BaseException:
        _abort_pools()
        raise
    analyze_pool.shutdown(wait=True)
    verify_pool.shutdown(wait=True)

    pages = [page for page in pages_by_idx if page is not None]
    verification_issues = [issue for group in verify_issues_by_idx for issue in group]

    doc = {
        "schema_version": 1, "source_sha256": extracted["source_sha256"],
        "page_count": len(pages), "pages": pages,
    }
    out_path = out_dir / "vision.json"
    write_json(out_path, doc)
    snapshots_dir = out_dir / "snapshots"
    return {
        "passed": True, "path": out_path, "doc": doc, "extracted": extracted,
        "snapshot_root": out_dir,
        "snapshots": [snapshots_dir.parent / p["snapshot"] for p in pages if p.get("snapshot")],
        "verification_issues": verification_issues,
    }
