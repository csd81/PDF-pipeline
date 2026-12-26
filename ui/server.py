"""Local FastAPI + Uvicorn HTTP review server for the translation workbench."""
from __future__ import annotations

import argparse
import base64
import errno
import json
import re
import socket
import sys
import threading
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from core.errors import BudgetExceededError
from core.multiformat_ingest import SUPPORTED_EXTENSIONS
from core.settings import load_settings
from pipeline.cli import add_common_pipeline_args, build_common_config
from pipeline.llm import (
    build_provider_callables,
    llm_translate_callable,
    normalize_provider_config,
)
from pipeline.redraft import propagate_fixes, redraft_item
from pipeline.review_export import finalize_and_export
from pipeline.review_store import ReviewStore
from pipeline.kb import (
    KBPaths,
    distill_edit_to_candidates,
    kb_stats,
    promote_from_mapping,
)
from pipeline.rule_candidates import (
    approve_rule_candidate,
    list_rule_candidates,
    reject_rule_candidate,
)
from pipeline.validator_api import validate_candidate_text
from pipeline.workspaces import create_empty_workspace
from ui.job_runner import UploadJobRunner

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MAX_BODY_BYTES = 50 * 1024 * 1024  # 50 MB cap for file uploads
_SAFE_DOWNLOAD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _project_workspace_root(candidate: Path) -> Path | None:
    """Return the workspace root for a project directory, if valid."""
    try:
        resolved = candidate.expanduser().resolve()
    except (OSError, RuntimeError):
        return None
    if not resolved.is_dir():
        return None
    if (resolved / "project").is_dir():
        return resolved
    if resolved.name == "project":
        parent = resolved.parent
        return parent if parent.is_dir() else None
    return None


def _resolve_open_project_path(
    body: dict[str, Any], workspaces_dir: Path | None,
) -> Path:
    raw_path = str(body.get("project") or body.get("path") or "").strip()
    folder_name = str(body.get("folder_name") or "").strip()
    candidates: list[Path] = []
    ws_roots = [
        *([workspaces_dir] if workspaces_dir is not None else []),
        Path.cwd() / "workspaces",
        Path.cwd(),
        Path(__file__).resolve().parent.parent / "workspaces",
    ]
    if raw_path:
        raw = Path(raw_path).expanduser()
        candidates.extend([raw] if raw.is_absolute() else [root / raw for root in ws_roots])
    if folder_name:
        if Path(folder_name).name != folder_name or folder_name in {".", ".."}:
            raise ValueError("Invalid project folder name.")
        candidates.extend(root / folder_name for root in ws_roots)
    if not candidates:
        raise ValueError("Provide a project folder path or folder name.")
    for candidate in dict.fromkeys(candidates):
        root = _project_workspace_root(candidate)
        if root is not None:
            return root
    raise FileNotFoundError(
        f"Project folder not found or missing project/ directory: {raw_path or folder_name}"
    )


class ReviewHTTPServer:
    """Uvicorn-backed HTTP server carrying a shared ReviewStore instance."""

    def __init__(
        self,
        server_address: tuple[str, int],
        store: ReviewStore,
        *,
        translator_fn: Callable[..., Any] | None = None,
        job_runner: UploadJobRunner | None = None,
        pipeline_config: dict[str, Any] | None = None,
    ) -> None:
        self._store_lock = threading.Lock()
        self._store = store
        self.translator_fn = translator_fn
        self.job_runner = job_runner
        self.pipeline_config = dict(pipeline_config or {})
        self.active_job_id = ""
        self._app = create_app(self)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(server_address)
        self._sock.listen(128)
        self.server_address = self._sock.getsockname()
        self.server_port = int(self.server_address[1])
        self._uvicorn = uvicorn.Server(uvicorn.Config(
            self._app, log_level="error", access_log=False, timeout_graceful_shutdown=2,
        ))
        self._thread: threading.Thread | None = None
        self._closed = False
        self._stop_requested = False

    @property
    def store(self) -> ReviewStore:
        with self._store_lock:
            return self._store

    def get_store(self) -> ReviewStore:
        return self.store

    def switch_workspace(self, project: Path, tsv_path: Path | None = None) -> None:
        with self._store_lock:
            self._store = ReviewStore(
                project,
                tsv_path=tsv_path,
                kb_paths=self._store.kb_paths,
            )

    def close_workspace(self) -> str:
        """Unload the active project and return to idle studio mode."""
        with self._store_lock:
            previous = str(self._store.project) if self._store.project is not None else ""
            self._store = ReviewStore(None, kb_paths=self._store.kb_paths)
            self.active_job_id = ""
            return previous

    def serve_forever(self, *_args: Any, **_kwargs: Any) -> None:
        if self._closed or self._stop_requested:
            return
        self._thread = threading.current_thread()
        self._uvicorn.run(sockets=[self._sock])

    def shutdown(self) -> None:
        self._stop_requested = True
        self._uvicorn.should_exit = True
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    def server_close(self) -> None:
        self._stop_requested = True
        self._uvicorn.should_exit = True
        if not self._closed:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)


async def _json_body(request: Request) -> dict[str, Any]:
    raw_len = request.headers.get("content-length")
    if raw_len is not None:
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise HTTPException(status_code=400, detail="Request body too large.")
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:
        raise HTTPException(status_code=400, detail="Request body too large.")
    if not raw:
        return {}
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Request body must be valid UTF-8.") from exc
    try:
        parsed = json.loads(decoded)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="Expected JSON object.")
    return parsed


def _register_review_routes(app: FastAPI, srv: ReviewHTTPServer) -> None:
    """Register review, candidate validation, redraft, and export routes."""
    @app.get("/")
    @app.get("/index.html")
    def index() -> Response:
        if not STATIC_INDEX.is_file():
            raise HTTPException(status_code=404, detail="index.html missing")
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


    @app.get("/api/queue")
    def api_queue() -> dict[str, Any]:
        return srv.store.get_queue()


    @app.get("/api/download/{fname:path}")
    def api_download(fname: str) -> Response:
        store = srv.store
        if not fname or ".." in fname or not _SAFE_DOWNLOAD_NAME.fullmatch(fname):
            raise HTTPException(status_code=400, detail="Invalid filename")
        if store.project is None:
            raise HTTPException(status_code=404, detail="No workspace loaded")
        results_root = (store.project / "results").resolve()
        fpath = (results_root / fname).resolve()
        if fpath.parent != results_root or not fpath.is_file():
            raise HTTPException(status_code=404, detail=f"Deliverable not found: {fname}")
        ctype_map = {
            ".pdf": "application/pdf",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".md": "text/markdown; charset=utf-8",
            ".tsv": "text/tab-separated-values; charset=utf-8",
            ".json": "application/json; charset=utf-8",
        }
        return Response(
            content=fpath.read_bytes(),
            media_type=ctype_map.get(fpath.suffix.lower(), "application/octet-stream"),
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )


    @app.get("/api/item/{alignment_id:path}")
    def api_item(alignment_id: str) -> dict[str, Any]:
        item = srv.store.get_item(alignment_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Item not found: {alignment_id}")
        return item


    @app.get("/api/page/{raw_page:path}")
    def api_page(raw_page: str) -> Response:
        if not raw_page.isdigit():
            raise HTTPException(status_code=400, detail="Invalid page number")
        snap = srv.store.page_snapshot_path(int(raw_page))
        if snap is None:
            raise HTTPException(status_code=404, detail="Page snapshot not found")
        return Response(content=snap.read_bytes(), media_type="image/png")


    @app.post("/api/validate")
    async def api_validate(request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        store = srv.store
        alignment_id = str(body.get("alignment_id") or "")
        draft_text = str(body.get("draft_text") or "")
        item = store.get_item(alignment_id) if alignment_id else None
        if item is None:
            raise HTTPException(status_code=404, detail=f"Item not found: {alignment_id}")
        return validate_candidate_text(
            segment_id=item["primary_segment_id"],
            source_text=item["source_text"],
            candidate_text=draft_text,
            source_language=item["source_language"],
            target_language=item["target_language"],
            glossary=item["glossary_hits"],
            terminology_dir=store.kb_paths.terminology_dir,
        )


    @app.post("/api/save")
    async def api_save(request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        store = srv.store
        alignment_id = str(body.get("alignment_id") or "")
        proposed = str(body.get("proposed_target_text") or "")
        if not alignment_id:
            raise HTTPException(status_code=400, detail="alignment_id is required")
        updated = store.save_proposal(alignment_id, proposed)
        rule_candidates: dict[str, Any] = {"promoted": [], "staged": [], "proposals": []}
        if store.project is not None:
            cfg = srv.pipeline_config
            domain = str(cfg.get("terminology_domain") or cfg.get("domain") or "ml")
            try:
                rule_candidates = distill_edit_to_candidates(
                    store.kb_paths,
                    source_en=updated["source_text"],
                    draft_hu=updated["target_text"],
                    approved_hu=updated["proposed_target_text"],
                    segment_id=updated["alignment_id"],
                    project=store.project,
                    config=cfg,
                    project_id=store.project.name,
                    domain=domain,
                )
            except BudgetExceededError:
                rule_candidates = {
                    "promoted": [], "staged": [], "proposals": [], "error": "budget_exceeded",
                }
            except Exception as exc:  # noqa: BLE001 - rule learning must not block human save
                rule_candidates = {
                    "promoted": [], "staged": [], "proposals": [], "error": type(exc).__name__,
                }
        queue = store.get_queue()
        return {
            "saved": True,
            "item": updated,
            "stats": {
                "total": queue["total"],
                "resolved": queue["resolved"],
                "pending": queue["pending"],
            },
            "rule_candidates": rule_candidates,
        }


    @app.post("/api/export-decisions")
    async def api_export_decisions(request: Request) -> dict[str, Any]:
        await _json_body(request)
        return srv.store.export_decisions_json()


    @app.post("/api/export")
    async def api_export(request: Request) -> dict[str, Any]:
        await _json_body(request)
        try:
            return finalize_and_export(srv.store, pipeline_config=srv.pipeline_config)
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, ValueError):
                raise
            raise HTTPException(status_code=500, detail=f"Export failed: {exc}") from exc


    @app.post("/api/revalidate")
    async def api_revalidate(request: Request) -> dict[str, Any]:
        await _json_body(request)
        return srv.store.revalidate_pending()


    @app.post("/api/redraft")
    async def api_redraft(request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        alignment_id = str(body.get("alignment_id") or "")
        if not alignment_id:
            raise HTTPException(status_code=400, detail="alignment_id is required")
        if not callable(srv.translator_fn):
            raise HTTPException(
                status_code=400,
                detail="No translator configured. Launch server with --model to enable live redraft.",
            )
        try:
            return redraft_item(
                srv.store, alignment_id, srv.translator_fn, config=srv.pipeline_config,
            )
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, KeyError):
                raise
            raise HTTPException(status_code=502, detail=f"Redraft failed: {exc}") from exc


    @app.post("/api/propagate")
    async def api_propagate(request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        try:
            max_items = int(body.get("max_items") or 20)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="max_items must be an integer.") from exc
        store = srv.store
        result = propagate_fixes(
            store,
            source_alignment_id=str(body.get("alignment_id") or ""),
            source_term=str(body.get("source_term") or ""),
            forbidden_hu=str(body.get("forbidden_hu") or ""),
            translator_fn=srv.translator_fn,
            auto_apply_clean=bool(body.get("auto_apply_clean", False)),
            max_items=max_items,
            config=srv.pipeline_config,
        )
        queue = store.get_queue()
        return {
            **result,
            "stats": {
                "total": queue["total"],
                "resolved": queue["resolved"],
                "pending": queue["pending"],
            },
        }


def _register_kb_routes(app: FastAPI, srv: ReviewHTTPServer) -> None:
    """Register knowledge-base statistics, promotion, and candidate action routes."""
    @app.get("/api/knowledge-stats")
    def api_knowledge_stats() -> dict[str, Any]:
        kb = srv.store.kb_paths
        return kb_stats(kb.kb_dir, kb.terminology_dir)

    @app.get("/api/rule-candidates")
    def api_rule_candidates() -> dict[str, Any]:
        kb = srv.store.kb_paths
        return {
            "candidates": list_rule_candidates(kb.kb_dir),
            "stats": kb_stats(kb.kb_dir, kb.terminology_dir),
        }

    @app.post("/api/promote")
    async def api_promote(request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        store = srv.store
        kb = store.kb_paths
        res = promote_from_mapping(body, kb_dir=kb.kb_dir, terminology_dir=kb.terminology_dir)
        reval = store.revalidate_pending(mark_clean_resolved=True)
        queue = store.get_queue()
        return {
            **res,
            "stats": kb_stats(kb.kb_dir, kb.terminology_dir),
            "revalidation": reval,
            "queue_stats": {
                "total": queue["total"],
                "resolved": queue["resolved"],
                "pending": queue["pending"],
            },
        }

    @app.post("/api/rule-candidates/{action}")
    async def api_rule_candidate_action(action: str, request: Request) -> dict[str, Any]:
        if action not in {"approve", "reject"}:
            raise HTTPException(status_code=404, detail="Not found")
        body = await _json_body(request)
        rule_key = str(body.get("rule_key") or "").strip()
        if not rule_key:
            raise HTTPException(status_code=400, detail="rule_key is required")
        store = srv.store
        kb = store.kb_paths
        if action == "approve":
            changed = approve_rule_candidate(kb.kb_dir, rule_key, terminology_dir=kb.terminology_dir)
            reval = (
                store.revalidate_pending(mark_clean_resolved=True)
                if changed
                else {
                    "checked": 0, "now_clean_count": 0, "now_clean_ids": [],
                    "still_failing_count": 0,
                }
            )
            queue = store.get_queue()
            return {
                "rule_key": rule_key,
                "approved": changed,
                "stats": kb_stats(kb.kb_dir, kb.terminology_dir),
                "revalidation": reval,
                "queue_stats": {
                    "total": queue["total"],
                    "resolved": queue["resolved"],
                    "pending": queue["pending"],
                },
            }
        changed = reject_rule_candidate(kb.kb_dir, rule_key)
        return {
            "rule_key": rule_key,
            "rejected": changed,
            "stats": kb_stats(kb.kb_dir, kb.terminology_dir),
        }


def _parse_upload_entries(body: dict[str, Any]) -> list[tuple[str, bytes]]:
    raw_files = body.get("files")
    entries: list[tuple[str, str]] = []
    if isinstance(raw_files, list):
        for item in raw_files:
            if not isinstance(item, dict):
                raise HTTPException(status_code=400, detail="Invalid files payload")
            entries.append((str(item.get("filename") or "").strip(), str(item.get("content_base64") or "").strip()))
    else:
        entries.append((str(body.get("filename") or "").strip(), str(body.get("content_base64") or "").strip()))
    if not entries or any(not name or not b64 for name, b64 in entries):
        raise HTTPException(status_code=400, detail="filename and content_base64 (or files[]) are required")
    try:
        return [(name, base64.b64decode(b64)) for name, b64 in entries]
    except base64.binascii.Error as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _register_workspace_routes(app: FastAPI, srv: ReviewHTTPServer) -> None:
    """Register job status, workspace lifecycle, and upload routes."""
    @app.get("/api/active-job")
    def api_active_job() -> dict[str, Any]:
        active_id = getattr(srv, "active_job_id", "")
        if active_id and srv.job_runner is not None:
            job = srv.job_runner.get_job(active_id)
            if job is not None:
                return job
        return {"job_id": "", "status": "idle"}


    @app.get("/api/job/{job_id:path}")
    def api_job(job_id: str) -> dict[str, Any]:
        if srv.job_runner is None:
            raise HTTPException(status_code=400, detail="Upload runner not configured")
        job = srv.job_runner.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return job


    @app.post("/api/open-project")
    async def api_open_project(request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        workspaces_dir = srv.job_runner.workspaces_dir if srv.job_runner is not None else None
        project_dir = _resolve_open_project_path(body, workspaces_dir)
        srv.switch_workspace(project_dir)
        opened_store = srv.store
        return {
            "opened": True,
            "project": str(project_dir),
            "tsv_path": str(opened_store.tsv_path) if opened_store.tsv_path is not None else "",
            "workspace_loaded": opened_store.project is not None,
        }


    @app.post("/api/new-project")
    async def api_new_project(request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        workspaces_dir = (
            srv.job_runner.workspaces_dir if srv.job_runner is not None else Path("workspaces").resolve()
        )
        name = str(body.get("name") or body.get("project_name") or "").strip()
        try:
            project_dir = create_empty_workspace(workspaces_dir, name)
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        srv.switch_workspace(project_dir)
        opened_store = srv.store
        srv.active_job_id = ""
        return {
            "created": True,
            "project": str(project_dir),
            "tsv_path": str(opened_store.tsv_path) if opened_store.tsv_path is not None else "",
            "workspace_loaded": True,
        }


    @app.post("/api/close-project")
    async def api_close_project(request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        store = srv.store
        alignment_id = str(body.get("alignment_id") or "")
        saved = False
        if alignment_id and "proposed_target_text" in body:
            if store.project is None or store.tsv_path is None:
                raise HTTPException(status_code=400, detail="No workspace loaded")
            store.save_proposal(alignment_id, str(body.get("proposed_target_text") or ""))
            saved = True
        decisions_exported = 0
        if store.project is not None and store.tsv_path is not None and store.read_rows():
            decisions_exported = int(store.export_decisions_json().get("exported_segments") or 0)
        previous_project = srv.close_workspace()
        return {
            "closed": True,
            "saved": saved,
            "decisions_exported": decisions_exported,
            "previous_project": previous_project,
            "workspace_loaded": False,
        }


    @app.post("/api/upload", status_code=202)
    async def api_upload(request: Request) -> dict[str, Any]:
        if srv.job_runner is None:
            raise HTTPException(status_code=400, detail="Upload runner not configured")
        body = await _json_body(request)
        files = _parse_upload_entries(body)
        try:
            active_project = srv.store.project
            if active_project is not None:
                job = srv.job_runner.submit_add_files(active_project, files)
            else:
                job = srv.job_runner.submit_uploads(files)
        except OSError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        srv.active_job_id = str(job.get("job_id") or "")
        return job


def create_app(srv: ReviewHTTPServer) -> FastAPI:
    """Build the FastAPI application bound to ReviewHTTPServer state."""
    app = FastAPI(title="Translation QA Review Workbench")

    @app.middleware("http")
    async def _headers_middleware(request: Request, call_next: Callable[..., Any]) -> Response:
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if response.headers.get("content-type") == "application/json":
            response.headers["content-type"] = "application/json; charset=utf-8"
        return response

    @app.exception_handler(StarletteHTTPException)
    async def _http_exc_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = str(exc.detail)
        if detail == "Not Found":
            detail = "Not found"
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": detail},
            media_type="application/json; charset=utf-8",
            headers=exc.headers,
        )

    @app.exception_handler(ValueError)
    async def _value_err_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": str(exc)},
            media_type="application/json; charset=utf-8",
        )

    @app.exception_handler(KeyError)
    async def _key_err_handler(_request: Request, exc: KeyError) -> JSONResponse:
        detail = exc.args[0] if exc.args else str(exc)
        return JSONResponse(
            status_code=404,
            content={"error": str(detail)},
            media_type="application/json; charset=utf-8",
        )

    @app.exception_handler(FileNotFoundError)
    async def _fnf_err_handler(_request: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"error": str(exc)},
            media_type="application/json; charset=utf-8",
        )

    _register_review_routes(app, srv)
    _register_kb_routes(app, srv)
    _register_workspace_routes(app, srv)
    return app


def create_server(
    project: Path | str | None = None,
    *,
    tsv_path: Path | str | None = None,
    candidates_path: Path | str | None = None,
    kb_dir: Path | str | None = None,
    terminology_dir: Path | str | None = None,
    translator_fn: Callable[..., Any] | None = None,
    workspaces_dir: Path | str | None = None,
    pipeline_config: dict[str, Any] | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ReviewHTTPServer:
    kb = KBPaths.resolve(
        kb_dir=kb_dir,
        terminology_dir=terminology_dir,
    )
    job_cfg: dict[str, Any] = dict(pipeline_config or {})
    if kb_dir is not None:
        job_cfg["kb_dir"] = str(kb_dir)
    if terminology_dir is not None:
        job_cfg["terminology_dir"] = str(terminology_dir)
    if callable(translator_fn) and "translator" not in job_cfg:
        job_cfg["translator"] = translator_fn
    store = ReviewStore(
        project,
        tsv_path=tsv_path,
        candidates_path=candidates_path,
        kb_paths=kb,
    )
    server_holder: list[ReviewHTTPServer] = []

    def _on_job_ready(workspace: Path, ready_tsv: Path | None) -> None:
        if server_holder:
            server_holder[0].switch_workspace(workspace, ready_tsv)

    ws_root = (
        Path(workspaces_dir).resolve()
        if workspaces_dir is not None
        else (
            Path(project).resolve().parent
            if project is not None
            else Path("workspaces").resolve()
        )
    )
    runner = UploadJobRunner(ws_root, base_config=job_cfg, on_ready=_on_job_ready)
    try:
        srv = ReviewHTTPServer(
            (host, port),
            store,
            translator_fn=translator_fn,
            job_runner=runner,
            pipeline_config=job_cfg,
        )
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.EADDRINUSE:
            raise SystemExit(
                f"Error: {host}:{port} is already in use. "
                "Stop the existing server or run with another port, e.g. --port 8766."
            ) from None
        raise
    server_holder.append(srv)
    return srv


def build_parser() -> argparse.ArgumentParser:
    settings = load_settings()
    parser = argparse.ArgumentParser(
        prog="python -m ui.server",
        description="Zero-dependency local web UI for reviewing flagged translation sentences.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        type=Path,
        default=None,
        help=(
            "Optional positional target: a project workspace directory or an input document "
            "(.pdf/.docx/.md/.txt). Omit it (or pass --blank) to start with an empty studio."
        ),
    )
    parser.add_argument(
        "--blank", "--idle", dest="blank", action="store_true",
        help="Start the workbench with no project loaded (blank slate).",
    )

    def _path_default(key: str) -> Path | None:
        raw = settings.get(key)
        return Path(str(raw)) if raw not in (None, "") else None

    parser.add_argument("--tsv", type=Path, default=_path_default("tsv"), help="Explicit review TSV path (optional).")
    parser.add_argument("--candidates", type=Path, default=_path_default("candidates"), help="Optional candidates JSON sidecar.")
    parser.add_argument("--pages", default=settings.get("pages"),
                        help="Optional 1-based page selection, e.g. '1-3'.")
    add_common_pipeline_args(parser, settings, is_ui=True)
    default_host = str(settings.get("host") or "127.0.0.1")
    default_port = int(settings.get("port") or 8765)
    parser.add_argument("--host", default=default_host, help=f"Bind host (default: {default_host}).")
    parser.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port}).")
    parser.add_argument(
        "--no-browser", action="store_true", default=bool(settings.get("no_browser", False)),
        help="Do not auto-open browser.",
    )
    return parser

def _existing_ui_running(host: str, port: int) -> bool:
    """Return True when our Review UI API is already listening at host:port."""
    import urllib.request

    probe_host = "127.0.0.1" if str(host) in {"0.0.0.0", "::", ""} else str(host)
    try:
        with urllib.request.urlopen(f"http://{probe_host}:{int(port)}/api/queue", timeout=1.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return isinstance(payload, dict) and "workspace_loaded" in payload
    except Exception:  # noqa: BLE001 - port may belong to an unrelated service
        return False


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()
    input_file: Path | None = None
    if args.blank and args.target is not None:
        parser.error("--blank cannot be combined with a positional target")
    if args.blank or args.target is None:
        project_target: Path | None = None
    else:
        target = Path(args.target).expanduser().resolve()
        if target.is_dir():
            project_target = target
        elif target.is_file():
            ext = target.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                raise SystemExit(
                    f"Unsupported input file extension {ext!r}; supported: "
                    f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
                )
            project_target = None
            input_file = target
        else:
            raise SystemExit(f"Target not found: {target}")

    provider_project = project_target or (input_file.with_suffix("") if input_file is not None else Path("workspaces").resolve())
    llm_cfg = normalize_provider_config(
        build_common_config(args, settings=settings, default_auto_learn_mode="stage_only")
    )
    providers: dict[str, Any] = {}
    translator_fn = None
    if not args.mock_mode and (llm_cfg.get("llm_model") or llm_cfg.get("llm_strong_model")):
        providers = build_provider_callables(llm_cfg, provider_project)
        translator_fn = providers.get("translator") or llm_translate_callable(
            llm_cfg, provider_project
        )
    pipeline_config = {**llm_cfg, **providers}
    url = f"http://{args.host}:{args.port}/"
    try:
        server = create_server(
            project_target,
            tsv_path=args.tsv,
            candidates_path=args.candidates,
            kb_dir=getattr(args, "kb_dir", None),
            terminology_dir=args.terminology_dir,
            translator_fn=translator_fn,
            workspaces_dir=args.workspaces_dir,
            pipeline_config=pipeline_config,
            host=args.host,
            port=args.port,
        )
    except SystemExit as exc:
        if "already in use" in str(exc) and _existing_ui_running(args.host, args.port):
            print(f"Review UI already running at {url}")
            if not args.no_browser:
                webbrowser.open(url)
            return 0
        raise
    if input_file is not None and server.job_runner is not None:
        job = server.job_runner.submit_upload(input_file.name, input_file.read_bytes())
        server.active_job_id = str(job["job_id"])
        print(f"Upload job started: {job['job_id']}")
    url = f"http://{args.host}:{server.server_port}/"
    print(f"Review UI running at {url}")
    if server.store.tsv_path is not None:
        print(f"TSV: {server.store.tsv_path}")
    else:
        print("Studio mode: ready for drag-and-drop upload (.pdf, .md, .docx, .txt)")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping review server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
