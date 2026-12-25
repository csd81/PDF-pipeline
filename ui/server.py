"""Zero-dependency local HTTP review server (Python stdlib http.server only)."""
from __future__ import annotations

import argparse
import base64
import errno
import json
import re
import sys
import threading
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from core.config import RuntimeConfig
from core.multiformat_ingest import SUPPORTED_EXTENSIONS
from core.io_utils import read_json
from core.settings import load_settings
from core.llm import (
    add_provider_args,
    build_provider_callables,
    build_provider_config,
    llm_translate_callable,
    normalize_provider_config,
)
from ui.exporter import finalize_and_export
from ui.job_runner import UploadJobRunner
from ui.knowledge_db import KnowledgeDB
from ui.redraft import propagate_fixes, redraft_item
from ui.store import ReviewStore
from ui.validator_api import validate_candidate_text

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
    if raw_path:
        raw = Path(raw_path).expanduser()
        if raw.is_absolute():
            candidates.append(raw)
        else:
            roots = [Path.cwd()]
            if workspaces_dir is not None:
                roots.insert(0, workspaces_dir)
                if workspaces_dir.parent.is_dir():
                    roots.append(workspaces_dir.parent)
            candidates.extend(root / raw for root in roots)
    if folder_name:
        if Path(folder_name).name != folder_name or folder_name in {".", ".."}:
            raise ValueError("Invalid project folder name.")
        roots: list[Path] = []
        if workspaces_dir is not None:
            roots.append(workspaces_dir)
        roots.extend([
            Path.cwd() / "workspaces",
            Path.cwd(),
            Path(__file__).resolve().parent.parent / "workspaces",
        ])
        seen_roots: set[str] = set()
        for root in roots:
            key = str(root.resolve())
            if key in seen_roots:
                continue
            seen_roots.add(key)
            candidates.append(root / folder_name)
    if not candidates:
        raise ValueError("Provide a project folder path or folder name.")
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.resolve())
        if key in seen:
            continue
        seen.add(key)
        root = _project_workspace_root(candidate)
        if root is not None:
            return root
    raise FileNotFoundError(
        f"Project folder not found or missing project/ directory: {raw_path or folder_name}"
    )


class ReviewHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared ReviewStore instance."""

    allow_reuse_address = True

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
        super().__init__(server_address, ReviewRequestHandler)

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
                knowledge_db=self._store.knowledge_db,
            )

    def close_workspace(self) -> str:
        """Unload the active project and return to idle studio mode."""
        with self._store_lock:
            previous = str(self._store.project) if self._store.project is not None else ""
            self._store = ReviewStore(None, knowledge_db=self._store.knowledge_db)
            return previous


class ReviewRequestHandler(BaseHTTPRequestHandler):
    """REST + static-file handler for the translation review workbench."""

    server: ReviewHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal output quiet unless explicitly needed.
        return

    def _send_bytes(
        self,
        body: bytes,
        *,
        status: int = HTTPStatus.OK,
        content_type: str = "application/octet-stream",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, *, status: int = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            data,
            status=status,
            content_type="application/json; charset=utf-8",
        )

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("Request body too large.")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Request body must be valid UTF-8.") from exc
        parsed = json.loads(decoded)
        if not isinstance(parsed, dict):
            raise TypeError("Expected JSON object.")
        return parsed

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        store = self.server.store

        if path in {"/", "/index.html"}:
            if not STATIC_INDEX.is_file():
                self._send_json({"error": "index.html missing"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(
                STATIC_INDEX.read_bytes(),
                content_type="text/html; charset=utf-8",
            )
            return

        if path == "/api/queue":
            self._send_json(store.get_queue())
            return

        if path == "/api/knowledge-stats":
            self._send_json(store.knowledge_db.stats())
            return

        if path == "/api/active-job":
            active_id = getattr(self.server, "active_job_id", "")
            if active_id and self.server.job_runner is not None:
                job = self.server.job_runner.get_job(active_id)
                if job is not None:
                    self._send_json(job)
                    return
            self._send_json({"job_id": "", "status": "idle"})
            return

        if path.startswith("/api/download/"):
            fname = unquote(path[len("/api/download/"):])
            if (
                not fname
                or ".." in fname
                or not _SAFE_DOWNLOAD_NAME.fullmatch(fname)
            ):
                self._send_json({"error": "Invalid filename"}, status=HTTPStatus.BAD_REQUEST)
                return
            if store.project is None:
                self._send_json({"error": "No workspace loaded"}, status=HTTPStatus.NOT_FOUND)
                return
            results_root = (store.project / "results").resolve()
            fpath = (results_root / fname).resolve()
            if fpath.parent != results_root or not fpath.is_file():
                self._send_json(
                    {"error": f"Deliverable not found: {fname}"},
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            ctype_map = {
                ".pdf": "application/pdf",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ".md": "text/markdown; charset=utf-8",
                ".tsv": "text/tab-separated-values; charset=utf-8",
                ".tex": "application/x-tex; charset=utf-8",
                ".json": "application/json; charset=utf-8",
            }
            data = fpath.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header(
                "Content-Type",
                ctype_map.get(fpath.suffix.lower(), "application/octet-stream"),
            )
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
            return

        if path.startswith("/api/job/"):
            job_id = unquote(path[len("/api/job/"):])
            if self.server.job_runner is None:
                self._send_json({"error": "Upload runner not configured"}, status=HTTPStatus.BAD_REQUEST)
                return
            job = self.server.job_runner.get_job(job_id)
            if job is None:
                self._send_json({"error": f"Job not found: {job_id}"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(job)
            return

        if path.startswith("/api/item/"):
            alignment_id = unquote(path[len("/api/item/"):])
            item = store.get_item(alignment_id)
            if item is None:
                self._send_json(
                    {"error": f"Item not found: {alignment_id}"},
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            self._send_json(item)
            return

        if path.startswith("/api/page/"):
            raw_page = path[len("/api/page/"):]
            if not raw_page.isdigit():
                self._send_json({"error": "Invalid page number"}, status=HTTPStatus.BAD_REQUEST)
                return
            snap = store.page_snapshot_path(int(raw_page))
            if snap is None:
                self._send_json({"error": "Page snapshot not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(snap.read_bytes(), content_type="image/png")
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        store = self.server.store
        try:
            body = self._read_json_body()
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/validate":
            alignment_id = str(body.get("alignment_id") or "")
            draft_text = str(body.get("draft_text") or "")
            item = store.get_item(alignment_id) if alignment_id else None
            if item is None:
                self._send_json(
                    {"error": f"Item not found: {alignment_id}"},
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            report = validate_candidate_text(
                segment_id=item["primary_segment_id"],
                source_text=item["source_text"],
                candidate_text=draft_text,
                source_language=item["source_language"],
                target_language=item["target_language"],
                glossary=item["glossary_hits"],
                terminology_dir=store.knowledge_db.terminology_dir,
            )
            self._send_json(report)
            return

        if path == "/api/save":
            alignment_id = str(body.get("alignment_id") or "")
            proposed = str(body.get("proposed_target_text") or "")
            if not alignment_id:
                self._send_json({"error": "alignment_id is required"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                updated = store.save_proposal(alignment_id, proposed)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            queue = store.get_queue()
            self._send_json({
                "saved": True,
                "item": updated,
                "stats": {
                    "total": queue["total"],
                    "resolved": queue["resolved"],
                    "pending": queue["pending"],
                },
            })
            return

        if path == "/api/export-decisions":
            try:
                result = store.export_decisions_json()
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(result)
            return

        if path == "/api/export":
            try:
                result = finalize_and_export(
                    store,
                    pipeline_config=self.server.pipeline_config
                )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    {"error": f"Export failed: {exc}"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return
            self._send_json(result)
            return

        if path == "/api/promote":
            kind = str(body.get("kind") or "").strip().lower()
            domain = str(body.get("domain") or "ml").strip().lower()
            kb = store.knowledge_db
            try:
                if kind == "glossary":
                    res = kb.promote_glossary(
                        str(body.get("source_term") or ""),
                        str(body.get("canonical_hu") or ""),
                        domain=domain,
                    )
                elif kind == "variant":
                    res = kb.promote_variant(
                        str(body.get("source_term") or ""),
                        str(body.get("variant_hu") or ""),
                        domain=domain,
                    )
                elif kind == "false_friend":
                    res = kb.promote_false_friend(
                        str(body.get("source_term") or ""),
                        str(body.get("forbidden_hu") or ""),
                        str(body.get("preferred_hu") or ""),
                        context_keywords=str(body.get("context_keywords") or ""),
                        domain=domain,
                    )
                else:
                    self._send_json(
                        {"error": f"Unsupported promotion kind: {kind!r}"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            reval = store.revalidate_pending(mark_clean_resolved=True)
            queue = store.get_queue()
            self._send_json({
                **res,
                "stats": kb.stats(),
                "revalidation": reval,
                "queue_stats": {
                    "total": queue["total"],
                    "resolved": queue["resolved"],
                    "pending": queue["pending"],
                },
            })
            return

        if path == "/api/revalidate":
            self._send_json(store.revalidate_pending())
            return

        if path == "/api/redraft":
            alignment_id = str(body.get("alignment_id") or "")
            if not alignment_id:
                self._send_json({"error": "alignment_id is required"}, status=HTTPStatus.BAD_REQUEST)
                return
            if not callable(self.server.translator_fn):
                self._send_json(
                    {"error": "No translator configured. Launch server with --model to enable live redraft."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                max_examples = int(body.get("max_examples") or 3)
            except (TypeError, ValueError):
                self._send_json(
                    {"error": "max_examples must be an integer."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                result = redraft_item(
                    store,
                    alignment_id,
                    self.server.translator_fn,
                    max_examples=max_examples,
                    config=self.server.pipeline_config,
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": f"Redraft failed: {exc}"}, status=HTTPStatus.BAD_GATEWAY)
                return
            self._send_json(result)
            return

        if path == "/api/propagate":
            try:
                max_items = int(body.get("max_items") or 20)
            except (TypeError, ValueError):
                self._send_json(
                    {"error": "max_items must be an integer."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            result = propagate_fixes(
                store,
                source_alignment_id=str(body.get("alignment_id") or ""),
                source_term=str(body.get("source_term") or ""),
                forbidden_hu=str(body.get("forbidden_hu") or ""),
                translator_fn=self.server.translator_fn,
                auto_apply_clean=bool(body.get("auto_apply_clean", False)),
                max_items=max_items,
                config=self.server.pipeline_config,
            )
            queue = store.get_queue()
            self._send_json({
                **result,
                "stats": {
                    "total": queue["total"],
                    "resolved": queue["resolved"],
                    "pending": queue["pending"],
                },
            })
            return

        if path == "/api/open-project":
            workspaces_dir = (
                self.server.job_runner.workspaces_dir
                if self.server.job_runner is not None else None
            )
            try:
                project_dir = _resolve_open_project_path(body, workspaces_dir)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            self.server.switch_workspace(project_dir)
            opened_store = self.server.store
            self._send_json({
                "opened": True,
                "project": str(project_dir),
                "tsv_path": str(opened_store.tsv_path) if opened_store.tsv_path is not None else "",
                "workspace_loaded": opened_store.project is not None,
            })
            return

        if path == "/api/close-project":
            alignment_id = str(body.get("alignment_id") or "")
            saved = False
            if alignment_id and "proposed_target_text" in body:
                if store.project is None or store.tsv_path is None:
                    self._send_json({"error": "No workspace loaded"}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    store.save_proposal(alignment_id, str(body.get("proposed_target_text") or ""))
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                saved = True
            decisions_exported = 0
            if store.project is not None and store.tsv_path is not None and store.read_rows():
                try:
                    decisions_exported = int(store.export_decisions_json().get("exported_segments") or 0)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
            previous_project = self.server.close_workspace()
            self._send_json({
                "closed": True,
                "saved": saved,
                "decisions_exported": decisions_exported,
                "previous_project": previous_project,
                "workspace_loaded": False,
            })
            return

        if path == "/api/upload":
            if self.server.job_runner is None:
                self._send_json({"error": "Upload runner not configured"}, status=HTTPStatus.BAD_REQUEST)
                return
            filename = str(body.get("filename") or "").strip()
            b64 = str(body.get("content_base64") or "").strip()
            if not filename or not b64:
                self._send_json(
                    {"error": "filename and content_base64 are required"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                raw_bytes = base64.b64decode(b64)
                job = self.server.job_runner.submit_upload(filename, raw_bytes)
            except (ValueError, base64.binascii.Error) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(job, status=HTTPStatus.ACCEPTED)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def create_server(
    project: Path | str | None = None,
    *,
    tsv_path: Path | str | None = None,
    candidates_path: Path | str | None = None,
    kb_dir: Path | str | None = None,
    terminology_dir: Path | str | None = None,
    learned_jsonl: Path | str | None = None,
    knowledge_db_path: Path | str | None = None,
    translator_fn: Callable[..., Any] | None = None,
    workspaces_dir: Path | str | None = None,
    pipeline_config: dict[str, Any] | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ReviewHTTPServer:
    kb = KnowledgeDB(
        kb_dir=kb_dir,
        terminology_dir=terminology_dir,
        learned_jsonl=learned_jsonl,
        knowledge_db_path=knowledge_db_path,
    )
    job_cfg: dict[str, Any] = dict(pipeline_config or {})
    if kb_dir is not None:
        job_cfg["kb_dir"] = str(kb_dir)
    if terminology_dir is not None:
        job_cfg["terminology_dir"] = str(terminology_dir)
    if knowledge_db_path is not None:
        job_cfg["knowledge_db_path"] = str(knowledge_db_path)
    if callable(translator_fn) and "translator" not in job_cfg:
        job_cfg["translator"] = translator_fn
    store = ReviewStore(
        project,
        tsv_path=tsv_path,
        candidates_path=candidates_path,
        knowledge_db=kb,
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
        type=Path,
        help="Required positional target: a project workspace directory or an input document (.pdf/.tex/.docx/.md/.txt)",
    )
    default_workspaces = settings.get("workspaces_dir")
    parser.add_argument(
        "--workspaces-dir",
        type=Path,
        default=Path(str(default_workspaces)) if default_workspaces else None,
        help=f"Directory for uploaded Studio workspaces (default: {default_workspaces or './workspaces'}).",
    )
    def _path_default(key: str) -> Path | None:
        raw = settings.get(key)
        return Path(str(raw)) if raw not in (None, "") else None

    parser.add_argument("--tsv", type=Path, default=_path_default("tsv"), help="Explicit review TSV path (optional).")
    parser.add_argument("--candidates", type=Path, default=_path_default("candidates"), help="Optional candidates JSON sidecar.")
    parser.add_argument("--kb-dir", type=Path, default=_path_default("kb_dir"), help="Centralized Knowledge Home directory (default: <repo>/kb).")
    parser.add_argument("--terminology-dir", type=Path, default=_path_default("terminology_dir"), help="Terminology TSV directory for Knowledge DB promotion.")
    parser.add_argument("--learned-jsonl", type=Path, default=_path_default("learned_jsonl"), help="JSONL file for auto-logged human-verified examples.")
    add_provider_args(parser)
    default_source_lang = str(settings.get("source_language") or RuntimeConfig.source_language)
    default_target_lang = str(settings.get("target_language") or RuntimeConfig.target_language)
    parser.add_argument("--source-lang", default=default_source_lang, help=f"Source language code (default: {default_source_lang}).")
    parser.add_argument("--target-lang", default=default_target_lang, help=f"Target language code (default: {default_target_lang}).")
    default_pdf_mode = str(settings.get("pdf_mode") or "not_requested")
    parser.add_argument(
        "--pdf-mode", default=default_pdf_mode,
        choices=["not_requested", "optional", "required"],
        help=f"Conditional target PDF policy for uploads (default: {default_pdf_mode}).",
    )
    parser.add_argument(
        "--glossary", type=Path, default=_path_default("glossary"),
        help="Optional glossary JSON applied to upload jobs and live redraft.",
    )
    parser.add_argument(
        "--no-strict-lock", action="store_true",
        help="Skip strict LaTeX reconstruction/OCR source validation for uploads.",
    )
    parser.add_argument(
        "--mock-mode", action="store_true",
        help="Offline skeleton mode with no automatic provider callables.",
    )
    default_host = str(settings.get("host") or "127.0.0.1")
    default_port = int(settings.get("port") or 8765)
    parser.add_argument("--host", default=default_host, help=f"Bind host (default: {default_host}).")
    parser.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port}).")
    parser.add_argument(
        "--no-browser", action="store_true", default=bool(settings.get("no_browser", False)),
        help="Do not auto-open browser.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings()
    target = Path(args.target).expanduser().resolve()
    input_file: Path | None = None
    if target.is_dir():
        project_target: Path | None = target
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
    provider_cfg = build_provider_config(args)
    source_lang = str(getattr(args, "source_lang", None) or settings.get("source_language") or RuntimeConfig.source_language)
    target_lang = str(getattr(args, "target_lang", None) or settings.get("target_language") or RuntimeConfig.target_language)
    pdf_mode = str(getattr(args, "pdf_mode", None) or settings.get("pdf_mode") or "not_requested")
    llm_cfg = normalize_provider_config({
        "source_language": source_lang,
        "target_language": target_lang,
        "pdf_mode": pdf_mode,
        **provider_cfg,
    })
    if args.mock_mode:
        llm_cfg["mock_mode"] = True
    if getattr(args, "glossary", None) is not None:
        glossary = read_json(args.glossary)
        if not isinstance(glossary, dict):
            raise SystemExit(f"Glossary must be a JSON object: {args.glossary}")
        llm_cfg["glossary"] = {str(k): str(v) for k, v in glossary.items()}
    if args.no_strict_lock:
        llm_cfg["strict_source_lock"] = False
    providers: dict[str, Any] = {}
    translator_fn = None
    if not args.mock_mode and (llm_cfg.get("llm_model") or llm_cfg.get("llm_strong_model")):
        providers = build_provider_callables(llm_cfg, provider_project)
        translator_fn = providers.get("translator") or llm_translate_callable(
            llm_cfg, provider_project
        )
    pipeline_config = {**llm_cfg, **providers}
    server = create_server(
        project_target,
        tsv_path=args.tsv,
        candidates_path=args.candidates,
        kb_dir=getattr(args, "kb_dir", None),
        terminology_dir=args.terminology_dir,
        learned_jsonl=args.learned_jsonl,
        translator_fn=translator_fn,
        workspaces_dir=args.workspaces_dir,
        pipeline_config=pipeline_config,
        host=args.host,
        port=args.port,
    )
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
