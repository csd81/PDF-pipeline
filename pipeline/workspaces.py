"""Shared workspace allocation and multi-source registry for UI and CLI."""
from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.io_utils import sha256_file, write_bytes_atomic, write_json
from core.multiformat_ingest import SUPPORTED_EXTENSIONS
from core.text_utils import safe_filename_stem

DEFAULT_WORKSPACES_DIR = Path("workspaces")
WORKSPACE_SOURCES_FILE = "sources.json"


def resolve_workspaces_dir(value: Path | str | None = None) -> Path:
    """Resolve the central workspaces directory (default: ./workspaces)."""
    raw = Path(value).expanduser() if value not in (None, "") else DEFAULT_WORKSPACES_DIR
    return raw.resolve()


def _validate_upload(filename: str, content: bytes) -> tuple[str, str]:
    """Return ``(safe_stem, lower_extension)`` after validating upload input."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type {ext!r}. Supported: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if not content:
        raise ValueError("Uploaded file is empty.")
    stem = safe_filename_stem(Path(filename).stem, fallback="document")
    return stem, ext


def _unique_upload_path(uploads_dir: Path, stem: str, ext: str) -> Path:
    candidate = uploads_dir / f"{stem}{ext}"
    suffix = 2
    while candidate.exists():
        candidate = uploads_dir / f"{stem}_{suffix}{ext}"
        suffix += 1
    return candidate


def _source_entry(workspace: Path, path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(workspace.resolve()).as_posix()
    except ValueError:
        rel = str(resolved)
    return {
        "path": rel,
        "filename": resolved.name,
        "size": resolved.stat().st_size if resolved.is_file() else 0,
        "sha256": sha256_file(resolved) if resolved.is_file() else "",
    }


def _content_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_workspace_sources(workspace: Path | str, paths: Sequence[Path | str]) -> Path:
    """Persist ordered canonical source paths for a workspace."""
    root = Path(workspace).expanduser().resolve()
    entries = [_source_entry(root, Path(path)) for path in paths]
    sources_path = root / WORKSPACE_SOURCES_FILE
    write_json(sources_path, {"schema_version": 1, "sources": entries})
    return sources_path


def manifest_source_paths(workspace: Path) -> list[Path]:
    """Return ordered existing source files recorded in state.json."""
    inputs = None
    candidate = workspace / "project" / "state.json"
    if candidate.is_file():
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        raw = data.get("ingest", {}).get("inputs") if isinstance(data, dict) else None
        if isinstance(raw, dict):
            inputs = raw
    if not isinstance(inputs, dict):
        return []
    keys = sorted(
        (str(k) for k in inputs if k == "source_document" or str(k).startswith("source_document_")),
        key=lambda k: (0, 0) if k == "source_document" else (1, int(k.rsplit("_", 1)[-1]) if k.rsplit("_", 1)[-1].isdigit() else 999999),
    )
    paths: list[Path] = []
    for key in keys:
        entry = inputs.get(key)
        raw = entry.get("path") if isinstance(entry, dict) else entry
        if not isinstance(raw, str) or not raw:
            continue
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = workspace / candidate
        if candidate.is_file():
            paths.append(candidate.resolve())
    return paths


def workspace_source_paths(workspace: Path | str) -> list[Path]:
    """Return ordered existing source files for a workspace.

    Prefers the explicit ``sources.json`` registry, then legacy ``uploads/``
    files, then the committed ingest manifest inputs.
    """
    root = Path(workspace).expanduser().resolve()
    registry = root / WORKSPACE_SOURCES_FILE
    if registry.is_file():
        try:
            data = json.loads(registry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        raw_sources = data.get("sources") if isinstance(data, dict) else None
        found: list[Path] = []
        if isinstance(raw_sources, list):
            for entry in raw_sources:
                raw = entry.get("path") if isinstance(entry, dict) else entry
                if not isinstance(raw, str) or not raw:
                    continue
                candidate = Path(raw)
                if not candidate.is_absolute():
                    candidate = root / candidate
                if candidate.is_file():
                    found.append(candidate.resolve())
        if found:
            return found

    uploads = root / "uploads"
    upload_files = sorted(
        (p.resolve() for p in uploads.iterdir()
         if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda p: p.name,
    ) if uploads.is_dir() else []
    if upload_files:
        return upload_files

    manifest_sources = manifest_source_paths(root)
    if manifest_sources:
        return manifest_sources

    ingest_dir = root / "project" / "artifacts" / "ingest"
    archived = sorted(
        p.resolve() for p in ingest_dir.glob("source.*") if p.is_file()
    ) if ingest_dir.is_dir() else []
    return archived


def normalize_project_name(name: str) -> str:
    """Validate a user-supplied project name and return its safe folder name."""
    raw = str(name or "").strip()
    if not raw:
        raise ValueError("Project name is required.")
    if raw in {".", ".."} or Path(raw).name != raw or "/" in raw or "\\" in raw:
        raise ValueError("Project name must be a single folder name.")
    safe = safe_filename_stem(raw, fallback="")
    if not safe:
        raise ValueError("Invalid project name.")
    return safe


def create_empty_workspace(
    workspaces_dir: Path | str | None,
    name: str,
) -> Path:
    """Create a named empty project workspace under the workspaces directory."""
    folder = normalize_project_name(name)
    root = resolve_workspaces_dir(workspaces_dir)
    root.mkdir(parents=True, exist_ok=True)
    workspace = root / folder
    if workspace.exists():
        raise FileExistsError(f"Project already exists: {folder}")
    (workspace / "project").mkdir(parents=True, exist_ok=True)
    (workspace / "uploads").mkdir(parents=True, exist_ok=True)
    write_workspace_sources(workspace, [])
    return workspace.resolve()


def create_upload_workspace_many(
    workspaces_dir: Path | str | None,
    files: Sequence[tuple[str, bytes]],
    *,
    workspace_id: str | None = None,
) -> tuple[Path, list[Path], str]:
    """Create one workspace under ``workspaces_dir`` holding multiple uploads."""
    if not files:
        raise ValueError("No files supplied.")
    validated = [(filename, content, *_validate_upload(filename, content)) for filename, content in files]
    seen_hashes: dict[str, str] = {}
    for filename, content, _stem, _ext in validated:
        digest = _content_sha256(content)
        if digest in seen_hashes:
            raise ValueError(
                f"Duplicate file in upload batch: {filename} matches {seen_hashes[digest]}"
            )
        seen_hashes[digest] = filename
    job_id = str(workspace_id or uuid.uuid4().hex[:10])
    first_stem = validated[0][2]
    workspace = resolve_workspaces_dir(workspaces_dir) / f"{first_stem}_{job_id}"
    uploads_dir = workspace / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for filename, content, stem, ext in validated:
        saved = _unique_upload_path(uploads_dir, stem, ext)
        write_bytes_atomic(saved, content)
        saved_paths.append(saved.resolve())
    write_workspace_sources(workspace, saved_paths)
    return workspace, saved_paths, job_id


def create_upload_workspace(
    workspaces_dir: Path | str | None,
    filename: str,
    content: bytes,
    *,
    workspace_id: str | None = None,
) -> tuple[Path, Path, str]:
    """Create a single-file workspace and return ``(workspace, saved_path, id)``."""
    workspace, saved_paths, job_id = create_upload_workspace_many(
        workspaces_dir, [(filename, content)], workspace_id=workspace_id,
    )
    return workspace, saved_paths[0], job_id


def add_workspace_files(
    workspace: Path | str,
    files: Sequence[tuple[str, bytes]],
) -> list[Path]:
    """Register additional uploads in an existing workspace; return all sources."""
    if not files:
        return workspace_source_paths(workspace)
    root = Path(workspace).expanduser().resolve()
    existing = workspace_source_paths(root)
    existing_hashes: dict[str, str] = {}
    for path in existing:
        if path.is_file():
            existing_hashes[sha256_file(path)] = path.name
    validated = []
    for filename, content in files:
        stem, ext = _validate_upload(filename, content)
        digest = _content_sha256(content)
        if digest in existing_hashes:
            raise ValueError(
                f"File already exists in project: {filename} matches {existing_hashes[digest]}"
            )
        existing_hashes[digest] = filename
        validated.append((filename, content, stem, ext))
    uploads_dir = root / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    added: list[Path] = []
    for _filename, content, stem, ext in validated:
        saved = _unique_upload_path(uploads_dir, stem, ext)
        write_bytes_atomic(saved, content)
        added.append(saved.resolve())
    all_sources = [*existing, *added]
    write_workspace_sources(root, all_sources)
    return all_sources


__all__ = [
    "DEFAULT_WORKSPACES_DIR",
    "WORKSPACE_SOURCES_FILE",
    "add_workspace_files",
    "create_empty_workspace",
    "create_upload_workspace",
    "create_upload_workspace_many",
    "manifest_source_paths",
    "normalize_project_name",
    "resolve_workspaces_dir",
    "workspace_source_paths",
    "write_workspace_sources",
]
