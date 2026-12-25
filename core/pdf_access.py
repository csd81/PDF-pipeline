"""Shared authenticated PDF opening for ingestion, extraction and vision.

Passwords are supplied by authorized runtime configuration or the
``HU_PIPE_PDF_PASSWORD`` environment variable. They are never persisted,
included in artifacts, or placed in error messages. Original encrypted bytes
remain unchanged; decrypted content exists only in memory.
"""
from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class PdfAccessError(RuntimeError):
    """Safe PDF access failure carrying a stable diagnostic code."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = str(code)
        self.safe_message = message or _DEFAULT_MESSAGES.get(self.code, "PDF access failed")
        super().__init__(self.safe_message)


_DEFAULT_MESSAGES = {
    "pymupdf_missing": "PyMuPDF is required for PDF processing",
    "missing_pdf": "PDF file is missing",
    "empty_pdf": "PDF file is empty",
    "password_required": "Encrypted PDF requires an authorized password",
    "invalid_password": "PDF password was not accepted",
    "unreadable_pdf": "PDF cannot be read",
}


def resolve_pdf_password(
    config: Mapping[str, Any] | None = None,
    *,
    env_var: str = "HU_PIPE_PDF_PASSWORD",
) -> str | None:
    """Resolve an authorized password without mutating or logging state."""
    if isinstance(config, Mapping):
        for key in ("pdf_password", "password", "user_password"):
            value = config.get(key)
            if isinstance(value, str) and value:
                return value
    value = os.environ.get(env_var, "")
    return value if value else None


def _load_pymupdf() -> Any:
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise PdfAccessError("pymupdf_missing") from exc
    return pymupdf


def auth_error_code(doc: Any, password: str | None) -> str | None:
    """Authenticate an open document, returning a stable error code or None."""
    if not bool(getattr(doc, "needs_pass", False)):
        return None
    if not password:
        return "password_required"
    try:
        authenticated = doc.authenticate(password)
    except Exception:
        return "invalid_password"
    return None if authenticated else "invalid_password"


@contextmanager
def open_authenticated_pdf(
    path: Path | str,
    *,
    password: str | None = None,
) -> Iterator[Any]:
    """Open a PDF locally, authenticating encrypted inputs in memory.

    Raises ``PdfAccessError`` with a content/password-free code and message.
    """
    pymupdf = _load_pymupdf()
    target = Path(path)
    if not target.is_file():
        raise PdfAccessError("missing_pdf")
    try:
        if target.stat().st_size <= 0:
            raise PdfAccessError("empty_pdf")
    except OSError as exc:
        raise PdfAccessError("unreadable_pdf") from exc
    try:
        doc = pymupdf.open(str(target))
    except Exception as exc:
        raise PdfAccessError("unreadable_pdf") from exc
    try:
        error_code = auth_error_code(doc, password)
        if error_code is not None:
            raise PdfAccessError(error_code)
        yield doc
    finally:
        try:
            doc.close()
        except (OSError, RuntimeError, ValueError):
            pass
