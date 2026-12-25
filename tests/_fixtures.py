"""Offline fast TeX compiler fixture for tests that do not exercise real typesetting."""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf

MINIMAL_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]>>endobj\n"
    b"trailer<</Root 1 0 R>>\n%%EOF\n"
)

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_TEXTBLOCK_RE = re.compile(
    r"\\begin\{textblock\*\}\{([\d.]+)bp\}\(([\d.-]+)bp,([\d.-]+)bp\)(.*?)\\end\{textblock\*\}",
    re.DOTALL,
)
_FONTSIZE_RE = re.compile(r"\\fontsize\{([\d.]+)bp\}\{[^}]*\}")


def _plain_text(chunk: str) -> str:
    chunk = re.sub(r"(?m)(?<!\\)%.*$", "", chunk)
    chunk = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", chunk)
    chunk = chunk.replace("{", " ").replace("}", " ").replace("$", " ").replace("\\", " ")
    chunk = re.sub(r"[^0-9A-Za-zÀ-ÿĀ-ſα-ωΑ-Ω∑∂ΔΣ√≤≥≠≈±×÷·\s.,;:()\-=+/%\[\]^_]", " ", chunk)
    return " ".join(chunk.split())


def _wrap_lines(text: str, font: pymupdf.Font | None, font_size: float, width: float) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if font is not None and font.text_length(candidate, font_size) > width:
            if current:
                lines.append(current)
            current = word
        elif font is None and len(candidate) > max(10, int(width / (font_size * 0.5))):
            if current:
                lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _render_chunk(page: pymupdf.Page, chunk: str, font_file: str | None, font: pymupdf.Font | None) -> None:
    blocks = list(_TEXTBLOCK_RE.finditer(chunk))
    if not blocks:
        plain = _plain_text(chunk)
        lines = _wrap_lines(plain, font, 6.0, 550.0)
        for index, text_line in enumerate(lines):
            y = 24 + index * 10.0
            if y > page.rect.height - 5:
                break
            if font_file:
                page.insert_text((20, y), text_line, fontsize=6, fontname="dejavu", fontfile=font_file)
            else:
                page.insert_text((20, y), text_line, fontsize=6)
        return
    for match in blocks:
        width = max(1.0, float(match.group(1)))
        x = float(match.group(2))
        y = float(match.group(3))
        content = match.group(4)
        size_match = _FONTSIZE_RE.search(content)
        font_size = min(48.0, max(4.0, float(size_match.group(1)) if size_match else 9.0))
        content = _FONTSIZE_RE.sub(" ", content)
        plain = _plain_text(content)
        if not plain:
            continue
        if font is not None:
            full_width = font.text_length(plain, font_size)
            if full_width > width > 0:
                scaled = font_size * width / full_width
                if scaled >= 5.0:
                    font_size = scaled
                    lines = [plain]
                else:
                    lines = _wrap_lines(plain, font, font_size, width)
            else:
                lines = [plain]
        else:
            lines = _wrap_lines(plain, font, font_size, width)
        for index, text_line in enumerate(lines):
            baseline = y + font_size + index * font_size * 1.25
            if baseline > page.rect.height - 1:
                break
            if font_file:
                page.insert_text((x, baseline), text_line, fontsize=font_size, fontname="dejavu", fontfile=font_file)
            else:
                page.insert_text((x, baseline), text_line, fontsize=font_size)


def fake_tex_compiler(tex_path: Path) -> bytes:
    """Render generated TeX text/textblock content into a minimal offline PDF.

    The pipeline only needs a readable PDF whose text and block geometry match
    the objects; this avoids invoking Tectonic in unrelated pipeline tests.
    Tests that assert real TeX typesetting can inject the real compiler/engine.
    """
    tex = Path(tex_path).read_text(encoding="utf-8", errors="replace")
    body = tex.split("\\begin{document}", 1)[-1].split("\\end{document}", 1)[0]
    chunks = body.split("\\clearpage")
    font_file = next((c for c in _FONT_CANDIDATES if Path(c).is_file()), None)
    try:
        font = pymupdf.Font(fontfile=font_file) if font_file else None
    except Exception:
        font = None
    doc = pymupdf.open()
    try:
        for chunk in chunks:
            page = doc.new_page(width=595, height=842)
            _render_chunk(page, chunk, font_file, font)
        return doc.tobytes()
    finally:
        doc.close()
