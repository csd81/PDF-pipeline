"""Offline fast TeX compiler fixture for tests that do not exercise real typesetting."""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf


def fake_tex_compiler(tex_path: Path) -> bytes:
    """Render the plain text found in a generated TeX document into a minimal PDF.

    The source-reconstruction stage only needs a readable PDF whose text contains
    the document objects; this avoids invoking Tectonic in unrelated pipeline
    tests. Tests that assert real TeX/PDF typesetting still inject the real
    compiler/engine explicitly.
    """
    tex = Path(tex_path).read_text(encoding="utf-8", errors="replace")
    body = tex.split("\\begin{document}", 1)[-1].split("\\end{document}", 1)[0]
    chunks = body.split("\\clearpage")
    font_file = next(
        (candidate for candidate in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ) if Path(candidate).is_file()),
        None,
    )
    doc = pymupdf.open()
    try:
        for chunk in chunks:
            chunk = re.sub(r"(?m)(?<!\\)%.*$", "", chunk)
            chunk = re.sub(r"\\begin\{textblock\*\}.*?\n", "", chunk)
            chunk = re.sub(r"\\end\{textblock\*\}", " ", chunk)
            chunk = re.sub(r"\\fontsize\{[^}]*\}\{[^}]*\}", " ", chunk)
            plain = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", chunk)
            plain = plain.replace("{", " ").replace("}", " ").replace("$", " ").replace("\\", " ")
            plain = re.sub(r"[^0-9A-Za-zÀ-ÿĀ-ſα-ωΑ-Ω∑∂ΔΣ√≤≥≠≈±×÷·\s.,;:()\-=+/%\[\]^_]", " ", plain)
            plain = " ".join(plain.split())
            page = doc.new_page(width=595, height=842)
            # Wrap into short lines and use a small font; content is only used for text checks.
            words = plain.split()
            lines: list[str] = []
            line = ""
            for word in words:
                candidate = f"{line} {word}".strip()
                if len(candidate) > 100:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            if line:
                lines.append(line)
            for index, text_line in enumerate(lines):
                y = 24 + index * 10.0
                if y > 830:
                    break
                if font_file:
                    page.insert_text((20, y), text_line, fontsize=6, fontname="dejavu", fontfile=font_file)
                else:
                    page.insert_text((20, y), text_line, fontsize=6)
        return doc.tobytes()
    finally:
        doc.close()
