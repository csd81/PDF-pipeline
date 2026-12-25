"""Shared LaTeX symbol tables and Unicode/math formatting helpers."""
from __future__ import annotations

import re
from typing import Any

from core.text_utils import MATH_SPAN_RE as _MATH_SPAN_RE, sanitize_text

UNSAFE_TEX_RE = re.compile(
    r"\\(?:write18|input|include|includeonly|openout|openin|read|catcode|def|edef|gdef|xdef|"
    r"let|newcommand|renewcommand|providecommand|directlua|shellescape|special|"
    r"lstinputlisting|verbatiminput|inputminted)(?![A-Za-z])",
    re.IGNORECASE,
)

MATH_SYMBOL_CHARS = "≤≥≠≈±×÷·∂Σ∑∏∫√∞→←↔−⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹⁼⁽⁾ⁿ"
MATH_SYMBOL_RE = re.compile("[" + re.escape(MATH_SYMBOL_CHARS) + "]")

TEX_UNICODE_FALLBACK_PREAMBLE = (
    "\\IfFileExists{newunicodechar.sty}{%\n"
    "\\usepackage{newunicodechar}\n"
    "\\newunicodechar{✓}{\\ensuremath{\\checkmark}}\n"
    "\\newunicodechar{✔}{\\ensuremath{\\checkmark}}\n"
    "\\newunicodechar{✗}{\\ensuremath{\\times}}\n"
    "\\newunicodechar{✘}{\\ensuremath{\\times}}\n"
    "\\newunicodechar{−}{\\ensuremath{-}}\n"
    "\\newunicodechar{≤}{\\ensuremath{\\leq}}\n"
    "\\newunicodechar{≥}{\\ensuremath{\\geq}}\n"
    "\\newunicodechar{≈}{\\ensuremath{\\approx}}\n"
    "\\newunicodechar{≠}{\\ensuremath{\\neq}}\n"
    "\\newunicodechar{±}{\\ensuremath{\\pm}}\n"
    "\\newunicodechar{×}{\\ensuremath{\\times}}\n"
    "\\newunicodechar{→}{\\ensuremath{\\to}}\n"
    "\\newunicodechar{←}{\\ensuremath{\\leftarrow}}\n"
    "\\newunicodechar{↔}{\\ensuremath{\\leftrightarrow}}\n"
    "\\newunicodechar{∞}{\\ensuremath{\\infty}}\n"
    "}{}\n"
)
LATEX_PREAMBLE = (
    "\\documentclass{article}\n"
    "\\usepackage{fontspec}\n"
    "\\usepackage{amsmath,amssymb}\n"
    + TEX_UNICODE_FALLBACK_PREAMBLE +
    "\\IfFontExistsTF{DejaVu Serif}{\\setmainfont{DejaVu Serif}}{}\n"
    "\\pagestyle{empty}\n"
    "\\begin{document}\n"
)
LATEX_POSTAMBLE = "\n\\end{document}\n"

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}


def escape_latex(text: Any) -> str:
    """Escape plain text so it renders literally under XeTeX/fontspec."""
    raw = sanitize_text(str(text or "").replace("\r\n", "\n").replace("\r", "\n"))
    escaped = "".join(
        TEX_TEXT_SYMBOLS.get(ch, _LATEX_ESCAPES.get(ch, ch)) for ch in raw
    )
    # Blank lines become paragraph breaks; single newlines become spaces.
    paragraphs = [part.replace("\n", " ") for part in escaped.split("\n\n")]
    return "\\par\n".join(paragraphs)


_UNSAFE_MATH_RE = re.compile(
    r"\\(?:input|include|write18|write|openout|openin|read|catcode|def|edef|gdef|xdef|let|"
    r"futurelet|newcommand|renewcommand|providecommand|directlua|shellescape|special|"
    r"usepackage|documentclass|includegraphics|href|url|lstinputlisting|verbatiminput|"
    r"inputminted|verb)(?![A-Za-z])",
    re.IGNORECASE,
)
_ALLOWED_MATH_ENVS = frozenset({
    "equation", "equation*", "align", "align*", "aligned", "gather", "gather*",
    "gathered", "matrix", "pmatrix", "bmatrix", "vmatrix", "Bmatrix", "cases",
    "array", "split", "multline", "multline*", "subequations", "smallmatrix",
})


def math_safety_issues(expr: Any) -> list[str]:
    """Return deterministic safety issue codes for an untrusted LaTeX math span."""
    raw = str(expr or "")
    issues: list[str] = []
    if any(ord(ch) < 32 and ch not in "\n\t\r" for ch in raw):
        issues.append("unsafe_math_control_character")
    for match in _UNSAFE_MATH_RE.finditer(raw):
        issues.append(f"unsafe_math_command:{match.group(0)}")
    for match in re.finditer(r"\\(begin|end)\s*\{([^{}]*)\}", raw):
        if match.group(2).strip() not in _ALLOWED_MATH_ENVS:
            issues.append(f"unsafe_math_environment:{match.group(2).strip()}")
    if re.search(r"_(?:\{[^{}]*\}|[A-Za-z0-9])\s*_", raw):
        issues.append("unsafe_math_double_subscript")
    if re.search(r"\^(?:\{[^{}]*\}|[A-Za-z0-9])\s*\^", raw):
        issues.append("unsafe_math_double_superscript")
    return issues


_SUPERSCRIPT_MAP = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6",
    "⁷": "7", "⁸": "8", "⁹": "9", "⁺": "+", "⁻": "-", "⁼": "=", "⁽": "(",
    "⁾": ")", "ⁿ": "n", "ⁱ": "i", "ˣ": "x", "ʲ": "j", "ᵏ": "k", "ˡ": "l",
    "ᵐ": "m", "ᵃ": "a", "ᵇ": "b", "ᶜ": "c", "ᵈ": "d", "ᵉ": "e", "ᶠ": "f",
    "ᵍ": "g", "ʰ": "h", "ᵒ": "o", "ᵖ": "p", "ʳ": "r", "ˢ": "s", "ᵗ": "t",
    "ᵘ": "u", "ᵛ": "v", "ʷ": "w", "ʸ": "y", "ᶻ": "z", "ᵀ": "T",
}
_SUBSCRIPT_MAP = {
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6",
    "₇": "7", "₈": "8", "₉": "9", "₊": "+", "₋": "-", "₌": "=", "₍": "(",
    "₎": ")", "ₐ": "a", "ₑ": "e", "ₒ": "o", "ₓ": "x", "ₕ": "h", "ₖ": "k",
    "ₗ": "l", "ₘ": "m", "ₙ": "n", "ₚ": "p", "ₛ": "s", "ₜ": "t", "ᵢ": "i",
    "ⱼ": "j", "ᵣ": "r", "ᵤ": "u", "ᵥ": "v",
}
_MATH_SYMBOL_MAP = {
    "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ",
    "ε": r"\varepsilon ", "ζ": r"\zeta ", "η": r"\eta ", "θ": r"\theta ",
    "ι": r"\iota ", "κ": r"\kappa ", "λ": r"\lambda ", "μ": r"\mu ",
    "ν": r"\nu ", "ξ": r"\xi ", "π": r"\pi ", "ρ": r"\rho ",
    "σ": r"\sigma ", "τ": r"\tau ", "υ": r"\upsilon ", "φ": r"\varphi ",
    "χ": r"\chi ", "ψ": r"\psi ", "ω": r"\omega ", "Γ": r"\Gamma ",
    "Δ": r"\Delta ", "Θ": r"\Theta ", "Λ": r"\Lambda ", "Ξ": r"\Xi ",
    "Π": r"\Pi ", "Σ": r"\sum ", "∑": r"\sum ", "Φ": r"\Phi ",
    "Ψ": r"\Psi ", "Ω": r"\Omega ", "∂": r"\partial ", "∏": r"\prod ",
    "∫": r"\int ", "∇": r"\nabla ", "∞": r"\infty ", "√": r"\sqrt ",
    "½": r"\frac{1}{2}", "¼": r"\frac{1}{4}", "¾": r"\frac{3}{4}",
    "⅓": r"\frac{1}{3}", "⅔": r"\frac{2}{3}", "·": r"\cdot ",
    "×": r"\times ", "÷": r"\div ", "±": r"\pm ", "∓": r"\mp ",
    "≤": r"\leq ", "≥": r"\geq ", "≠": r"\neq ", "≈": r"\approx ",
    "→": r"\to ", "←": r"\leftarrow ", "↔": r"\leftrightarrow ",
    "∈": r"\in ", "∀": r"\forall ", "∃": r"\exists ", "ℓ": r"\ell ",
    "−": "-", "–": "-", "—": "-", "…": r"\ldots ", "⋯": r"\cdots ",
}
_MATH_MARKER_CHARS = frozenset(
    "∂ΔΣ∑∏∫√∞≈≠≤≥±∓×÷·½¼¾⅓⅔αβγδεζηθικλμνξπρστυφχψωΓΘΛΞΠΦΨΩ→←↔ℓ"
) | frozenset(ch for ch in _SUBSCRIPT_MAP if ch not in "₀₁₂₃₄₅₆₇₈₉")
_MATH_ATOM_CHARS = (
    "A-Za-z0-9"
    + re.escape("".join(_SUBSCRIPT_MAP) + "".join(_SUPERSCRIPT_MAP) + "".join(_MATH_MARKER_CHARS))
)
_MATH_SCRIPT_SUFFIX = r"(?:(?:_|\^)(?:\{[^{}]*\}|[A-Za-z0-9]+))*"
_MATH_ATOM_RE = rf"(?:\d+(?:[.,]\d+)?|[{_MATH_ATOM_CHARS}]+{_MATH_SCRIPT_SUFFIX})"
_MATH_OP_RE = r"(?:=|−|-|\+|\*|/|·|×|≈|≤|≥|≠|<|>)"
_MATH_EXPR_RE = re.compile(rf"(?<![\w]){_MATH_ATOM_RE}(?:\s*{_MATH_OP_RE}\s*{_MATH_ATOM_RE})*(?![\w])")
_ASCII_SCRIPT_RE = re.compile(
    r"(?<![A-Za-z0-9_\\])"
    r"[A-Za-z][A-Za-z0-9]*"
    r"(?:(?:_|\^)(?:\{[^{}]*\}|[A-Za-z0-9]+))+"
    r"(?![A-Za-z0-9_])"
)


def _escape_with_ascii_scripts(line: str) -> str:
    pieces: list[str] = []
    cursor = 0
    for match in _ASCII_SCRIPT_RE.finditer(line):
        pieces.append(escape_latex(line[cursor:match.start()]))
        converted = unicode_math_to_latex(match.group(0)).strip()
        if converted and not math_safety_issues(converted):
            pieces.append(f"${converted}$")
        else:
            pieces.append(escape_latex(match.group(0)))
        cursor = match.end()
    pieces.append(escape_latex(line[cursor:]))
    return "".join(pieces)
_EQUATION_LINE_MARKER_RE = re.compile("[" + re.escape("".join(_MATH_MARKER_CHARS) + "_^") + "]")
_MATH_MARKER_RE = re.compile("[" + re.escape("".join(_MATH_MARKER_CHARS)) + "]")
_SUB_RUN_RE = re.compile("[" + re.escape("".join(_SUBSCRIPT_MAP)) + "]+")
_SUP_RUN_RE = re.compile("[" + re.escape("".join(_SUPERSCRIPT_MAP)) + "]+")
_MATH_ESCAPE_MAP = {
    k: v for k, v in _LATEX_ESCAPES.items() if k not in {"^", "<", ">"}
} | {
    "^": r"\^{}", "&": r"\&", "#": r"\#", "%": r"\%", "$": r"\$",
    "~": r"\textasciitilde{}",
}


def _parse_script(raw: str, start: int) -> tuple[str, int] | None:
    index = start + 1
    if index >= len(raw):
        return None
    if raw[index] == "{":
        depth = 1
        cursor = index + 1
        inner: list[str] = []
        while cursor < len(raw):
            ch = raw[cursor]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return "".join(inner), cursor + 1
            inner.append(ch)
            cursor += 1
        return None
    match = re.match(r"[A-Za-z0-9]+", raw[index:])
    if match:
        return match.group(0), index + len(match.group(0))
    return None


def unicode_math_to_latex(text: Any) -> str:
    """Convert OCR/Unicode mathematics into LaTeX math-mode notation."""
    raw = str(text or "")
    pieces: list[str] = []
    index = 0
    while index < len(raw):
        ch = raw[index]
        if ch in "_^" and not (index > 0 and raw[index - 1] == "\\"):
            parsed = _parse_script(raw, index)
            if parsed is not None:
                inner, end = parsed
                mapped_inner = "".join(_MATH_SYMBOL_MAP.get(c, c) for c in inner)
                pieces.append(ch + "{" + mapped_inner + "}")
                index = end
                continue
        if ch in _SUBSCRIPT_MAP:
            end = index
            while end < len(raw) and raw[end] in _SUBSCRIPT_MAP:
                end += 1
            pieces.append("_{" + "".join(_SUBSCRIPT_MAP[c] for c in raw[index:end]) + "}")
            index = end
            continue
        if ch in _SUPERSCRIPT_MAP:
            end = index
            while end < len(raw) and raw[end] in _SUPERSCRIPT_MAP:
                end += 1
            pieces.append("^{" + "".join(_SUPERSCRIPT_MAP[c] for c in raw[index:end]) + "}")
            index = end
            continue
        escaped = _MATH_ESCAPE_MAP.get(ch, ch)
        pieces.append("".join(_MATH_SYMBOL_MAP.get(c, c) for c in escaped))
        index += 1
    return "".join(pieces)


def is_equation_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 160:
        return False
    if not _EQUATION_LINE_MARKER_RE.search(stripped) or not re.search(r"[=<>≈≤≥≠]", stripped):
        return False
    # Reject prose sentences that merely contain an inline formula.
    if re.search(r"\b[A-Za-zÀ-ÿ]{4,}\b", stripped):
        return False
    return True


def _equation_latex(line: str) -> str:
    math = unicode_math_to_latex(line.strip())
    match = re.search(r"\s+\((\d+)\)\s*$", math)
    if match:
        math = math[:match.start()].rstrip() + r" \quad (" + match.group(1) + ")"
    return math


def _convert_inline_math(line: str, *, markdown: bool = False) -> str:
    if not _MATH_MARKER_RE.search(line):
        return line

    def _repl(match: re.Match[str]) -> str:
        expr = match.group(0)
        if not _MATH_MARKER_RE.search(expr):
            return expr
        converted = unicode_math_to_latex(expr).strip()
        return f"${converted}$" if converted else expr

    return _MATH_EXPR_RE.sub(_repl, line)


def _render_plain_latex(raw: str, *, inline_equations: bool = False) -> str:
    if not _MATH_MARKER_RE.search(raw) and not is_equation_line(raw):
        if _ASCII_SCRIPT_RE.search(raw):
            return "\n\n".join(
                "\n".join(_escape_with_ascii_scripts(line) for line in paragraph.split("\n"))
                for paragraph in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n\n")
            )
        return escape_latex(raw)
    paragraphs = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n\n")
    rendered_paras: list[str] = []
    for paragraph in paragraphs:
        lines = paragraph.split("\n")
        segments: list[str] = []
        text_buffer: list[str] = []

        def flush_text() -> None:
            if text_buffer:
                joined = " ".join(part.strip() for part in text_buffer if part.strip())
                if joined:
                    # Escape prose pieces while keeping generated inline math spans intact.
                    segments.append(_escape_prose_with_inline_math(joined))
                text_buffer.clear()

        for line in lines:
            if is_equation_line(line):
                flush_text()
                if inline_equations:
                    segments.append("$" + _equation_latex(line) + "$")
                else:
                    segments.append("\\[" + _equation_latex(line) + "\\]")
            else:
                text_buffer.append(line)
        flush_text()
        rendered_paras.append("\n\n".join(segments))
    return "\n\\par\n".join(rendered_paras)


def _escape_prose_with_inline_math(line: str) -> str:
    if not _MATH_MARKER_RE.search(line):
        if _ASCII_SCRIPT_RE.search(line):
            return _escape_with_ascii_scripts(line)
        return escape_latex(line)
    pieces: list[str] = []
    cursor = 0

    def _convert_match(match: re.Match[str]) -> str:
        nonlocal cursor
        expr = match.group(0)
        if not _MATH_MARKER_RE.search(expr) and not _ASCII_SCRIPT_RE.search(expr):
            return expr
        pieces.append(escape_latex(line[cursor:match.start()]))
        converted = unicode_math_to_latex(expr).strip()
        if converted and not math_safety_issues(converted):
            pieces.append(f"${converted}$")
        else:
            pieces.append(escape_latex(expr))
        cursor = match.end()
        return ""

    _MATH_EXPR_RE.sub(_convert_match, line)
    pieces.append(escape_latex(line[cursor:]))
    return "".join(pieces)


def render_text_with_math(text: Any, *, inline_equations: bool = False) -> str:
    """Escape prose for LaTeX while preserving/promoting math to math mode."""
    raw = sanitize_text(str(text or "").replace("\r\n", "\n").replace("\r", "\n"))
    pieces: list[str] = []
    cursor = 0
    for match in _MATH_SPAN_RE.finditer(raw):
        if match.start() > cursor:
            pieces.append(_render_plain_latex(raw[cursor:match.start()], inline_equations=inline_equations))
        token = match.group(0)
        if math_safety_issues(token):
            pieces.append(escape_latex(token))
        else:
            pieces.append(token)
        cursor = match.end()
    if cursor < len(raw):
        pieces.append(_render_plain_latex(raw[cursor:], inline_equations=inline_equations))
    return "".join(pieces)


def render_markdown_with_math(text: Any) -> str:
    """Convert Unicode math in plain Markdown text to LaTeX math delimiters."""
    raw = sanitize_text(str(text or "").replace("\r\n", "\n").replace("\r", "\n"))
    if not _MATH_MARKER_RE.search(raw):
        return raw
    pieces: list[str] = []
    cursor = 0
    for match in _MATH_SPAN_RE.finditer(raw):
        if match.start() > cursor:
            pieces.append(_markdown_plain_math(raw[cursor:match.start()]))
        token = match.group(0)
        if token.startswith("\\[") or token.startswith("\\("):
            inner = token[2:-2]
            pieces.append(("$$" if token.startswith("\\[") else "$") + inner + ("$$" if token.startswith("\\[") else "$"))
        else:
            pieces.append(token)
        cursor = match.end()
    if cursor < len(raw):
        pieces.append(_markdown_plain_math(raw[cursor:]))
    return "".join(pieces)


def _markdown_plain_math(raw: str) -> str:
    if not _MATH_MARKER_RE.search(raw):
        return raw
    lines = raw.split("\n")
    out: list[str] = []
    for line in lines:
        if is_equation_line(line):
            out.append("$$" + _equation_latex(line) + "$$")
        else:
            out.append(_convert_inline_math(line, markdown=True))
    return "\n".join(out)


TEX_TEXT_SYMBOLS: dict[str, str] = {
    "✓": r"$\checkmark$",
    "✔": r"$\checkmark$",
    "✗": r"$\times$",
    "✘": r"$\times$",
    "−": r"$-$",
    "≤": r"$\leq$",
    "≥": r"$\geq$",
    "≈": r"$\approx$",
    "≠": r"$\neq$",
    "±": r"$\pm$",
    "×": r"$\times$",
    "→": r"$\to$",
    "←": r"$\leftarrow$",
    "↔": r"$\leftrightarrow$",
    "∞": r"$\infty$",
    "∈": r"$\in$",
    "∉": r"$\notin$",
    "⊂": r"$\subset$",
    "⊃": r"$\supset$",
    "⊆": r"$\subseteq$",
    "⊇": r"$\supseteq$",
    "Ω": r"$\Omega$",
}
from core.tex_compiler import compile_tex_to_pdf, find_executable  # noqa: E402,F401 - re-export


__all__ = [
    "LATEX_POSTAMBLE",
    "LATEX_PREAMBLE",
    "TEX_UNICODE_FALLBACK_PREAMBLE",
    "MATH_SYMBOL_CHARS",
    "MATH_SYMBOL_RE",
    "UNSAFE_TEX_RE",
    "is_equation_line",
    "unicode_math_to_latex",
    "render_markdown_with_math",
    "TEX_TEXT_SYMBOLS",
    "compile_tex_to_pdf",
    "escape_latex",
    "find_executable",
    "math_safety_issues",
    "render_text_with_math",
]
