"""Unicode/math formatting helpers for Markdown export."""
from __future__ import annotations

import re
from typing import Any

from pylatexenc.latexencode import unicode_to_latex

from core.text_utils import MATH_SPAN_RE, sanitize_text

_SUPERSCRIPT_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱˣʲᵏˡᵐᵃᵇᶜᵈᵉᶠᵍʰᵒᵖʳˢᵗᵘᵛʷʸᶻᵀ"
_SUBSCRIPT_CHARS = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜᵢⱼᵣᵤᵥ"
_SCRIPT_NORM_TABLE = str.maketrans(
    _SUPERSCRIPT_CHARS + _SUBSCRIPT_CHARS,
    "0123456789+-=()nixjklmabcdefghoprstuvwyzT"
    "0123456789+-=()aeoxhklmnpstijruv",
)
_MATH_MARKER_CHARS = frozenset(
    "∂ΔΣ∑∏∫√∞≈≠≤≥±∓×÷·½¼¾⅓⅔αβγδεζηθικλμνξπρστυφχψωΓΘΛΞΠΦΨΩ→←↔ℓ"
) | frozenset(ch for ch in _SUBSCRIPT_CHARS if ch not in "₀₁₂₃₄₅₆₇₈₉")
_MATH_ATOM_CHARS = (
    "A-Za-z0-9"
    + re.escape(_SUBSCRIPT_CHARS + _SUPERSCRIPT_CHARS + "".join(_MATH_MARKER_CHARS))
)
_MATH_LATEX_OVERRIDES = {
    "Σ": r"\sum ",
    "√": r"\sqrt ",
    "½": r"\frac{1}{2}",
    "¼": r"\frac{1}{4}",
    "¾": r"\frac{3}{4}",
    "⅓": r"\frac{1}{3}",
    "⅔": r"\frac{2}{3}",
    "·": r"\cdot ",
    "×": r"\times ",
    "÷": r"\div ",
    "→": r"\to ",
    "←": r"\leftarrow ",
    "…": r"\ldots ",
}
_MATH_SCRIPT_SUFFIX = r"(?:(?:_|\^)(?:\{[^{}]*\}|[A-Za-z0-9]+))*"
_MATH_ATOM_RE = rf"(?:\d+(?:[.,]\d+)?|[{_MATH_ATOM_CHARS}]+{_MATH_SCRIPT_SUFFIX})"
_MATH_OP_RE = r"(?:=|−|-|\+|\*|/|·|×|≈|≤|≥|≠|<|>)"
_MATH_EXPR_RE = re.compile(rf"(?<![\w]){_MATH_ATOM_RE}(?:\s*{_MATH_OP_RE}\s*{_MATH_ATOM_RE})*(?![\w])")
_EQUATION_LINE_MARKER_RE = re.compile("[" + re.escape("".join(_MATH_MARKER_CHARS) + "_^") + "]")
_MATH_MARKER_RE = re.compile("[" + re.escape("".join(_MATH_MARKER_CHARS)) + "]")
_MATH_ESCAPE_MAP = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
    "$": r"\$", "&": r"\&", "#": r"\#", "%": r"\%",
    "_": r"\_", "~": r"\textasciitilde{}", "^": r"\^{}",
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


def _symbol_to_math_latex(ch: str, *, escape_ascii: bool = True) -> str:
    if escape_ascii and ch in _MATH_ESCAPE_MAP:
        return _MATH_ESCAPE_MAP[ch]
    if ch in _MATH_LATEX_OVERRIDES:
        return _MATH_LATEX_OVERRIDES[ch]
    if ch in {"−", "–", "—"}:
        return "-"
    if ord(ch) < 128:
        return ch
    encoded = unicode_to_latex(ch, non_ascii_only=True, unknown_char_policy="keep")
    if encoded.startswith(r"\ensuremath{") and encoded.endswith("}"):
        return encoded[len(r"\ensuremath{"):-1] + " "
    return ch


def _map_math_symbols(text: str, *, escape_ascii: bool) -> str:
    return "".join(_symbol_to_math_latex(ch, escape_ascii=escape_ascii) for ch in text)


def unicode_math_to_latex(text: Any) -> str:
    """Convert OCR/Unicode mathematics into LaTeX math-mode notation via pylatexenc."""
    raw = str(text or "")
    pieces: list[str] = []
    index = 0
    while index < len(raw):
        ch = raw[index]
        if ch in "_^" and not (index > 0 and raw[index - 1] == "\\"):
            parsed = _parse_script(raw, index)
            if parsed is not None:
                inner, end = parsed
                pieces.append(ch + "{" + _map_math_symbols(inner, escape_ascii=False) + "}")
                index = end
                continue
        if ch in _SUBSCRIPT_CHARS or ch in _SUPERSCRIPT_CHARS:
            is_sub = ch in _SUBSCRIPT_CHARS
            chars = _SUBSCRIPT_CHARS if is_sub else _SUPERSCRIPT_CHARS
            end = index
            while end < len(raw) and raw[end] in chars:
                end += 1
            pieces.append(("_" if is_sub else "^") + "{" + raw[index:end].translate(_SCRIPT_NORM_TABLE) + "}")
            index = end
            continue
        pieces.append(_symbol_to_math_latex(ch))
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


def _convert_inline_math(line: str) -> str:
    if not _MATH_MARKER_RE.search(line):
        return line

    def _repl(match: re.Match[str]) -> str:
        expr = match.group(0)
        if not _MATH_MARKER_RE.search(expr):
            return expr
        converted = unicode_math_to_latex(expr).strip()
        return f"${converted}$" if converted else expr

    return _MATH_EXPR_RE.sub(_repl, line)


def render_markdown_with_math(text: Any) -> str:
    """Convert Unicode math in plain Markdown text to LaTeX math delimiters."""
    raw = sanitize_text(str(text or "").replace("\r\n", "\n").replace("\r", "\n"))
    if not _MATH_MARKER_RE.search(raw):
        return raw
    pieces: list[str] = []
    cursor = 0
    for match in MATH_SPAN_RE.finditer(raw):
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
            out.append(_convert_inline_math(line))
    return "\n".join(out)


__all__ = [
    "is_equation_line",
    "render_markdown_with_math",
    "unicode_math_to_latex",
]
