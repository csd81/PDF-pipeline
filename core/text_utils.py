"""Shared text, number, math, and chapter-pair primitives.

Shared deterministic text helpers with no phase-package dependencies.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any

MATH_SPAN_RE = re.compile(
    r"\$\$(?:\\.|[^\\])*?\$\$"
    r"|\\\[(?:\\.|[^\\])*?\\\]"
    r"|(?<!\\)\$(?!\$)(?:\\.|[^$\\\r\n]|\r?\n(?!\r?\n))+?\$"
    r"|\\\((?:\\.|[^\\\n])+?\\\)"
)
NEG_EN_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|nothing|nowhere|without|cannot|can['’]t|won['’]t|"
    r"wouldn['’]t|don['’]t|doesn['’]t|didn['’]t|isn['’]t|aren['’]t|wasn['’]t|"
    r"weren['’]t|shouldn['’]t|couldn['’]t|mustn['’]t|hardly|scarcely|barely|"
    r"fail(?:s|ed|ing)?\s+to|unable|impossible|non[-\s][a-z]{2,})\b",
    re.IGNORECASE,
)
NEG_HU_RE = re.compile(
    r"\b(?:nem|ne|nincs|nincsen|nincsenek|soha|sem|semmi|senki|semelyik|sehol|"
    r"nélkül|képtelen\w*|lehetetlen\w*|tilos|nem\s+szabad|nem\s+tud\w*)\b",
    re.IGNORECASE,
)
_LIGATURE_MAP: dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}


def sanitize_text(text: Any) -> str:
    """Normalize typographic ligatures and drop TeX-invalid control characters."""
    raw = str(text or "")
    if not raw:
        return ""
    normalized = "".join(_LIGATURE_MAP.get(ch, ch) for ch in raw)
    return "".join(
        ch for ch in normalized
        if ch in "\n\t"
        or (ord(ch) >= 32 and ord(ch) != 127 and not 0x80 <= ord(ch) <= 0x9F)
    )

def fold_accents(text: Any) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", str(text or ""))
        if not unicodedata.combining(ch)
    )


FORBIDDEN_MARKDOWN_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<!--"),
    re.compile(r"⟦P\d+:"),
    re.compile(r"%%P\d+:"),
    re.compile(r"\b(?:bbox|object_id|segment_id|source_lock_id)\s*[:=]"),
)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
TOC_LINK_RE = re.compile(r"\]\(#([^)\s]+)\)")


def slugify(text: Any, used: dict[str, int] | None = None) -> str:
    """Convert heading text into a deterministic GitHub-style Markdown anchor slug."""
    base = re.sub(r"[^a-z0-9]+", "-", str(text or "").strip().casefold()).strip("-") or "section"
    if used is None:
        return base
    count = used.get(base, 0)
    used[base] = count + 1
    return base if count == 0 else f"{base}-{count + 1}"


def broken_toc_anchors(text: str) -> list[str]:
    """Return any Markdown TOC anchor targets (#slug) lacking a matching heading."""
    anchors: set[str] = set()
    used_slugs: dict[str, int] = {}
    for line in text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            anchors.add(slugify(match.group(2), used_slugs))
    return [target for target in TOC_LINK_RE.findall(text) if target not in anchors]


_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_filename_stem(value: Any, fallback: str = "item") -> str:
    """Sanitize an identifier or path stem for safe filenames and TeX comments."""
    cleaned = _SAFE_STEM_RE.sub("_", str(value or "")).strip("._")
    return cleaned or fallback


def alnum_tokens(text: Any, *, min_length: int = 2) -> set[str]:
    """Extract lowercase ASCII alphanumeric tokens of at least min_length."""
    pattern = rf"[a-z0-9]{{{max(1, int(min_length))},}}"
    return set(re.findall(pattern, str(text or "").casefold()))


def word_tokens(
    text: Any,
    *,
    min_length: int = 2,
    include_numbers: bool = False,
    alphanumeric: bool = False,
    casefold: bool = True,
    normalize: str | None = None,
    exclude: Iterable[str] | None = None,
) -> list[str]:
    """Extract lowercase word tokens; optionally keep numbers."""
    raw = str(text or "")
    if normalize:
        raw = unicodedata.normalize(normalize, raw)
    if casefold:
        raw = raw.casefold()
    if alphanumeric:
        pattern = r"[^\W_]+"
    elif include_numbers:
        pattern = r"\d+(?:[.,]\d+)*|[^\W\d_]+"
    else:
        pattern = r"[^\W\d_]+"

    tokens: list[str] = []
    for token in re.findall(pattern, raw, re.UNICODE):
        if include_numbers and not alphanumeric and re.fullmatch(r"\d+(?:[.,]\d+)*", token) or len(token) >= min_length:
            tokens.append(token)
    if exclude:
        blocked = set(exclude)
        tokens = [token for token in tokens if token not in blocked]
    return tokens



_LATEX_MATH_COMMANDS: dict[str, str] = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "iota": "ι",
    "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ",
    "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "sum": "∑", "prod": "∏", "partial": "∂", "cdot": "·", "times": "×",
    "div": "÷", "pm": "±", "mp": "∓", "leq": "≤", "geq": "≥", "neq": "≠",
    "approx": "≈", "infty": "∞", "to": "→", "leftarrow": "←",
    "leftrightarrow": "↔", "ldots": "…", "cdots": "⋯",
}


def latex_math_to_plain(text: Any) -> str:
    """Project common LaTeX math commands back to comparable Unicode text."""
    raw = str(text or "")
    raw = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}", " ", raw)

    def _command(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in _LATEX_MATH_COMMANDS:
            return _LATEX_MATH_COMMANDS[name]
        return ""

    raw = re.sub(r"\\([A-Za-z]+)", _command, raw)
    raw = re.sub(r"\\([%&{}_#$])", r"\1", raw)
    return raw.replace("\\", " ")


def math_coverage_key(text: Any) -> str:
    """Coverage key tolerant of LaTeX math vs equivalent Unicode notation."""
    return coverage_key(latex_math_to_plain(text))


def coverage_key(text: Any) -> str:
    """Casefolded alphanumeric projection used for PDF text coverage checks.

    Strips whitespace, punctuation and hyphenation so line-wrapped LaTeX output
    can be compared with source object text deterministically.
    """
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    normalized = normalized.replace("∑", "σ").replace("∆", "δ").replace("∏", "π")
    return "".join(ch for ch in normalized if ch.isalnum())


__all__ = [
    "FORBIDDEN_MARKDOWN_MARKERS",
    "HEADING_RE",
    "TOC_LINK_RE",
    "MATH_SPAN_RE",
    "NEG_EN_RE",
    "latex_math_to_plain",
    "math_coverage_key",
    "broken_toc_anchors",
    "NEG_HU_RE",
    "coverage_key",
    "fold_accents",
    "alnum_tokens",
    "safe_filename_stem",
    "sanitize_text",
    "slugify",
    "word_tokens",
]
