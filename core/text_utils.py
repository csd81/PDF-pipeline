"""Shared text, number, math, and chapter-pair primitives.

Shared deterministic text helpers with no phase-package dependencies.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from core.numeric_validation import numeric__canonical as canonical_number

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
DELIM_TOKENS = frozenset({"**", "*", "__", "_", "~~", "![", "[", "]"})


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

_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_MARK_RE = re.compile(r"@(\d+)@")
_GREEK_MATH: dict[str, str] = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "theta": "θ",
    "lambda": "λ",
    "mu": "μ",
    "pi": "π",
    "sigma": "σ",
    "phi": "φ",
    "omega": "ω",
    "Delta": "Δ",
    "Sigma": "Σ",
    "Omega": "Ω",
}


def fold_accents(text: Any) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", str(text or ""))
        if not unicodedata.combining(ch)
    )


def iter_markdown_lines(
    text: Any,
    *,
    keepends: bool = True,
) -> Iterator[tuple[int, str, bool]]:
    """Yield (line_idx, raw_line, in_fence) for Markdown text, tracking ```/~~~ fences."""
    fence: str | None = None
    for idx, raw in enumerate(str(text or "").splitlines(keepends=keepends)):
        line = raw.rstrip("\r\n")
        stripped = line.strip()
        if fence is not None:
            yield idx, raw, True
            if re.fullmatch(re.escape(fence[0]) + "{" + str(len(fence)) + r",}", stripped):
                fence = None
            continue
        opening = _FENCE_OPEN_RE.match(line)
        if opening:
            fence = opening.group(1)
            yield idx, raw, True
            continue
        yield idx, raw, False


def unique_json_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """json.loads object_pairs_hook that rejects duplicate keys."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def is_delim_token(tok: Any) -> bool:
    if not isinstance(tok, str):
        return False
    return (
        tok in DELIM_TOKENS or tok.startswith(("](", "[^", "!["))
    )


def markers_ok(before_tokens: Sequence[str], after_tokens: Sequence[str]) -> bool:
    if Counter(before_tokens) != Counter(after_tokens):
        return False
    before_delims = [t for t in before_tokens if is_delim_token(t)]
    after_delims = [t for t in after_tokens if is_delim_token(t)]
    return before_delims == after_delims


def markers_ok_masked(before: str, after: str, tokens: Sequence[str]) -> bool:
    try:
        before_list = [tokens[int(x)] for x in _MARK_RE.findall(before)]
        after_list = [tokens[int(x)] for x in _MARK_RE.findall(after)]
    except (ValueError, IndexError):
        return False
    return markers_ok(before_list, after_list)


def markers_sequence_ok(
    before: str,
    after: str,
    tokens: Sequence[str] | None = None,
) -> bool:
    """Require identical @n@ placeholder order and optionally valid token indices."""
    before_marks = _MARK_RE.findall(before)
    if before_marks != _MARK_RE.findall(after):
        return False
    return not (tokens is not None and any(int(mark) >= len(tokens) for mark in before_marks))


def norm_whitespace(
    text: Any,
    *,
    form: str = "NFC",
    casefold: bool = False,
    collapse: bool = True,
) -> str:
    """Apply Unicode normalization and collapse whitespace to single spaces."""
    value = unicodedata.normalize(form, str(text or ""))
    value = " ".join(value.split()) if collapse else value.strip()
    return value.casefold() if casefold else value


def _math_plain(raw: str, keep_simple: bool = False) -> str:
    tex = str(raw or "")
    if not keep_simple and not re.search(r"[_^\\]", tex):
        return " "
    if tex.startswith("$$") and tex.endswith("$$"):
        tex = tex[2:-2]
    elif tex.startswith("$") and tex.endswith("$"):
        tex = tex[1:-1]
    elif tex.startswith(r"\[") and tex.endswith(r"\]") or tex.startswith(r"\(") and tex.endswith(r"\)"):
        tex = tex[2:-2]
    tex = re.sub(r"\\(?:to|rightarrow|leftarrow|leftrightarrow|cdot|times|quad|qquad)\b", " ", tex)
    for name, ch in _GREEK_MATH.items():
        tex = re.sub(r"\\" + name + r"\b", ch, tex)
    tex = re.sub(r"\\(?:mathbb|mathrm|mathcal|mathbf|text|operatorname|mbox)\b", "", tex)
    tex = re.sub(
        r"\\(log|ln|lg|exp|sin|cos|tan|cot|sec|csc|sinh|cosh|tanh|"
        r"arcsin|arccos|arctan|lim|max|min|sup|inf|det|dim|gcd|lcm|"
        r"arg|deg|mod|tr|diag|rank|sign|sgn)\b",
        r" \1 ",
        tex,
    )
    tex = re.sub(r"\\[A-Za-z]+", " ", tex)
    tex = re.sub(r"[{}$\\]", " ", tex)
    tex = re.sub(r"_", " ", tex)
    tex = re.sub(r"\^", "", tex)
    return " " + tex + " "


def _inline_code_plain(match: re.Match[str]) -> str:
    body = match.group(1)
    if re.search(r"[_0-9/-]|https?://|www\.", body, re.IGNORECASE):
        return " " + body + " "
    return " "


def strip_markdown(
    text: Any,
    *,
    mode: str = "plain",
    keep_simple_math: bool = False,
) -> str:
    raw = str(text or "")
    if mode == "integrity":
        raw = raw.translate(str.maketrans("", "", "´¨ˇ˘"))
        raw = raw.replace("˜", "~")
        raw = raw.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉", "01234567890123456789"))
        raw = re.sub(r"[ᴬ-ᶿ]", "", raw)
        raw = re.sub(r"\xad[ \t]*\r?\n[ \t]*", "", raw)
        s = unicodedata.normalize("NFKC", raw).replace("\xad", "")
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        s = re.sub(r"`([^`\n]*)`", _inline_code_plain, s)
        s = MATH_SPAN_RE.sub(lambda m: _math_plain(m.group(0), keep_simple=keep_simple_math), s)
        s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
        s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
        s = re.sub(r"<[^>]{1,80}>", " ", s)
        s = re.sub(r"\\[A-Za-z]+", " ", s)
        s = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)", "", s)
        s = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", "", s)
        s = re.sub(r"(?<=\d)-(?=[^\W\d_])", "", s)
        s = re.sub(r"(?<=[^\W\d_])-(?=\d)", "", s)
        return s
    if mode != "plain":
        raise ValueError(f"unknown strip_markdown mode: {mode!r}")

    s = re.sub(r"(?ms)\A---[ \t]*\r?\n.*?\r?\n(?:---|\.\.\.)[ \t]*\r?\n", " ", raw)
    s = re.sub(r"(?ms)^(?:```|~~~).*?^(?:```|~~~)[ \t]*$", " ", s)
    s = re.sub(r"`[^`\n]*`", " ", s)
    s = MATH_SPAN_RE.sub(" ", s)
    s = re.sub(r"!\[[^\]\n]*\]\([^)\n]*\)", " ", s)
    s = re.sub(r"\[([^\]\n]+)\]\([^)\n]*\)", r"\1", s)
    s = re.sub(r"(?<!\*)\*\*([^*\n]+?)\*\*(?!\*)", r"\1", s)
    s = re.sub(r"(?<!\w)__([^_\n]+?)__(?!\w)", r"\1", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"\1", s)
    s = re.sub(r"(?<!\w)_([^_\n]+?)_(?!\w)", r"\1", s)
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.DOTALL)
    s = re.sub(r"https?://\S+|www\.\S+", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>\n]+>", " ", s)
    s = re.sub(r"&(?:[A-Za-z][A-Za-z0-9]*|#\d+|#x[0-9A-Fa-f]+);", " ", s)
    s = re.sub(r":[a-z]+:`[^`\n]+`", " ", s)
    s = re.sub(r"\[\^[^\]]+\](?::)?", " ", s)
    s = re.sub(r"\[[0-9,\s\-–]+\]", " ", s)
    s = re.sub(r"@[A-Za-z0-9_.:-]+", " ", s)
    s = re.sub(r"\{[^}\n]*\}", " ", s)
    s = re.sub(r"[*_~#>|]+", " ", s)
    return " ".join(s.split())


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


def token_overlap_ratio(source: Any, target: Any, *, min_length: int = 2) -> float:
    """Fraction of source tokens present in target (0.0 when source has no tokens)."""
    src_tokens = alnum_tokens(source, min_length=min_length)
    if not src_tokens:
        return 0.0
    return len(src_tokens & alnum_tokens(target, min_length=min_length)) / len(src_tokens)


def word_tokens(
    text: Any,
    *,
    min_length: int = 2,
    markdown: bool = False,
    include_numbers: bool = False,
    alphanumeric: bool = False,
    casefold: bool = True,
    normalize: str | None = None,
    exclude: Iterable[str] | None = None,
) -> list[str]:
    """Extract lowercase word tokens; optionally strip Markdown and keep numbers."""
    raw = str(text or "")
    if markdown:
        raw = strip_markdown(raw, mode="plain")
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


def fuzzy_coverage_contains(key: str, text: str, min_coverage: float = 0.95) -> bool:
    """Return True when key is contained exactly or with high local sequence coverage."""
    if not key:
        return True
    if key in text:
        return True
    import difflib
    matcher = difflib.SequenceMatcher(None, key, text, autojunk=False)
    anchor = matcher.find_longest_match(0, len(key), 0, len(text))
    if anchor.size < max(4, min(8, int(len(key) * 0.5))):
        return False
    margin = max(200, len(key) // 2)
    start = max(0, anchor.b - anchor.a - margin)
    end = min(len(text), anchor.b + (len(key) - anchor.a) + margin)
    window = text[start:end]
    local = difflib.SequenceMatcher(None, key, window, autojunk=False)
    blocks = [block for block in local.get_matching_blocks() if block.size]
    return sum(block.size for block in blocks) / len(key) >= min_coverage


__all__ = [
    "DELIM_TOKENS",
    "FORBIDDEN_MARKDOWN_MARKERS",
    "HEADING_RE",
    "TOC_LINK_RE",
    "MATH_SPAN_RE",
    "NEG_EN_RE",
    "latex_math_to_plain",
    "math_coverage_key",
    "broken_toc_anchors",
    "NEG_HU_RE",
    "canonical_number",
    "coverage_key",
    "fold_accents",
    "fuzzy_coverage_contains",
    "is_delim_token",
    "token_overlap_ratio",
    "iter_markdown_lines",
    "markers_ok",
    "markers_ok_masked",
    "alnum_tokens",
    "safe_filename_stem",
    "sanitize_text",
    "slugify",
    "markers_sequence_ok",
    "norm_whitespace",
    "strip_markdown",
    "unique_json_object",
    "word_tokens",
]
