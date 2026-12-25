"""Deterministic LaTeX mathematics validation for EN -> HU translation QA.

Three complementary layers are applied to every mathematical expression:

* L1 raw protected TeX comparison (whitespace-normalized, with optional
  masking of explicitly translatable prose inside ``\\text{...}`` macros).
* L2 ordered normalized math-token comparison, which preserves operators,
  exponents, subscripts, grouping, matrix dimensions, invariant labels and
  token multiplicity.  This layer is mandatory and fully standard-library.
* L3 best-effort AST equivalence via an injectable :class:`AstComparator`
  (defaults to a guarded ``sympy`` / ``latex2sympy2`` backend).  L3 may
  downgrade an L2 failure to a major issue for an algebraically equivalent
  rewrite, but it never suppresses an L2 failure.
"""

from __future__ import annotations

import functools

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from quality.models import Category, Detector, QualityIssue, Severity

# Matches display/inline LaTeX math and common numbered/unnumbered math environments.
_MATH_BLOCK_RE = re.compile(
    r"(?P<env>\\begin\{(?P<env_name>equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}"
    r".*?\\end\{(?P=env_name)\})"
    r"|(?P<ddollar>\$\$.*?\$\$)"
    r"|(?P<bracket>\\\[.*?\\\])"
    r"|(?P<paren>\\\(.*?\\\))"
    r"|(?P<dollar>(?<!\\)\$(?!\$)(?:\\.|[^$\\])+?(?<!\\)\$)",
    re.DOTALL,
)

# Spacing-only LaTeX macros that do not alter mathematical meaning.
_COSMETIC_SPACING_MACROS = frozenset(
    {r"\,", r"\;", r"\:", r"\!", r"\ ", r"\quad", r"\qquad", r"\thinspace", r"\enspace"}
)

# Macros whose brace argument contains natural-language prose allowed to be translated.
_TRANSLATABLE_TEXT_MACROS = frozenset(
    {r"\text", r"\textrm", r"\textbf", r"\textit", r"\mbox"}
)
_TRANSLATABLE_TEXT_MACROS_ORDERED = tuple(
    sorted(_TRANSLATABLE_TEXT_MACROS, key=len, reverse=True)
)

# Macros whose brace argument is an invariant identifier (must never be translated).
_INVARIANT_ID_MACROS = frozenset({r"\label", r"\ref", r"\eqref", r"\tag"})
_MATRIX_ENVS = frozenset(
    {
        "matrix",
        "pmatrix",
        "bmatrix",
        "Bmatrix",
        "vmatrix",
        "Vmatrix",
        "smallmatrix",
        "array",
    }
)
_OPERATORS = frozenset(
    {
        "+",
        "-",
        "=",
        "<",
        ">",
        "*",
        "/",
        "!",
        "|",
        r"\neq",
        r"\ne",
        r"\leq",
        r"\le",
        r"\geq",
        r"\ge",
        r"\approx",
        r"\equiv",
        r"\sim",
        r"\propto",
        r"\pm",
        r"\mp",
        r"\times",
        r"\cdot",
        r"\div",
        r"\in",
        r"\notin",
        r"\subset",
        r"\subseteq",
        r"\supset",
        r"\supseteq",
        r"\cup",
        r"\cap",
        r"\land",
        r"\lor",
        r"\neg",
        r"\implies",
        r"\iff",
        r"\to",
        r"\rightarrow",
        r"\leftarrow",
        r"\leftrightarrow",
    }
)
_TOKEN_RE = re.compile(
    r"(?P<comment>%[^\n]*)"
    r"|(?P<newline>\\\\)"
    r"|(?P<macro>\\[A-Za-z]+|\\.)"
    r"|(?P<number>\d+(?:\.\d+)?)"
    r"|(?P<var>[A-Za-z])"
    r"|(?P<op>[+\-=<>*^_/{}()\[\]&|,;:!])"
    r"|(?P<ws>\s+)"
)


@dataclass(frozen=True, slots=True)
class MathSpan:
    """Extracted mathematical expression with its half-open [start, end) offsets."""

    raw: str
    inner: str
    char_span: tuple[int, int]
    kind: str


class AstComparator(Protocol):
    """Injectable L3 symbolic equivalence backend."""

    def are_equivalent(self, source_tex: str, target_tex: str) -> bool | None:
        """Return True if equivalent, False if non-equivalent, None if unparsable."""
        ...


@functools.lru_cache(maxsize=1)
def _sympy_backend() -> tuple[Any, Any] | None:
    """Load optional symbolic backend once; skip sympy import when parser is absent."""
    import importlib.util
    if importlib.util.find_spec("sympy") is None or importlib.util.find_spec("latex2sympy2") is None:
        return None
    try:
        import sympy  # type: ignore[import-not-found]
        from latex2sympy2 import latex2sympy  # type: ignore[import-not-found]
    except ImportError:
        return None
    return sympy, latex2sympy


class SymPyAstComparator:
    """Best-effort L3 comparator backed by latex2sympy2 and sympy if installed."""

    def __init__(self) -> None:
        backend = _sympy_backend()
        self._sympy, self._parse = backend if backend is not None else (None, None)

    @property
    def available(self) -> bool:
        return self._sympy is not None and self._parse is not None

    def are_equivalent(self, source_tex: str, target_tex: str) -> bool | None:
        if not self.available:
            return None
        try:
            lhs = self._parse(source_tex)
            rhs = self._parse(target_tex)
            if isinstance(lhs, list) or isinstance(rhs, list):
                return None
            diff = self._sympy.simplify(lhs - rhs)
            return bool(diff == 0)
        except Exception:  # noqa: BLE001 - best-effort L3; unparsable input falls back to L2
            return None


def extract_math_spans(text: str) -> tuple[MathSpan, ...]:
    """Extract all LaTeX math expressions in document order."""
    spans: list[MathSpan] = []
    for match in _MATH_BLOCK_RE.finditer(text):
        raw = match.group(0)
        if match.group("env"):
            kind = match.group("env_name")
            inner = raw
        elif match.group("ddollar"):
            kind = "display_dollar"
            inner = raw[2:-2]
        elif match.group("bracket"):
            kind = "display_bracket"
            inner = raw[2:-2]
        elif match.group("paren"):
            kind = "inline_paren"
            inner = raw[2:-2]
        else:
            kind = "inline_dollar"
            inner = raw[1:-1]
        spans.append(
            MathSpan(
                raw=raw, inner=inner, char_span=(match.start(), match.end()), kind=kind
            )
        )
    return tuple(spans)



def mask_math_spans(text: str) -> str:
    """Replace math spans with spaces of equal length to preserve character offsets."""
    spans = extract_math_spans(text)
    if not spans:
        return text
    chars = list(text)
    for span in spans:
        for index in range(span.char_span[0], span.char_span[1]):
            chars[index] = " "
    return "".join(chars)


def _extract_brace_group(text: str, pos: int) -> tuple[str, int] | None:
    """Extract a balanced {...} group starting at pos, returning (content, next_pos)."""
    if pos >= len(text) or text[pos] != "{":
        return None
    depth = 0
    start = pos + 1
    i = pos
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return None


def _match_translatable_macro(tex: str, pos: int) -> str | None:
    """Return the translatable macro starting at pos, respecting macro-name bounds."""
    for macro in _TRANSLATABLE_TEXT_MACROS_ORDERED:
        if not tex.startswith(macro, pos):
            continue
        end = pos + len(macro)
        if end == len(tex) or not tex[end].isalpha():
            return macro
    return None


def _normalize_raw_tex(tex: str, *, allow_translatable_text_macros: bool) -> str:
    """Normalize cosmetic whitespace and optionally mask translatable \\text{...} prose."""
    out: list[str] = []
    i = 0
    n = len(tex)
    while i < n:
        if allow_translatable_text_macros and tex[i] == "\\":
            matched = _match_translatable_macro(tex, i)
            if matched is not None:
                j = i + len(matched)
                while j < n and tex[j].isspace():
                    j += 1
                group = _extract_brace_group(tex, j)
                if group is not None:
                    _, next_pos = group
                    out.append(f"{matched}{{<TEXT>}}")
                    i = next_pos
                    continue
        if tex[i].isspace():
            if out and not out[-1].endswith(" "):
                out.append(" ")
            i += 1
            continue
        out.append(tex[i])
        i += 1
    return "".join(out).strip()


def tokenize_math(
    tex: str, *, allow_translatable_text_macros: bool = True
) -> tuple[str, ...]:
    """Produce an ordered, normalized token sequence preserving structure and multiplicity."""
    tokens: list[str] = []
    pos = 0
    n = len(tex)
    while pos < n:
        match = _TOKEN_RE.match(tex, pos)
        if match is None:
            tokens.append(tex[pos])
            pos += 1
            continue
        pos = match.end()
        if match.group("ws") or match.group("comment"):
            continue
        macro = match.group("macro")
        if macro is not None:
            if macro in _COSMETIC_SPACING_MACROS:
                continue
            if allow_translatable_text_macros and macro in _TRANSLATABLE_TEXT_MACROS:
                while pos < n and tex[pos].isspace():
                    pos += 1
                group = _extract_brace_group(tex, pos)
                if group is not None:
                    _, pos = group
                    tokens.append(f"{macro}{{<TEXT>}}")
                    continue
            if macro in _INVARIANT_ID_MACROS or macro in (r"\begin", r"\end"):
                while pos < n and tex[pos].isspace():
                    pos += 1
                group = _extract_brace_group(tex, pos)
                if group is not None:
                    content, pos = group
                    tokens.append(f"{macro}{{{content.strip()}}}")
                    continue
            tokens.append(macro)
            continue
        tokens.append(match.group(0))
    return tuple(tokens)


def _extract_invariant_ids(tokens: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        t for t in tokens if any(t.startswith(f"{m}{{") for m in _INVARIANT_ID_MACROS)
    )


def _extract_matrix_shapes(
    tokens: Sequence[str],
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Return (env_name, (cols_per_row, ...)) for every matrix environment in order."""
    shapes: list[tuple[str, tuple[int, ...]]] = []
    stack: list[tuple[str, list[int]]] = []
    for tok in tokens:
        if tok.startswith(r"\begin{") and tok.endswith("}"):
            env = tok[7:-1]
            if env in _MATRIX_ENVS:
                stack.append((env, [1]))
        elif tok.startswith(r"\end{") and tok.endswith("}"):
            env = tok[5:-1]
            if stack and stack[-1][0] == env:
                finished_env, rows = stack.pop()
                shapes.append((finished_env, tuple(rows)))
        elif stack:
            if tok == "&":
                stack[-1][1][-1] += 1
            elif tok == r"\\":
                stack[-1][1].append(1)
    return tuple(shapes)


def _classify_token_mismatch(
    src_tokens: Sequence[str], tgt_tokens: Sequence[str]
) -> tuple[str, str]:
    """Classify the primary mathematical defect for clear MQM reporting."""
    if _extract_invariant_ids(src_tokens) != _extract_invariant_ids(tgt_tokens):
        return "broken_equation_reference", "Equation label, tag, or reference changed."
    if _extract_matrix_shapes(src_tokens) != _extract_matrix_shapes(tgt_tokens):
        return "matrix_dimension_mismatch", "Matrix row or column dimensions changed."
    if src_tokens.count("^") != tgt_tokens.count("^"):
        return (
            "missing_exponent",
            "Exponent structure differs between source and target.",
        )
    if src_tokens.count("_") != tgt_tokens.count("_"):
        return (
            "subscript_mismatch",
            "Subscript structure differs between source and target.",
        )
    src_ops = [t for t in src_tokens if t in _OPERATORS]
    tgt_ops = [t for t in tgt_tokens if t in _OPERATORS]
    if src_ops != tgt_ops:
        return (
            "changed_operator",
            f"Mathematical operators changed ({src_ops} -> {tgt_ops}).",
        )
    src_nums = [t for t in src_tokens if t[0].isdigit()]
    tgt_nums = [t for t in tgt_tokens if t[0].isdigit()]
    if src_nums != tgt_nums:
        return (
            "numeric_constant_mismatch",
            f"Numeric constants changed ({src_nums} -> {tgt_nums}).",
        )
    if sorted(src_tokens) == sorted(tgt_tokens) and tuple(src_tokens) != tuple(
        tgt_tokens
    ):
        return (
            "token_order_changed",
            "Mathematical token order changed (e.g., non-commutative swap).",
        )
    return (
        "variable_or_structure_mismatch",
        "Ordered mathematical token sequence does not match source.",
    )


class MathValidator:
    """Three-layer mathematical validator: L1 raw TeX, L2 ordered tokens, L3 best-effort AST."""

    def __init__(
        self,
        *,
        allow_translatable_text_macros: bool = True,
        ast_comparator: AstComparator | None = None,
    ) -> None:
        self._allow_text = allow_translatable_text_macros
        self._ast = (
            ast_comparator if ast_comparator is not None else SymPyAstComparator()
        )

    def validate_segment(
        self,
        segment_id: str,
        source_text: str,
        target_text: str,
        *,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]:
        src_spans = extract_math_spans(source_text)
        tgt_spans = extract_math_spans(target_text)
        issues: list[QualityIssue] = []
        if len(src_spans) != len(tgt_spans):
            issues.append(
                QualityIssue(
                    segment_id=segment_id,
                    category=Category.MATHEMATICS,
                    subtype="math_count_mismatch",
                    severity=Severity.CRITICAL,
                    detector=Detector.DETERMINISTIC_RULE,
                    source_span=source_text,
                    target_span=target_text,
                    explanation=(
                        f"Source contains {len(src_spans)} math expression(s), "
                        f"but target contains {len(tgt_spans)}."
                    ),
                    rule_id="MATH_L1_COUNT",
                    document_revision=document_revision,
                    is_hard_gate=True,
                    is_repairable=True,
                )
            )
            return tuple(issues)
        for idx, (src, tgt) in enumerate(zip(src_spans, tgt_spans)):
            # L1: Raw protected mathematical content (fast path)
            src_norm = _normalize_raw_tex(
                src.inner, allow_translatable_text_macros=self._allow_text
            )
            tgt_norm = _normalize_raw_tex(
                tgt.inner, allow_translatable_text_macros=self._allow_text
            )
            if src_norm == tgt_norm:
                continue
            # L2: Ordered normalized mathematical tokens (mandatory)
            src_tokens = tokenize_math(
                src.inner, allow_translatable_text_macros=self._allow_text
            )
            tgt_tokens = tokenize_math(
                tgt.inner, allow_translatable_text_macros=self._allow_text
            )
            if src_tokens == tgt_tokens:
                continue
            subtype, explanation = _classify_token_mismatch(src_tokens, tgt_tokens)
            # L3: Best-effort AST equivalence check (never suppresses an L2 hard failure,
            # but distinguishes algebraically equivalent rewrites from true math errors).
            try:
                ast_equiv = self._ast.are_equivalent(src.inner, tgt.inner)
            except Exception:  # noqa: BLE001 - failing L3 must never suppress L2
                ast_equiv = None
            if ast_equiv is True:
                severity = Severity.MAJOR
                rule_id = "MATH_L3_EQUIVALENT_REWRITE"
                explanation = (
                    f"{explanation} SymPy AST indicates algebraic equivalence, "
                    "but textbook notation should preserve the original expression."
                )
            else:
                severity = Severity.CRITICAL
                rule_id = "MATH_L2_TOKEN_MISMATCH"
                if ast_equiv is False:
                    explanation = (
                        f"{explanation} Confirmed non-equivalent by AST comparison."
                    )
            issues.append(
                QualityIssue(
                    segment_id=segment_id,
                    category=Category.MATHEMATICS,
                    subtype=subtype,
                    severity=severity,
                    detector=Detector.DETERMINISTIC_RULE,
                    source_span=src.raw,
                    target_span=tgt.raw,
                    source_char_span=src.char_span,
                    target_char_span=tgt.char_span,
                    explanation=f"[expr #{idx + 1}] {explanation}",
                    suggested_fix=src.raw,
                    confidence=1.0,
                    rule_id=rule_id,
                    document_revision=document_revision,
                    is_hard_gate=True,
                    is_repairable=True,
                )
            )
        return tuple(issues)
