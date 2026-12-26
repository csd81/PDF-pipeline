"""Deterministic LaTeX mathematics validation for EN -> HU translation QA.

Two complementary layers are applied to every mathematical expression:

* L1 raw protected TeX comparison (whitespace-normalized, with optional
  masking of explicitly translatable prose inside ``\\text{...}`` macros).
* L2 ordered normalized math-token comparison, which preserves operators,
  exponents, subscripts, grouping, matrix dimensions, invariant labels and
  token multiplicity.  This layer is mandatory and fully standard-library.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pylatexenc.latexwalker import (
    LatexCharsNode,
    LatexCommentNode,
    LatexEnvironmentNode,
    LatexGroupNode,
    LatexMacroNode,
    LatexSpecialsNode,
    LatexWalker,
    LatexWalkerParseError,
)

from quality.checks import Category, Detector, QualityIssue, Severity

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
_ATOM_RE = re.compile(
    r"(?P<number>\d+(?:\.\d+)?)"
    r"|(?P<var>[A-Za-z])"
    r"|(?P<op>[+\-=<>*^_/{}()\[\]&|,;:!])"
)


@dataclass(frozen=True, slots=True)
class MathSpan:
    """Extracted mathematical expression with its half-open [start, end) offsets."""

    raw: str
    inner: str
    char_span: tuple[int, int]
    kind: str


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


def _walk_nodes(tex: str) -> list[object]:
    nodes, _, _ = LatexWalker(tex, tolerant_parsing=True).get_latex_nodes()
    return list(nodes or [])


def _first_group_arg(node: LatexMacroNode) -> LatexGroupNode | None:
    if node.nodeargd is None:
        return None
    for arg in node.nodeargd.argnlist or ():
        if isinstance(arg, LatexGroupNode):
            return arg
    return None


def _node_args(node: LatexMacroNode | LatexEnvironmentNode) -> list[object]:
    if node.nodeargd is None:
        return []
    return [arg for arg in (node.nodeargd.argnlist or ()) if arg is not None]


def _group_delimiters(node: LatexGroupNode) -> tuple[str, str]:
    return ("[", "]") if node.latex_verbatim().startswith("[") else ("{", "}")


def _contains_translatable(nodes: Sequence[object]) -> bool:
    for node in nodes:
        if isinstance(node, LatexMacroNode):
            if f"\\{node.macroname}" in _TRANSLATABLE_TEXT_MACROS or _contains_translatable(_node_args(node)):
                return True
        elif isinstance(node, LatexEnvironmentNode):
            if _contains_translatable(_node_args(node)) or _contains_translatable(node.nodelist or ()):
                return True
        elif isinstance(node, LatexGroupNode) and _contains_translatable(node.nodelist or ()):
            return True
    return False


def _render_macro_raw(node: LatexMacroNode, *, allow_translatable: bool) -> str:
    macro = f"\\{node.macroname}"
    if allow_translatable and macro in _TRANSLATABLE_TEXT_MACROS and _first_group_arg(node) is not None:
        return f"{macro}{{<TEXT>}}"
    args = _node_args(node)
    if allow_translatable and _contains_translatable(args):
        return macro + _render_raw_nodes(args, allow_translatable=True)
    return node.latex_verbatim()


def _render_raw_nodes(nodes: Sequence[object], *, allow_translatable: bool) -> str:
    out: list[str] = []
    for node in nodes:
        if isinstance(node, LatexMacroNode):
            out.append(_render_macro_raw(node, allow_translatable=allow_translatable))
        elif isinstance(node, LatexEnvironmentNode):
            args = _render_raw_nodes(_node_args(node), allow_translatable=allow_translatable)
            inner = _render_raw_nodes(node.nodelist or (), allow_translatable=allow_translatable)
            out.append(f"\\begin{{{node.environmentname}}}{args}{inner}\\end{{{node.environmentname}}}")
        elif isinstance(node, LatexGroupNode):
            open_delim, close_delim = _group_delimiters(node)
            inner = _render_raw_nodes(node.nodelist or (), allow_translatable=allow_translatable)
            out.append(f"{open_delim}{inner}{close_delim}")
        else:
            out.append(node.latex_verbatim())
    return "".join(out)


def _normalize_raw_tex(tex: str, *, allow_translatable_text_macros: bool) -> str:
    """Normalize cosmetic whitespace and optionally mask translatable \\text{...} prose."""
    try:
        rendered = _render_raw_nodes(_walk_nodes(tex), allow_translatable=allow_translatable_text_macros)
    except LatexWalkerParseError:
        rendered = tex
    return " ".join(rendered.split())


def _emit_chars(raw: str, tokens: list[str]) -> None:
    for part in raw.split():
        pos = 0
        while pos < len(part):
            match = _ATOM_RE.match(part, pos)
            if match is not None:
                tokens.append(match.group(0))
                pos = match.end()
            else:
                tokens.append(part[pos])
                pos += 1


def _emit_macro_group(
    macro: str, group: LatexGroupNode | None, tokens: list[str], *, allow_translatable: bool,
) -> bool:
    if group is None:
        return False
    if allow_translatable and macro in _TRANSLATABLE_TEXT_MACROS:
        tokens.append(f"{macro}{{<TEXT>}}")
        return True
    if macro in _INVARIANT_ID_MACROS:
        inner = "".join(child.latex_verbatim() for child in (group.nodelist or ())).strip()
        tokens.append(f"{macro}{{{inner}}}")
        return True
    return False


def _emit_macro_tokens(
    node: LatexMacroNode, nodes: Sequence[object], index: int,
    tokens: list[str], *, allow_translatable: bool,
) -> int:
    macro = f"\\{node.macroname}"
    if macro in _COSMETIC_SPACING_MACROS:
        return index
    group = _first_group_arg(node)
    needs_group = macro in _INVARIANT_ID_MACROS or (
        allow_translatable and macro in _TRANSLATABLE_TEXT_MACROS
    )
    if group is None and needs_group and index < len(nodes) and isinstance(nodes[index], LatexGroupNode):
        group = nodes[index]
        index += 1
    if _emit_macro_group(macro, group, tokens, allow_translatable=allow_translatable):
        return index
    tokens.append(macro)
    _emit_node_tokens(_node_args(node), tokens, allow_translatable=allow_translatable)
    return index


def _emit_node_tokens(
    nodes: Sequence[object], tokens: list[str], *, allow_translatable: bool,
) -> None:
    index = 0
    while index < len(nodes):
        node = nodes[index]
        index += 1
        if isinstance(node, LatexCommentNode):
            continue
        if isinstance(node, LatexCharsNode):
            _emit_chars(node.chars, tokens)
        elif isinstance(node, LatexSpecialsNode):
            _emit_chars(node.specials_chars, tokens)
        elif isinstance(node, LatexGroupNode):
            open_delim, close_delim = _group_delimiters(node)
            tokens.append(open_delim)
            _emit_node_tokens(node.nodelist or (), tokens, allow_translatable=allow_translatable)
            tokens.append(close_delim)
        elif isinstance(node, LatexEnvironmentNode):
            tokens.append(f"\\begin{{{node.environmentname}}}")
            _emit_node_tokens(_node_args(node), tokens, allow_translatable=allow_translatable)
            _emit_node_tokens(node.nodelist or (), tokens, allow_translatable=allow_translatable)
            tokens.append(f"\\end{{{node.environmentname}}}")
        elif isinstance(node, LatexMacroNode):
            index = _emit_macro_tokens(node, nodes, index, tokens, allow_translatable=allow_translatable)


def tokenize_math(
    tex: str, *, allow_translatable_text_macros: bool = True
) -> tuple[str, ...]:
    """Produce an ordered, normalized token sequence via LatexWalker AST traversal."""
    tokens: list[str] = []
    try:
        _emit_node_tokens(_walk_nodes(tex), tokens, allow_translatable=allow_translatable_text_macros)
    except LatexWalkerParseError:
        _emit_chars(tex, tokens)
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
    """Two-layer mathematical validator: L1 raw TeX and L2 ordered tokens."""

    def __init__(
        self,
        *,
        allow_translatable_text_macros: bool = True,
    ) -> None:
        self._allow_text = allow_translatable_text_macros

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
            issues.append(
                QualityIssue(
                    segment_id=segment_id,
                    category=Category.MATHEMATICS,
                    subtype=subtype,
                    severity=Severity.CRITICAL,
                    detector=Detector.DETERMINISTIC_RULE,
                    source_span=src.raw,
                    target_span=tgt.raw,
                    source_char_span=src.char_span,
                    target_char_span=tgt.char_span,
                    explanation=f"[expr #{idx + 1}] {explanation}",
                    suggested_fix=src.raw,
                    confidence=1.0,
                    rule_id="MATH_L2_TOKEN_MISMATCH",
                    document_revision=document_revision,
                    is_hard_gate=True,
                    is_repairable=True,
                )
            )
        return tuple(issues)
