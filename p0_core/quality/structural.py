"""Deterministic structural validation for EN -> HU translated segments.

Covers:

* document-level segment ID coverage (missing, empty, duplicate, unexpected),
* protected placeholders, citations and LaTeX cross-references,
* prose figure/table/equation/section cross-reference preservation,
* prose number and unit preservation with EN/HU locale normalization,
* math masking so mathematical differences are left to ``math_validation``.

All checks are deterministic and standard-library only.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from p0_core.numeric_validation import reconcile_numeric_deltas
from p0_core.quality.math_validation import mask_math_spans
from p0_core.quality.models import Category, Detector, QualityIssue, Severity

# Protected placeholders: {{var}}, {0}, [[IMG_1]], <PH_1>, __TOKEN__
_PLACEHOLDER_RE = re.compile(
    r"\{\{[^{}]+\}\}"
    r"|\{\d+\}"
    r"|\[\[[A-Z0-9_:\-]+\]\]"
    r"|__[A-Z0-9_]+__"
    r"|<[A-Z][A-Z0-9_]*>"
)

# LaTeX citations and bracketed numeric citations: \cite{a,b}, \citep{...}, [1], [12, 14]
_LATEX_CITE_RE = re.compile(r"\\cite[a-z*]*\{([^}]+)\}")
_BRACKET_CITE_RE = re.compile(r"\[(\d+(?:\s*[,–\-]\s*\d+)*)\]")

# LaTeX cross-references: \ref{fig:1}, \eqref{eq:loss}, \autoref{sec:2}, \cref{...}
_LATEX_REF_RE = re.compile(r"\\(?:eq|auto|c|C|name|page)?ref\{([^}]+)\}")

# Prose cross-references (English and Hungarian), including plural/list forms
_REF_ID = r"[A-Z]?\d+(?:\.\d+)*(?:\.?[a-z])?"
_REF_LIST_SEP = r"(?:,|and|&|or|és|vagy|illetve|–|—|-)(?:\s+(?:a|az|the))?"
_HU_ORDINAL_SUFFIX = r"(?:-[a-záéíóöőúüű]{1,4})?"
_REF_ITEM = rf"\(?{_REF_ID}\)?\.?{_HU_ORDINAL_SUFFIX}"
_REF_IDS = (
    rf"{_REF_ITEM}"
    rf"(?:\s*{_REF_LIST_SEP}\s*{_REF_ITEM})*"
)
_EN_PROSE_REF_RE = re.compile(
    r"\b(?P<kind>Figures?|Figs?\.?|Tables?|Tabs?\.?|Equations?|Eqs?\.?|Sections?|"
    r"Secs?\.?|Chapters?|Chs?\.?|Appendix|Appendices|Algorithms?|Theorems?|Lemmas?)"
    rf"\s*(?P<ids>{_REF_IDS})",
    re.IGNORECASE,
)
_EN_PRE_REF_RE = re.compile(
    rf"(?<!\w)(?P<ids>{_REF_IDS})[ \t]+(?P<kind>Figures?|Figs?\.?|Tables?|Tabs?\.?|Equations?|Eqs?\.?|Sections?|"
    r"Secs?\.?|Chapters?|Chs?\.?|Appendix|Appendices|Algorithms?|Theorems?|Lemmas?)\b",
    re.IGNORECASE,
)
_HU_KIND = r"(?:ábr\w*|táblázat\w*|egyenlet\w*|szakasz\w*|fejezet\w*|függelék\w*|algoritmus\w*|tétel\w*|lemma\w*)"
_HU_PROSE_REF_RE = re.compile(
    rf"(?:(?P<ids_pre>{_REF_IDS})\s+(?P<kind_post>{_HU_KIND})\b"
    rf"|\b(?P<kind_pre>{_HU_KIND})\s*\(?(?P<id_post>{_REF_ID})\)?\.?{_HU_ORDINAL_SUFFIX})",
    re.IGNORECASE,
)
_REF_KIND_PREFIXES: tuple[tuple[str, str], ...] = (
    ("ábr", "figure"),
    ("táblázat", "table"),
    ("egyenlet", "equation"),
    ("szakasz", "section"),
    ("fejezet", "chapter"),
    ("függelék", "appendix"),
    ("algoritmus", "algorithm"),
    ("tétel", "theorem"),
    ("lemma", "lemma"),
    ("appendices", "appendix"),
    ("appendix", "appendix"),
    ("figure", "figure"),
    ("fig", "figure"),
    ("table", "table"),
    ("tab", "table"),
    ("equation", "equation"),
    ("eq", "equation"),
    ("section", "section"),
    ("sec", "section"),
    ("chapter", "chapter"),
    ("ch", "chapter"),
)

# Mathematical sign variants: ASCII plus/minus, Unicode minus (U+2212),
# fullwidth/small minus and fullwidth plus. En dash/em dash are range
# separators, never signs, and the lookbehind below prevents an ASCII hyphen
# after an alphanumeric (e.g. "5-10") from being captured as a negative sign.
_SIGN_CHARS = r"+\-\u2212\uff0d\ufe63\uff0b"
_SIGN_TRANSLATION = str.maketrans(
    {
        "\u2212": "-",
        "\uff0d": "-",
        "\ufe63": "-",
        "\uff0b": "+",
    }
)

# Prose numbers with optional scientific notation and common scientific units
_NUMBER_UNIT_RE = re.compile(
    r"(?<![^\W_\\])"
    rf"(?P<num>[{_SIGN_CHARS}]?\d+(?:[.,\u00a0\u202f ]\d{{3}})*"
    rf"(?:[.,]\d+)?(?:[eE][{_SIGN_CHARS}]?\d+)?)"
    r"(?:(?i:st|nd|rd|th))?"
    r"(?:\s*(?P<unit>%|°C|°F|K|nm|µm|um|mm|cm|m|km|mg|g|kg|ms|s|"
    r"Hz|kHz|MHz|GHz|KB|MB|GB|TB|FLOPs|bits?|bytes?))?"
    r"(?![^\W_])"
)

_REF_KIND_CANONICAL: dict[str, str] = {
    "figure": "figure",
    "fig.": "figure",
    "ábra": "figure",
    "ábrán": "figure",
    "ábrát": "figure",
    "table": "table",
    "tab.": "table",
    "táblázat": "table",
    "táblázatban": "table",
    "equation": "equation",
    "eq.": "equation",
    "egyenlet": "equation",
    "egyenletet": "equation",
    "section": "section",
    "sec.": "section",
    "szakasz": "section",
    "chapter": "chapter",
    "ch.": "chapter",
    "fejezet": "chapter",
    "appendix": "appendix",
    "függelék": "appendix",
    "algorithm": "algorithm",
    "algoritmus": "algorithm",
    "theorem": "theorem",
    "tétel": "theorem",
    "lemma": "lemma",
}


def _normalize_number(raw: str, *, locale: str) -> str:
    """Normalize EN/HU numeric strings into a canonical comparable form."""
    loc = str(locale or "en").strip().lower()
    cleaned = (
        raw.translate(_SIGN_TRANSLATION)
        .replace("\u00a0", "")
        .replace("\u202f", "")
        .replace(" ", "")
    )
    if loc == "hu":
        # Hungarian: '.' is thousands separator (e.g., 1.000), ',' is decimal separator (e.g., 3,14).
        if "," in cleaned and "." in cleaned:
            cleaned = cleaned.replace(".", "").replace(",", ".")
        elif "," in cleaned:
            cleaned = cleaned.replace(",", ".")
        elif re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:\.\d{3})+", cleaned):
            cleaned = cleaned.replace(".", "")
    else:
        # English: ',' is thousands separator (e.g., 1,000), '.' is decimal separator (e.g., 3.14).
        thousands_only = re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", cleaned) is not None
        if "," in cleaned and ("." in cleaned or thousands_only):
            cleaned = cleaned.replace(",", "")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return cleaned.lower()
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def _normalize_unit(unit: str | None) -> str:
    if not unit:
        return ""
    u = unit.strip()
    if u in {"bit", "bits"}:
        return "bit"
    if u in {"byte", "bytes"}:
        return "byte"
    if u in {"µm", "um"}:
        return "um"
    return u


def _extract_prose_numbers_and_units(
    text: str, *, locale: str
) -> Counter[tuple[str, str]]:
    loc = str(locale or "en").strip().lower()
    masked = mask_math_spans(text)
    # Remove protected material and references so "Figure 3.2" or "[1]" is not a quantity.
    masked = _PLACEHOLDER_RE.sub(" ", masked)
    masked = _LATEX_CITE_RE.sub(" ", masked)
    masked = _LATEX_REF_RE.sub(" ", masked)
    masked = _BRACKET_CITE_RE.sub(" ", masked)
    masked = _EN_PROSE_REF_RE.sub(" ", masked)
    masked = _EN_PRE_REF_RE.sub(" ", masked)
    masked = _HU_PROSE_REF_RE.sub(" ", masked)
    items: Counter[tuple[str, str]] = Counter()
    for match in _NUMBER_UNIT_RE.finditer(masked):
        num = _normalize_number(match.group("num"), locale=loc)
        unit = _normalize_unit(match.group("unit"))
        items[(num, unit)] += 1
    return items


def _extract_placeholders(text: str) -> Counter[str]:
    return Counter(m.group(0) for m in _PLACEHOLDER_RE.finditer(text))


def _extract_citations(text: str) -> Counter[str]:
    cites: Counter[str] = Counter()
    for match in _LATEX_CITE_RE.finditer(text):
        for key in match.group(1).split(","):
            k = key.strip()
            if k:
                cites[f"latex:{k}"] += 1
    masked = mask_math_spans(text)
    for match in _BRACKET_CITE_RE.finditer(masked):
        normalized = re.sub(r"\s+", "", match.group(1))
        cites[f"bracket:[{normalized}]"] += 1
    return cites


def _canonical_ref_kind(raw: str) -> str:
    cleaned = raw.casefold().strip().rstrip(".")
    for prefix, canonical in _REF_KIND_PREFIXES:
        if cleaned.startswith(prefix):
            return canonical
    return cleaned


def _extract_cross_refs(text: str, *, locale: str) -> Counter[tuple[str, str]]:
    loc = str(locale or "en").strip().lower()
    refs: Counter[tuple[str, str]] = Counter()
    for match in _LATEX_REF_RE.finditer(text):
        refs[("latex_ref", match.group(1).strip())] += 1
    masked = mask_math_spans(text)
    if loc == "en":
        for pattern in (_EN_PROSE_REF_RE, _EN_PRE_REF_RE):
            for match in pattern.finditer(masked):
                kind = _canonical_ref_kind(match.group("kind"))
                for ref_id in re.findall(_REF_ID, match.group("ids")):
                    refs[(kind, re.sub(r"\.([a-z])$", r"\1", ref_id))] += 1
    else:
        for match in _HU_PROSE_REF_RE.finditer(masked):
            kind_raw = match.group("kind_post") or match.group("kind_pre") or ""
            ids_raw = match.group("ids_pre") if match.group("kind_post") else match.group("id_post") or ""
            kind = _canonical_ref_kind(kind_raw)
            for ref_id in re.findall(_REF_ID, ids_raw):
                refs[(kind, re.sub(r"\.([a-z])$", r"\1", ref_id))] += 1
    return refs


def _preview(value: object, *, limit: int = 60) -> str:
    text = value if isinstance(value, str) else repr(value)
    text = text.replace("\n", "\\n")
    return text if len(text) <= limit else text[:limit] + "..."


def _segment_label(segment_id: object) -> str:
    if isinstance(segment_id, str):
        return segment_id if segment_id.strip() else "<empty-segment-id>"
    return f"<invalid-{type(segment_id).__name__}:{_preview(segment_id, limit=24)}>"


def _input_issue(
    *,
    segment_id: str,
    subtype: str,
    rule_id: str,
    explanation: str,
    document_revision: str | None,
    source_span: str = "",
    target_span: str = "",
) -> QualityIssue:
    return QualityIssue(
        segment_id=segment_id,
        category=Category.STRUCTURE,
        subtype=subtype,
        severity=Severity.CRITICAL,
        detector=Detector.DETERMINISTIC_RULE,
        source_span=source_span,
        target_span=target_span,
        explanation=explanation,
        rule_id=rule_id,
        document_revision=document_revision,
        is_hard_gate=True,
        is_repairable=False,
    )


@dataclass(frozen=True, slots=True)
class ParsedSegmentInput:
    """Validated string-only segment mapping plus malformed-input issues."""

    values: dict[str, str]
    duplicate_ids: tuple[str, ...]
    issues: tuple[QualityIssue, ...]

    @property
    def malformed(self) -> bool:
        return bool(self.issues)


def parse_segment_input(
    segments: Mapping[str, str] | Sequence[tuple[str, str]],
    *,
    role: str,
    document_revision: str | None = None,
) -> ParsedSegmentInput:
    """Validate segment mappings/sequences, failing closed on malformed input.

    Non-string or empty segment IDs and non-string segment texts are rejected
    with critical hard-gate issues instead of being silently skipped.
    """
    issues: list[QualityIssue] = []
    unique: dict[str, str] = {}
    duplicate_ids: list[str] = []
    seen_ids: set[str] = set()

    if isinstance(segments, Mapping):
        raw_items: list[tuple[object, object]] = list(segments.items())
    elif isinstance(segments, Sequence) and not isinstance(
        segments, (str, bytes, bytearray)
    ):
        raw_items = []
        for index, entry in enumerate(segments):
            if (
                not isinstance(entry, Sequence)
                or isinstance(entry, (str, bytes, bytearray))
                or len(entry) != 2
            ):
                issues.append(
                    _input_issue(
                        segment_id=f"<invalid-{role}-entry-{index}>",
                        subtype="invalid_segment_input",
                        rule_id="STRUCT_INVALID_SEGMENT_INPUT",
                        explanation=(
                            f"{role.capitalize()} segment entry {index} must be a "
                            "(segment_id, text) pair."
                        ),
                        document_revision=document_revision,
                    )
                )
                continue
            raw_items.append((entry[0], entry[1]))
    else:
        issues.append(
            _input_issue(
                segment_id=f"<invalid-{role}-input>",
                subtype="invalid_segment_input",
                rule_id="STRUCT_INVALID_SEGMENT_INPUT",
                explanation=(
                    f"{role.capitalize()} segments must be a mapping or a sequence "
                    f"of (segment_id, text) pairs; got {type(segments).__name__}."
                ),
                document_revision=document_revision,
            )
        )
        return ParsedSegmentInput({}, (), tuple(issues))

    for raw_id, raw_text in raw_items:
        if not isinstance(raw_id, str) or not raw_id.strip():
            is_empty_id = isinstance(raw_id, str)
            issues.append(
                _input_issue(
                    segment_id=_segment_label(raw_id),
                    subtype="empty_segment_id" if is_empty_id else "invalid_segment_id",
                    rule_id="STRUCT_INVALID_SEGMENT_ID",
                    explanation=(
                        f"{role.capitalize()} segment ID must be a non-empty string; "
                        f"got {type(raw_id).__name__}."
                    ),
                    source_span=(
                        raw_text
                        if isinstance(raw_text, str)
                        else f"<{type(raw_text).__name__}>"
                    )
                    if role == "source"
                    else "",
                    target_span=(
                        raw_text
                        if isinstance(raw_text, str)
                        else f"<{type(raw_text).__name__}>"
                    )
                    if role == "target"
                    else "",
                    document_revision=document_revision,
                )
            )
            continue
        if raw_id in seen_ids:
            if raw_id not in duplicate_ids:
                duplicate_ids.append(raw_id)
            continue
        seen_ids.add(raw_id)
        if not isinstance(raw_text, str):
            issues.append(
                _input_issue(
                    segment_id=raw_id,
                    subtype="invalid_segment_text",
                    rule_id="STRUCT_INVALID_SEGMENT_TEXT",
                    explanation=(
                        f"{role.capitalize()} segment '{raw_id}' text must be a "
                        f"string; got {type(raw_text).__name__}."
                    ),
                    source_span=(
                        f"<{type(raw_text).__name__}>" if role == "source" else ""
                    ),
                    target_span=(
                        f"<{type(raw_text).__name__}>" if role == "target" else ""
                    ),
                    document_revision=document_revision,
                )
            )
            continue
        unique[raw_id] = raw_text
    return ParsedSegmentInput(unique, tuple(sorted(duplicate_ids)), tuple(issues))


def has_source_content(source_map: Mapping[str, str]) -> bool:
    """Return True when at least one source segment has non-whitespace text."""
    return any(text.strip() for text in source_map.values())


def empty_source_document_issue(
    *, document_revision: str | None = None
) -> QualityIssue:
    return _input_issue(
        segment_id="<document>",
        subtype="empty_source_document",
        rule_id="STRUCT_EMPTY_SOURCE_DOCUMENT",
        explanation=(
            "Source document has no non-empty source segments; mandatory "
            "structural validation cannot complete."
        ),
        document_revision=document_revision,
    )


@dataclass(frozen=True, slots=True)
class StructuralValidator:
    """Deterministic P0.3 structural validator (hard gates for IDs, placeholders, refs, numbers)."""

    check_numbers_and_units: bool = True
    check_placeholders: bool = True
    check_citations: bool = True
    check_cross_references: bool = True
    source_locale: str = "en"
    target_locale: str = "hu"

    def validate_document_coverage(
        self,
        source_segments: Mapping[str, str] | Sequence[tuple[str, str]],
        target_segments: Mapping[str, str] | Sequence[tuple[str, str]],
        *,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]:
        """Verify 100% segment ID coverage, uniqueness, and non-empty translations."""
        issues: list[QualityIssue] = []
        source_parsed = parse_segment_input(
            source_segments, role="source", document_revision=document_revision
        )
        target_parsed = parse_segment_input(
            target_segments, role="target", document_revision=document_revision
        )
        issues.extend(source_parsed.issues)
        issues.extend(target_parsed.issues)
        source_map = source_parsed.values
        target_map = target_parsed.values
        if not has_source_content(source_map):
            issues.append(
                empty_source_document_issue(document_revision=document_revision)
            )
        for seg_id in sorted(
            set(source_parsed.duplicate_ids) | set(target_parsed.duplicate_ids)
        ):
            issues.append(
                QualityIssue(
                    segment_id=seg_id,
                    category=Category.STRUCTURE,
                    subtype="duplicate_segment",
                    severity=Severity.CRITICAL,
                    detector=Detector.DETERMINISTIC_RULE,
                    source_span=source_map.get(seg_id, ""),
                    target_span=target_map.get(seg_id, ""),
                    explanation=f"Duplicate segment ID '{seg_id}' detected in input.",
                    rule_id="STRUCT_DUPLICATE_SEGMENT",
                    document_revision=document_revision,
                    is_hard_gate=True,
                    is_repairable=True,
                )
            )
        for seg_id in sorted(source_map):
            src = source_map[seg_id]
            if seg_id not in target_map:
                issues.append(
                    QualityIssue(
                        segment_id=seg_id,
                        category=Category.STRUCTURE,
                        subtype="missing_segment",
                        severity=Severity.CRITICAL,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span=src,
                        target_span="",
                        explanation=f"Source segment '{seg_id}' is missing from target translation.",
                        rule_id="STRUCT_MISSING_SEGMENT",
                        document_revision=document_revision,
                        is_hard_gate=True,
                        is_repairable=True,
                    )
                )
            elif src.strip() and not target_map[seg_id].strip():
                issues.append(
                    QualityIssue(
                        segment_id=seg_id,
                        category=Category.STRUCTURE,
                        subtype="empty_translation",
                        severity=Severity.CRITICAL,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span=src,
                        target_span="",
                        explanation=f"Non-empty source segment '{seg_id}' has an empty translation.",
                        rule_id="STRUCT_EMPTY_TRANSLATION",
                        document_revision=document_revision,
                        is_hard_gate=True,
                        is_repairable=True,
                    )
                )
        for seg_id in sorted(set(target_map) - set(source_map)):
            issues.append(
                QualityIssue(
                    segment_id=seg_id,
                    category=Category.STRUCTURE,
                    subtype="unexpected_segment",
                    severity=Severity.MAJOR,
                    detector=Detector.DETERMINISTIC_RULE,
                    source_span="",
                    target_span=target_map[seg_id],
                    explanation=(
                        f"Target contains unexpected segment ID '{seg_id}' not present in source."
                    ),
                    rule_id="STRUCT_UNEXPECTED_SEGMENT",
                    document_revision=document_revision,
                    is_hard_gate=True,
                    is_repairable=True,
                )
            )
        return tuple(issues)

    @staticmethod
    def _reconcile_leading_ref(
        source_text: str,
        src_refs: Counter[tuple[str, str]],
        tgt_refs: Counter[tuple[str, str]],
        *,
        src_loc: str,
        tgt_loc: str,
    ) -> tuple[Counter[tuple[str, str]], str | None]:
        """Handle Hungarian translations adding an explicit category noun to a bare leading ID."""
        if (
            src_loc == "en"
            and tgt_loc == "hu"
            and src_refs != tgt_refs
            and not src_refs
            and sum(tgt_refs.values()) == 1
        ):
            (ref_kind, ref_id), _count = next(iter(tgt_refs.items()))
            if ref_kind in {"table", "figure", "section", "equation"} and re.match(
                rf"^\s*{re.escape(ref_id)}(?=\s|$)", source_text
            ):
                return Counter(), ref_id
        return tgt_refs, None

    def validate_segment(
        self,
        segment_id: str,
        source_text: str,
        target_text: str,
        *,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]:
        """Run all deterministic segment-level structural checks."""
        issues: list[QualityIssue] = []
        src_loc = str(self.source_locale or "en").strip().lower()
        tgt_loc = str(self.target_locale or "hu").strip().lower()
        if self.check_placeholders:
            src_ph = _extract_placeholders(source_text)
            tgt_ph = _extract_placeholders(target_text)
            if src_ph != tgt_ph:
                missing = dict(src_ph - tgt_ph)
                extra = dict(tgt_ph - src_ph)
                issues.append(
                    QualityIssue(
                        segment_id=segment_id,
                        category=Category.STRUCTURE,
                        subtype="placeholder_mismatch",
                        severity=Severity.CRITICAL,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span=str(missing) if missing else "",
                        target_span=str(extra) if extra else "",
                        explanation=(
                            f"Protected placeholders mismatch (missing={missing}, extra={extra})."
                        ),
                        rule_id="STRUCT_PLACEHOLDER_MISMATCH",
                        document_revision=document_revision,
                        is_hard_gate=True,
                        is_repairable=True,
                    )
                )
        if self.check_citations:
            src_cites = _extract_citations(source_text)
            tgt_cites = _extract_citations(target_text)
            if src_cites != tgt_cites:
                missing = dict(src_cites - tgt_cites)
                extra = dict(tgt_cites - src_cites)
                issues.append(
                    QualityIssue(
                        segment_id=segment_id,
                        category=Category.STRUCTURE,
                        subtype="citation_mismatch",
                        severity=Severity.MAJOR,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span=str(missing) if missing else "",
                        target_span=str(extra) if extra else "",
                        explanation=f"Citations mismatch (missing={missing}, extra={extra}).",
                        rule_id="STRUCT_CITATION_MISMATCH",
                        document_revision=document_revision,
                        is_hard_gate=True,
                        is_repairable=True,
                    )
                )
        elided_ref_id: str | None = None
        if self.check_cross_references:
            src_refs = _extract_cross_refs(source_text, locale=src_loc)
            tgt_refs = _extract_cross_refs(target_text, locale=tgt_loc)
            tgt_refs, elided_ref_id = self._reconcile_leading_ref(
                source_text, src_refs, tgt_refs, src_loc=src_loc, tgt_loc=tgt_loc,
            )
            if src_refs != tgt_refs:
                missing = dict(src_refs - tgt_refs)
                extra = dict(tgt_refs - src_refs)
                issues.append(
                    QualityIssue(
                        segment_id=segment_id,
                        category=Category.STRUCTURE,
                        subtype="broken_cross_reference",
                        severity=Severity.MAJOR,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span=str(missing) if missing else "",
                        target_span=str(extra) if extra else "",
                        explanation=(
                            f"Cross-references mismatch (missing={missing}, extra={extra})."
                        ),
                        rule_id="STRUCT_CROSS_REF_MISMATCH",
                        document_revision=document_revision,
                        is_hard_gate=True,
                        is_repairable=True,
                    )
                )
        if self.check_numbers_and_units:
            number_source = source_text
            if elided_ref_id:
                number_source = re.sub(
                    rf"^\s*{re.escape(elided_ref_id)}(?=\s|$)", " ", source_text, count=1
                )
            src_nums = _extract_prose_numbers_and_units(number_source, locale=src_loc)
            tgt_nums = _extract_prose_numbers_and_units(target_text, locale=tgt_loc)
            missing_counter, extra_counter = reconcile_numeric_deltas(
                src_nums,
                src_nums - tgt_nums,
                tgt_nums - src_nums,
                target_text,
                target_lang=tgt_loc,
                allow_number_words=(src_loc == "en" and tgt_loc == "hu"),
                number_of_key=lambda key: key[0] if key[1] == "" else None,
            )
            if missing_counter or extra_counter:
                missing = dict(missing_counter)
                extra = dict(extra_counter)
                issues.append(
                    QualityIssue(
                        segment_id=segment_id,
                        category=Category.ACCURACY,
                        subtype="number_or_unit_mismatch",
                        severity=Severity.MAJOR,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span=str(missing) if missing else "",
                        target_span=str(extra) if extra else "",
                        explanation=(
                            f"Prose numbers or units mismatch (missing={missing}, extra={extra})."
                        ),
                        rule_id="STRUCT_NUMBER_UNIT_MISMATCH",
                        document_revision=document_revision,
                        is_hard_gate=True,
                        is_repairable=True,
                    )
                )
        return tuple(issues)
