"""Hungarian academic register, calque and language-quality heuristics (P1.1).

All checks are deterministic and operate on target text after masking LaTeX
math spans, so math content never triggers natural-language rules. An optional
``LinguisticProofreader`` hook can append nuanced LLM findings.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from p0_core.quality.math_validation import mask_math_spans
from p0_core.quality.models import Category, Detector, QualityIssue, Register, Severity
from p0_core.quality.policy import RegisterPolicy

# Register marker patterns (explicitly excludes standard academic "lásd" / "vö.").
_INFORMAL_SINGULAR_RE = re.compile(
    r"\b("
    r"tekintsd|nézd\s+meg|vedd\s+észre|figyeld\s+meg|számítsd\s+ki|"
    r"helyettesítsd|képzeld\s+el|tedd\s+fel|gondold\s+végig|ellenőrizd|"
    r"használd|alkalmazd|válaszd|vizsgáld\s+meg|próbáld\s+ki|"
    r"te\s+is|téged|neked|tiéd|számodra"
    r")\b",
    re.IGNORECASE,
)
_FORMAL_SINGULAR_RE = re.compile(
    r"\b("
    r"tekintse|nézze\s+meg|vegye\s+észre|figyelje\s+meg|számítsa\s+ki|"
    r"helyettesítse|képzelje\s+el|tegye\s+fel|gondolja\s+végig|ellenőrizze|"
    r"ön|önt|önnek|önök|önöket|önöknek|számára\s+ön"
    r")\b",
    re.IGNORECASE,
)
_ACADEMIC_PLURAL_RE = re.compile(
    r"\b("
    r"tekintsük|látjuk|láthatjuk|vegyük\s+észre|figyeljük\s+meg|számítsuk\s+ki|"
    r"helyettesítsük|képzeljük\s+el|tegyük\s+fel|definiáljuk|vizsgáljuk\s+meg|"
    r"alkalmazzuk|használjuk|belátjuk|megmutatjuk"
    r")\b",
    re.IGNORECASE,
)
_ACADEMIC_IMPERSONAL_RE = re.compile(
    r"\b("
    r"látható|megállapítható|belátható|észrevehető|megfigyelhető|"
    r"kimutatható|következik|adódik|kiszámítható"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CalqueRule:
    """Deterministic pattern for common English-to-Hungarian scientific calques."""

    rule_id: str
    pattern: re.Pattern[str]
    explanation: str
    suggested_fix: str | None = None
    severity: Severity = Severity.MINOR
    source_hint_re: re.Pattern[str] | None = None


DEFAULT_CALQUE_RULES: tuple[CalqueRule, ...] = (
    CalqueRule(
        rule_id="LING_CALQUE_PASSIVE_KERUL",
        pattern=re.compile(
            r"\bkerül(?:nek|t|tek)?\s+[a-záéíóöőúüű]+(?:ásra|ésre|ázásra|ezésre)\b",
            re.IGNORECASE,
        ),
        explanation=(
            "Overused English-style passive calque ('kerül + -ásra/-ésre'); "
            "prefer active or -ódik/-ődik constructions."
        ),
        suggested_fix=(
            "Fogalmazza át aktív vagy mediális szerkezetre "
            "(pl. 'kiszámítjuk' / 'meghatározzuk')."
        ),
        severity=Severity.MINOR,
    ),
    CalqueRule(
        rule_id="LING_CALQUE_FACT_THAT",
        pattern=re.compile(
            r"\b(?:annak\s+a\s+ténynek|azt\s+a\s+tényt|az\s+a\s+tény)\s*,?\s*hogy\b",
            re.IGNORECASE,
        ),
        explanation=(
            "Wordy calque of English 'the fact that'; usually redundant in "
            "Hungarian academic prose."
        ),
        suggested_fix="Hagyja el a 'tény' szót (pl. 'az, hogy...' vagy 'mivel...').",
        severity=Severity.MINOR,
        source_hint_re=re.compile(r"\bthe\s+fact\s+that\b", re.IGNORECASE),
    ),
    CalqueRule(
        rule_id="LING_CALQUE_PLAYS_A_ROLE",
        pattern=re.compile(
            r"\b(?:egy\s+)?(?:fontos|kulcsfontosságú|jelentős|nagy)\s+szerepet\s+játszik\b",
            re.IGNORECASE,
        ),
        explanation=(
            "Indefinite article calque ('egy fontos szerepet játszik'); "
            "drop 'egy' in Hungarian."
        ),
        suggested_fix="fontos szerepet játszik",
        severity=Severity.MINOR,
    ),
    CalqueRule(
        rule_id="LING_CALQUE_MAKES_SENSE",
        pattern=re.compile(r"\bértelmet\s+(?:ad|csinál)\b", re.IGNORECASE),
        explanation=(
            "Direct calque of English 'makes sense'; use 'van értelme' or 'logikus'."
        ),
        suggested_fix="van értelme",
        severity=Severity.MAJOR,
        source_hint_re=re.compile(r"\bmakes?\s+sense\b", re.IGNORECASE),
    ),
    CalqueRule(
        rule_id="LING_CALQUE_IN_ORDER_TO",
        pattern=re.compile(r"\bannak\s+érdekében\s*,?\s*hogy\b", re.IGNORECASE),
        explanation=(
            "Heavy bureaucratic calque of 'in order to'; prefer 'ahhoz, hogy' "
            "or a '-ni' infinitive when concise."
        ),
        suggested_fix="ahhoz, hogy",
        severity=Severity.MINOR,
        source_hint_re=re.compile(r"\bin\s+order\s+to\b", re.IGNORECASE),
    ),
    CalqueRule(
        rule_id="LING_CALQUE_BASED_ON",
        pattern=re.compile(r"\balapozva\s+a(?:z)?\b", re.IGNORECASE),
        explanation=(
            "Awkward calque of English 'based on'; use 'alapján' postposition "
            "in Hungarian."
        ),
        suggested_fix="... alapján",
        severity=Severity.MINOR,
        source_hint_re=re.compile(r"\bbased\s+on\b", re.IGNORECASE),
    ),
    CalqueRule(
        rule_id="LING_CALQUE_AT_THE_END_OF_DAY",
        pattern=re.compile(r"\ba\s+nap\s+végén\b", re.IGNORECASE),
        explanation=(
            "Colloquial English calque ('at the end of the day'); "
            "non-academic register."
        ),
        suggested_fix="végső soron",
        severity=Severity.MINOR,
    ),
)


@dataclass(frozen=True, slots=True)
class LinguisticHeuristicRule:
    """Deterministic heuristic rule for word order, style or suffix checks."""

    rule_id: str
    category: Category
    subtype: str
    pattern: re.Pattern[str]
    explanation: str
    suggested_fix: str | None = None
    severity: Severity = Severity.MINOR
    confidence: float = 0.70


# HeuristicRule is a short alias for callers that do not need to distinguish it
# from CalqueRule.
HeuristicRule = LinguisticHeuristicRule

DEFAULT_WORD_ORDER_RULES: tuple[LinguisticHeuristicRule, ...] = (
    LinguisticHeuristicRule(
        rule_id="LING_WORD_ORDER_VAN_PARTICIPLE",
        category=Category.LINGUISTIC,
        subtype="unnatural_word_order",
        pattern=re.compile(
            r"\b(?:van|vannak|volt|voltak)\s+[a-záéíóöőúüű]+(?:va|ve)\b",
            re.IGNORECASE,
        ),
        explanation=(
            "English-style progressive/passive calque ('van + -va/-ve'); "
            "prefer an active or finite verb."
        ),
        suggested_fix=None,
        severity=Severity.MINOR,
        confidence=0.68,
    ),
    LinguisticHeuristicRule(
        rule_id="LING_WORD_ORDER_NEM_VAN",
        category=Category.LINGUISTIC,
        subtype="unnatural_word_order",
        pattern=re.compile(r"\bnem\s+(?:van|vannak)\b", re.IGNORECASE),
        explanation=(
            "Analytic negation calque ('nem van'); Hungarian uses "
            "'nincs' / 'nincsenek'."
        ),
        suggested_fix="nincs / nincsenek",
        severity=Severity.MINOR,
        confidence=0.72,
    ),
)

DEFAULT_STYLE_RULES: tuple[LinguisticHeuristicRule, ...] = (
    LinguisticHeuristicRule(
        rule_id="LING_STYLE_COLLOQUIAL",
        category=Category.STYLE,
        subtype="non_academic_register",
        pattern=re.compile(
            r"\b(?:igazából|tényleg|elég\s+(?:sok|jó|nagy)|tök|suli|cucc|"
            r"haver|okké|oké|persze)\b",
            re.IGNORECASE,
        ),
        explanation="Colloquial expression is inappropriate in academic textbook prose.",
        suggested_fix=None,
        severity=Severity.MINOR,
        confidence=0.75,
    ),
)


class LinguisticProofreader(Protocol):
    """Optional P1 LLM proofreader for nuanced Hungarian word order and suffix naturalness."""

    def review_segment(
        self,
        segment_id: str,
        source_text: str,
        target_text: str,
        *,
        register_policy: RegisterPolicy,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]:
        ...


@dataclass(frozen=True, slots=True)
class RegisterMarker:
    """Single register-bearing marker detected in target text."""

    register: Register
    text: str
    char_span: tuple[int, int]


def _allowed_registers(policy: RegisterPolicy) -> set[Register]:
    if policy.register is Register.PRESERVE_SOURCE:
        return {
            Register.ACADEMIC_PLURAL,
            Register.ACADEMIC_IMPERSONAL,
            Register.INFORMAL_SINGULAR,
            Register.FORMAL_SINGULAR,
        }
    allowed = {policy.register}
    if policy.allow_impersonal:
        allowed.add(Register.ACADEMIC_IMPERSONAL)
    if policy.allow_informal_singular:
        allowed.add(Register.INFORMAL_SINGULAR)
    if policy.allow_formal_singular:
        allowed.add(Register.FORMAL_SINGULAR)
    return allowed


_REGISTER_PATTERNS: tuple[tuple[Register, re.Pattern[str]], ...] = (
    (Register.INFORMAL_SINGULAR, _INFORMAL_SINGULAR_RE),
    (Register.FORMAL_SINGULAR, _FORMAL_SINGULAR_RE),
    (Register.ACADEMIC_PLURAL, _ACADEMIC_PLURAL_RE),
    (Register.ACADEMIC_IMPERSONAL, _ACADEMIC_IMPERSONAL_RE),
)


def detect_register_markers(text: str) -> tuple[RegisterMarker, ...]:
    """Detect register markers in math-masked target text, ordered by offset."""
    masked = mask_math_spans(text)
    markers: list[RegisterMarker] = []
    for register, pattern in _REGISTER_PATTERNS:
        for match in pattern.finditer(masked):
            markers.append(
                RegisterMarker(
                    register=register,
                    text=match.group(0),
                    char_span=(match.start(), match.end()),
                )
            )
    markers.sort(key=lambda marker: (marker.char_span[0], marker.char_span[1], marker.register.value))
    return tuple(markers)


_VOWELS = frozenset("aáeéiíoóöőuúüű")
_BACK_VOWELS = frozenset("aáoóuú")
_FRONT_VOWELS = frozenset("eéiíöőüű")
_HARMONY_SUFFIXES: tuple[tuple[str, str, str, str], ...] = (
    ("ban", "ben", "LING_SUFFIX_HARMONY_BAN", "-ban/-ben"),
    ("nak", "nek", "LING_SUFFIX_HARMONY_NAK", "-nak/-nek"),
    ("ból", "ből", "LING_SUFFIX_HARMONY_BOL", "-ból/-ből"),
    ("ról", "ről", "LING_SUFFIX_HARMONY_ROL", "-ról/-ről"),
    ("tól", "től", "LING_SUFFIX_HARMONY_TOL", "-tól/-től"),
)
_WORD_TOKEN_RE = re.compile(r"[A-Za-zÁÉÍÓÖŐÚÜŰáéíóöőúüű]+")


def _last_vowel(stem: str) -> str | None:
    for char in reversed(stem):
        if char in _VOWELS:
            return char
    return None


def _make_issue(
    *,
    segment_id: str,
    category: Category,
    subtype: str,
    severity: Severity,
    detector: Detector,
    source_span: str,
    target_span: str,
    explanation: str,
    rule_id: str,
    document_revision: str | None,
    target_char_span: tuple[int, int] | None = None,
    suggested_fix: str | None = None,
    confidence: float | None = None,
) -> QualityIssue:
    return QualityIssue(
        segment_id=segment_id,
        category=category,
        subtype=subtype,
        severity=severity,
        detector=detector,
        source_span=source_span,
        target_span=target_span,
        target_char_span=target_char_span,
        explanation=explanation,
        suggested_fix=suggested_fix,
        confidence=confidence,
        rule_id=rule_id,
        document_revision=document_revision,
        is_hard_gate=False,
        is_repairable=True,
    )


class LinguisticValidator:
    """P1.1 Hungarian academic register, calque, suffix and style validator."""

    def __init__(
        self,
        register_policy: RegisterPolicy | None = None,
        *,
        calque_rules: Sequence[CalqueRule] = DEFAULT_CALQUE_RULES,
        proofreader: LinguisticProofreader | None = None,
        word_order_rules: Sequence[LinguisticHeuristicRule] = DEFAULT_WORD_ORDER_RULES,
        style_rules: Sequence[LinguisticHeuristicRule] = DEFAULT_STYLE_RULES,
        enable_suffix_heuristics: bool = True,
    ) -> None:
        self._register_policy = register_policy or RegisterPolicy()
        self._calque_rules = tuple(calque_rules)
        self._proofreader = proofreader
        self._word_order_rules = tuple(word_order_rules)
        self._style_rules = tuple(style_rules)
        self._enable_suffix_heuristics = enable_suffix_heuristics

    def detect_registers(self, text: str) -> tuple[Register, ...]:
        """Return distinct registers detected in ``text`` in first-seen order."""
        seen: list[Register] = []
        for marker in detect_register_markers(text):
            if marker.register not in seen:
                seen.append(marker.register)
        return tuple(seen)

    def _check_register(
        self,
        segment_id: str,
        masked_target: str,
        *,
        document_revision: str | None,
    ) -> list[QualityIssue]:
        issues: list[QualityIssue] = []
        allowed = _allowed_registers(self._register_policy)
        detected: dict[Register, list[re.Match[str]]] = {
            Register.INFORMAL_SINGULAR: list(_INFORMAL_SINGULAR_RE.finditer(masked_target)),
            Register.FORMAL_SINGULAR: list(_FORMAL_SINGULAR_RE.finditer(masked_target)),
            Register.ACADEMIC_PLURAL: list(_ACADEMIC_PLURAL_RE.finditer(masked_target)),
            Register.ACADEMIC_IMPERSONAL: list(_ACADEMIC_IMPERSONAL_RE.finditer(masked_target)),
        }
        if self._register_policy.register is Register.PRESERVE_SOURCE:
            # Flag intra-segment register clashes (e.g., mixing tegezés and magázás).
            has_informal = bool(detected[Register.INFORMAL_SINGULAR])
            has_formal = bool(detected[Register.FORMAL_SINGULAR])
            if has_informal and has_formal:
                match = detected[Register.FORMAL_SINGULAR][0]
                issues.append(
                    _make_issue(
                        segment_id=segment_id,
                        category=Category.STYLE,
                        subtype="register_inconsistency",
                        severity=Severity.MINOR,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span="",
                        target_span=match.group(0),
                        target_char_span=(match.start(), match.end()),
                        explanation=(
                            "Segment mixes informal singular (tegezés) and formal "
                            "singular (magázás)."
                        ),
                        rule_id="LING_REGISTER_MIXED",
                        document_revision=document_revision,
                    )
                )
            return issues

        for register, matches in detected.items():
            if register in allowed or not matches:
                continue
            for match in matches:
                issues.append(
                    _make_issue(
                        segment_id=segment_id,
                        category=Category.STYLE,
                        subtype="register_inconsistency",
                        severity=Severity.MINOR,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span="",
                        target_span=match.group(0),
                        target_char_span=(match.start(), match.end()),
                        explanation=(
                            f"Disallowed Hungarian register '{register.value}' "
                            f"('{match.group(0)}'); configured profile is "
                            f"'{self._register_policy.register.value}'."
                        ),
                        rule_id=f"LING_REGISTER_{register.value.upper()}",
                        document_revision=document_revision,
                    )
                )
        return issues

    def _check_calques(
        self,
        segment_id: str,
        source_text: str,
        masked_target: str,
        *,
        document_revision: str | None,
    ) -> list[QualityIssue]:
        issues: list[QualityIssue] = []
        for rule in self._calque_rules:
            if rule.source_hint_re is not None and not rule.source_hint_re.search(source_text):
                continue
            for match in rule.pattern.finditer(masked_target):
                issues.append(
                    _make_issue(
                        segment_id=segment_id,
                        category=Category.LINGUISTIC,
                        subtype="english_calque",
                        severity=rule.severity,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span="",
                        target_span=match.group(0),
                        target_char_span=(match.start(), match.end()),
                        explanation=rule.explanation,
                        suggested_fix=rule.suggested_fix,
                        confidence=0.90,
                        rule_id=rule.rule_id,
                        document_revision=document_revision,
                    )
                )
        return issues

    def _check_heuristic_rules(
        self,
        segment_id: str,
        masked_target: str,
        rules: Sequence[LinguisticHeuristicRule],
        *,
        document_revision: str | None,
    ) -> list[QualityIssue]:
        issues: list[QualityIssue] = []
        for rule in rules:
            for match in rule.pattern.finditer(masked_target):
                issues.append(
                    _make_issue(
                        segment_id=segment_id,
                        category=rule.category,
                        subtype=rule.subtype,
                        severity=rule.severity,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span="",
                        target_span=match.group(0),
                        target_char_span=(match.start(), match.end()),
                        explanation=rule.explanation,
                        suggested_fix=rule.suggested_fix,
                        confidence=rule.confidence,
                        rule_id=rule.rule_id,
                        document_revision=document_revision,
                    )
                )
        return issues

    def _check_suffix_heuristics(
        self,
        segment_id: str,
        masked_target: str,
        *,
        document_revision: str | None,
    ) -> list[QualityIssue]:
        issues: list[QualityIssue] = []
        for token_match in _WORD_TOKEN_RE.finditer(masked_target):
            token = token_match.group(0)
            # Skip capitalized/proper-name tokens and all-caps tokens.
            if not token.islower() or len(token) < 4:
                continue
            token_start, token_end = token_match.span()

            if token.endswith(("val", "vel")):
                suffix = token[-3:]
                stem = token[:-3]
                if len(stem) < 2 or _last_vowel(stem) is None:
                    continue
                preceding = stem[-1]
                if preceding in _VOWELS:
                    expected = (
                        "val"
                        if _last_vowel(stem) in _BACK_VOWELS
                        else "vel"
                    )
                    if suffix != expected:
                        issues.append(
                            _make_issue(
                                segment_id=segment_id,
                                category=Category.LINGUISTIC,
                                subtype="incorrect_hungarian_suffix",
                                severity=Severity.MINOR,
                                detector=Detector.DETERMINISTIC_RULE,
                                source_span="",
                                target_span=token,
                                target_char_span=(token_start, token_end),
                                explanation=(
                                    "Hungarian vowel harmony violation for the "
                                    "-val/-vel instrumental suffix."
                                ),
                                suggested_fix=stem + expected,
                                confidence=0.70,
                                rule_id="LING_SUFFIX_HARMONY_VAL",
                                document_revision=document_revision,
                            )
                        )
                    continue
                # Stems ending in 'v' correctly retain -val/-vel (évvel, savval).
                if preceding == "v":
                    continue
                issues.append(
                    _make_issue(
                        segment_id=segment_id,
                        category=Category.LINGUISTIC,
                        subtype="incorrect_hungarian_suffix",
                        severity=Severity.MINOR,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span="",
                        target_span=token,
                        target_char_span=(token_start, token_end),
                        explanation=(
                            "Instrumental -val/-vel suffix is not assimilated to "
                            "the preceding consonant."
                        ),
                        suggested_fix=None,
                        confidence=0.72,
                        rule_id="LING_SUFFIX_ASSIMILATION",
                        document_revision=document_revision,
                    )
                )
                continue

            for back_form, front_form, rule_id, label in _HARMONY_SUFFIXES:
                if not token.endswith((back_form, front_form)):
                    continue
                suffix = token[-3:]
                stem = token[:-3]
                if len(stem) < 2:
                    break
                last_vowel = _last_vowel(stem)
                if last_vowel is None:
                    break
                expected = (
                    back_form if last_vowel in _BACK_VOWELS else front_form
                )
                if suffix != expected:
                    issues.append(
                        _make_issue(
                            segment_id=segment_id,
                            category=Category.LINGUISTIC,
                            subtype="incorrect_hungarian_suffix",
                            severity=Severity.MINOR,
                            detector=Detector.DETERMINISTIC_RULE,
                            source_span="",
                            target_span=token,
                            target_char_span=(token_start, token_end),
                            explanation=(
                                f"Hungarian vowel harmony violation for the "
                                f"{label} suffix."
                            ),
                            suggested_fix=stem + expected,
                            confidence=0.70,
                            rule_id=rule_id,
                            document_revision=document_revision,
                        )
                    )
                break
        return issues

    def validate_segment(
        self,
        segment_id: str,
        source_text: str,
        target_text: str,
        *,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]:
        """Validate Hungarian register compliance, calques, heuristics and optional proofreading."""
        masked_target = mask_math_spans(target_text)
        issues: list[QualityIssue] = []
        issues.extend(
            self._check_register(
                segment_id, masked_target, document_revision=document_revision
            )
        )
        issues.extend(
            self._check_calques(
                segment_id, source_text, masked_target, document_revision=document_revision
            )
        )
        issues.extend(
            self._check_heuristic_rules(
                segment_id,
                masked_target,
                self._word_order_rules,
                document_revision=document_revision,
            )
        )
        issues.extend(
            self._check_heuristic_rules(
                segment_id,
                masked_target,
                self._style_rules,
                document_revision=document_revision,
            )
        )
        if self._enable_suffix_heuristics:
            issues.extend(
                self._check_suffix_heuristics(
                    segment_id, masked_target, document_revision=document_revision
                )
            )
        if self._proofreader is not None:
            issues.extend(
                self._proofreader.review_segment(
                    segment_id,
                    source_text,
                    target_text,
                    register_policy=self._register_policy,
                    document_revision=document_revision,
                )
            )
        return tuple(issues)

    def validate_segments(
        self,
        segments: (
            Sequence[tuple[str, str, str]]
            | Mapping[str, tuple[str, str]]
        ),
        *,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]:
        """Validate multiple segments and flag document-level tegezés/magázás clashes.

        ``segments`` is either a sequence of ``(segment_id, source, target)``
        tuples or a mapping of ``segment_id -> (source, target)``.
        """
        if isinstance(segments, Mapping):
            normalized = [
                (segment_id, texts[0], texts[1])
                for segment_id, texts in segments.items()
            ]
        else:
            normalized = list(segments)

        issues: list[QualityIssue] = []
        informal_markers: dict[str, RegisterMarker] = {}
        formal_markers: dict[str, RegisterMarker] = {}
        for segment_id, source_text, target_text in normalized:
            issues.extend(
                self.validate_segment(
                    segment_id,
                    source_text,
                    target_text,
                    document_revision=document_revision,
                )
            )
            for marker in detect_register_markers(target_text):
                if (
                    marker.register is Register.INFORMAL_SINGULAR
                    and segment_id not in informal_markers
                ):
                    informal_markers[segment_id] = marker
                if (
                    marker.register is Register.FORMAL_SINGULAR
                    and segment_id not in formal_markers
                ):
                    formal_markers[segment_id] = marker

        if informal_markers and formal_markers:
            # Flag the less frequent convention; ties flag formal as the
            # minority relative to informal, preserving deterministic output.
            informal_count = len(informal_markers)
            formal_count = len(formal_markers)
            if formal_count >= informal_count:
                minority = [
                    (segment_id, marker, "magázás")
                    for segment_id, marker in formal_markers.items()
                ]
            else:
                minority = [
                    (segment_id, marker, "tegezés")
                    for segment_id, marker in informal_markers.items()
                ]
            for segment_id, marker, label in minority:
                issues.append(
                    _make_issue(
                        segment_id=segment_id,
                        category=Category.STYLE,
                        subtype="register_inconsistency",
                        severity=Severity.MINOR,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span="",
                        target_span=marker.text,
                        target_char_span=marker.char_span,
                        explanation=(
                            "Document mixes informal singular (tegezés) and formal "
                            f"singular (magázás) across segments; inconsistent {label} "
                            "convention."
                        ),
                        rule_id="LING_REGISTER_DOC_MIXED",
                        document_revision=document_revision,
                    )
                )
        return tuple(issues)


__all__ = [
    "CalqueRule",
    "DEFAULT_CALQUE_RULES",
    "DEFAULT_STYLE_RULES",
    "DEFAULT_WORD_ORDER_RULES",
    "HeuristicRule",
    "LinguisticHeuristicRule",
    "LinguisticProofreader",
    "LinguisticValidator",
    "RegisterMarker",
    "detect_register_markers",
]
