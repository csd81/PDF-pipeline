"""Deterministic Hungarian terminology validator and backwards-compatible re-exports."""
from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

from quality.models import Category, Detector, QualityIssue, Severity
from quality.math_validation import mask_math_spans
from core.text_utils import fold_accents
from quality.morphology import (
    DeterministicHungarianAnalyzer,
    MorphologicalAnalyzer,
    MorphologicalToken,
    NullMorphologicalAnalyzer,
)
from quality.morphology import (
    is_keep_english_inflection as _is_keep_english_inflection,
)
from quality.terminology_kb import (
    AcceptedVariantEntry,
    DomainRuleEntry,
    FalseFriendEntry,
    DntRuleEntry,
    GlossaryEntry,
    KeepEnglishEntry,
    StyleRuleEntry,
    TerminologyKnowledgeBase,
)


@lru_cache(maxsize=1024)
def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)


def _find_exact_phrase_span(text: str, phrase: str) -> tuple[int, int] | None:
    if not phrase:
        return None
    match = _phrase_pattern(phrase).search(text)
    return (match.start(), match.end()) if match else None


def _lemmas_compatible(left: str, right: str) -> bool:
    if left == right:
        return True
    folded_left = fold_accents(left).casefold()
    folded_right = fold_accents(right).casefold()
    if folded_left == folded_right:
        return True
    shorter, longer = sorted((folded_left, folded_right), key=len)
    return len(shorter) >= 3 and longer.startswith(shorter)


def _find_lemma_sequence_span(
    tokens: Sequence[MorphologicalToken],
    target_lemmas: Sequence[str],
) -> tuple[int, int] | None:
    if not target_lemmas or len(tokens) < len(target_lemmas):
        return None
    width = len(target_lemmas)
    for index in range(len(tokens) - width + 1):
        window = tuple(token.lemma for token in tokens[index : index + width])
        if all(
            _lemmas_compatible(actual, expected)
            for actual, expected in zip(window, target_lemmas)
        ):
            return (
                tokens[index].start,
                tokens[index + width - 1].end,
            )
    return None


def _matches_keep_english(
    target_text: str,
    tokens: Sequence[MorphologicalToken],
    entry: KeepEnglishEntry,
) -> bool:
    if _find_exact_phrase_span(target_text, entry.term) is not None:
        return True
    if not entry.allow_hungarian_inflection:
        return False
    term_lower = entry.term.lower()
    for token in tokens:
        if token.lemma == term_lower:
            return True
        if _is_keep_english_inflection(token.text.lower(), term_lower):
            return True
    return False


_ARTICLE_BEFORE_RE = re.compile(r"(?<!\w)(a|az)\s+$", re.IGNORECASE)


@lru_cache(maxsize=512)
def _compiled_style_regex(pattern: str) -> re.Pattern[str] | None:
    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error:
        return None
    return None if compiled.search("") is not None else compiled


def _find_dnt_target_matches(
    target_text: str,
    tokens: Sequence[MorphologicalToken],
    term: str,
) -> list[tuple[tuple[int, int], bool]]:
    """Return [((start, end), missing_hyphen), ...] for DNT term occurrences."""
    if " " in term.strip() or not term.isalnum():
        exact = _find_exact_phrase_span(target_text, term)
        return [(exact, False)] if exact is not None else []
    term_lower = term.lower()
    matches: list[tuple[tuple[int, int], bool]] = []
    for token in tokens:
        tok_lower = token.text.lower()
        if tok_lower == term_lower:
            matches.append(((token.start, token.end), False))
        elif tok_lower.startswith(term_lower) and (
            token.lemma == term_lower
            or _is_keep_english_inflection(tok_lower, term_lower)
        ):
            remainder = tok_lower[len(term_lower):]
            matches.append(((token.start, token.end), not remainder.startswith("-")))
    if not matches:
        exact = _find_exact_phrase_span(target_text, term)
        if exact is not None:
            matches.append((exact, False))
    return matches


_IRREGULAR_EN_PLURALS: dict[str, str] = {
    "matrix": "matrices",
    "index": "indices",
    "vertex": "vertices",
    "axis": "axes",
    "basis": "bases",
    "analysis": "analyses",
    "hypothesis": "hypotheses",
    "criterion": "criteria",
    "phenomenon": "phenomena",
}


def _english_term_variants(phrase: str) -> tuple[str, ...]:
    """Generate singular + regular/irregular plural forms of an English term."""
    clean = phrase.strip()
    if not clean:
        return ()
    parts = clean.split()
    last = parts[-1]
    last_lower = last.lower()
    forms = [clean]
    if last_lower in _IRREGULAR_EN_PLURALS:
        forms.append(" ".join([*parts[:-1], _IRREGULAR_EN_PLURALS[last_lower]]))
    elif last_lower.endswith("y") and len(last_lower) >= 4 and last_lower[-2] not in "aeiou":
        forms.append(" ".join([*parts[:-1], last[:-1] + "ies"]))
    elif last_lower.endswith(("s", "x", "z", "ch", "sh")):
        forms.append(" ".join([*parts[:-1], last + "es"]))
    elif len(last_lower) >= 3:
        forms.append(" ".join([*parts[:-1], last + "s"]))
    return tuple(dict.fromkeys(forms))


def _find_english_term_span(text: str, phrase: str) -> tuple[int, int] | None:
    for variant in _english_term_variants(phrase):
        span = _find_exact_phrase_span(text, variant)
        if span is not None:
            return span
    return None


def _context_matches(
    source_lower: str,
    keywords: tuple[str, ...],
    term_span: tuple[int, int] | None = None,
    *,
    window_chars: int = 120,
) -> bool:
    if not keywords:
        return True
    if term_span is not None:
        start = max(0, term_span[0] - window_chars)
        end = min(len(source_lower), term_span[1] + window_chars)
        haystack = source_lower[start:end]
    else:
        haystack = source_lower
    for keyword in keywords:
        if any(variant.casefold() in haystack for variant in _english_term_variants(keyword)):
            return True
    return False


class TerminologyValidator:
    """Deterministic Hungarian terminology validator."""

    def __init__(
        self,
        kb: TerminologyKnowledgeBase,
        *,
        analyzer: MorphologicalAnalyzer | None = None,
        domain: str = "general",
        require_morphology_backend: bool = False,
    ) -> None:
        self._kb = kb
        self._analyzer = (
            analyzer if analyzer is not None else NullMorphologicalAnalyzer()
        )
        self._domain = domain
        self._require_morphology = require_morphology_backend
        self._variants_by_source: dict[str, list[str]] = {}
        for variant in kb.accepted_variants:
            if variant.domain in {"general", domain}:
                self._variants_by_source.setdefault(
                    variant.source_term.lower(), []
                ).append(variant.variant_hu)
        self._keep_en_by_term: dict[str, KeepEnglishEntry] = {
            entry.term.lower(): entry
            for entry in kb.keep_english
            if entry.domain in {"general", domain}
        }
        self._lemma_cache: dict[str, tuple[str, ...]] = {}

    def _lemmas_for(self, phrase: str) -> tuple[str, ...]:
        key = phrase.lower()
        if key not in self._lemma_cache:
            self._lemma_cache[key] = tuple(
                token.lemma for token in self._analyzer.analyze(phrase)
            )
        return self._lemma_cache[key]

    def _resolve_expected_hu(
        self,
        source_term: str,
        default_hu: str,
        source_lower: str,
        term_span: tuple[int, int] | None = None,
    ) -> str:
        """Apply the most specific matching context-sensitive domain override."""
        source_key = source_term.lower()
        contextual: str | None = None
        fallback: str | None = None
        for rule in self._kb.domain_rules:
            if rule.domain not in {"general", self._domain}:
                continue
            if rule.source_term.lower() != source_key:
                continue
            if rule.context_keywords:
                if contextual is None and _context_matches(
                    source_lower, rule.context_keywords, term_span=term_span
                ):
                    contextual = rule.preferred_hu
            elif fallback is None:
                fallback = rule.preferred_hu
        if contextual is not None:
            return contextual
        return fallback if fallback is not None else default_hu

    def validate_segment(
        self,
        segment_id: str,
        source_text: str,
        target_text: str,
        *,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]:
        issues: list[QualityIssue] = []
        source_lower = source_text.lower()
        target_tokens = self._analyzer.analyze(target_text)
        if self._require_morphology and not self._analyzer.available:
            issues.append(
                QualityIssue(
                    segment_id=segment_id,
                    category=Category.TERMINOLOGY,
                    subtype="morphology_backend_unavailable",
                    severity=Severity.MAJOR,
                    detector=Detector.DETERMINISTIC_RULE,
                    source_span="",
                    target_span="",
                    explanation="Required Hungarian morphological backend is unavailable.",
                    rule_id="TERM_MORPH_UNAVAILABLE",
                    document_revision=document_revision,
                    is_hard_gate=True,
                    is_repairable=False,
                )
            )
            return tuple(issues)

        # Stage 1 (contextual pre-check): high-precision false friends first.
        for false_friend in self._kb.false_friends:
            if false_friend.domain not in {"general", self._domain}:
                continue
            source_span = _find_english_term_span(source_text, false_friend.source_term)
            if source_span is None or not _context_matches(
                source_lower, false_friend.context_keywords, term_span=source_span
            ):
                continue
            target_span = _find_exact_phrase_span(
                target_text, false_friend.forbidden_hu
            )
            if target_span is None and self._analyzer.available:
                target_span = _find_lemma_sequence_span(
                    target_tokens, self._lemmas_for(false_friend.forbidden_hu)
                )
            if target_span is not None:
                issues.append(
                    QualityIssue(
                        segment_id=segment_id,
                        category=Category.TERMINOLOGY,
                        subtype="false_friend",
                        severity=Severity.MAJOR,
                        detector=Detector.MORPHOLOGICAL_VALIDATOR,
                        source_span=source_text[source_span[0] : source_span[1]],
                        target_span=target_text[target_span[0] : target_span[1]],
                        source_char_span=source_span,
                        target_char_span=target_span,
                        explanation=(
                            f"False friend '{false_friend.forbidden_hu}' used for "
                            f"'{false_friend.source_term}' in domain '{self._domain}'."
                        ),
                        suggested_fix=false_friend.preferred_hu,
                        confidence=0.98,
                        rule_id="TERM_FALSE_FRIEND",
                        document_revision=document_revision,
                        is_hard_gate=False,
                        is_repairable=True,
                    )
                )

        # Stages 2 -> 3 -> 4 -> 5: glossary compliance.
        for entry in self._kb.glossary:
            if entry.domain not in {"general", self._domain}:
                continue
            source_span = _find_english_term_span(source_text, entry.source_term)
            if source_span is None:
                continue
            expected_hu = self._resolve_expected_hu(
                entry.source_term, entry.canonical_hu, source_lower, term_span=source_span
            )
            if _find_exact_phrase_span(target_text, expected_hu) is not None:
                continue
            variants = self._variants_by_source.get(entry.source_term.lower(), ())
            if any(
                _find_exact_phrase_span(target_text, variant) is not None
                for variant in variants
            ):
                continue
            keep_english = self._keep_en_by_term.get(entry.source_term.lower())
            if keep_english is not None and _matches_keep_english(
                target_text, target_tokens, keep_english
            ):
                continue
            if self._analyzer.available:
                if (
                    _find_lemma_sequence_span(
                        target_tokens, self._lemmas_for(expected_hu)
                    )
                    is not None
                ):
                    continue
                if any(
                    _find_lemma_sequence_span(target_tokens, self._lemmas_for(variant))
                    is not None
                    for variant in variants
                ):
                    continue
            issues.append(
                QualityIssue(
                    segment_id=segment_id,
                    category=Category.TERMINOLOGY,
                    subtype="incorrect_domain_term",
                    severity=Severity.MAJOR,
                    detector=Detector.MORPHOLOGICAL_VALIDATOR,
                    source_span=source_text[source_span[0] : source_span[1]],
                    target_span="",
                    source_char_span=source_span,
                    target_char_span=None,
                    explanation=(
                        f"Expected Hungarian term '{expected_hu}' for "
                        f"'{entry.source_term}' was not found "
                        f"(morphological_backend={self._analyzer.available})."
                    ),
                    suggested_fix=expected_hu,
                    confidence=0.95 if self._analyzer.available else 0.70,
                    rule_id="TERM_GLOSSARY_MISS",
                    document_revision=document_revision,
                    is_hard_gate=False,
                    is_repairable=True,
                )
            )

        # Stage 6: DNT rules (term preservation, hyphenation, and a/az article).
        for dnt in self._kb.dnt_rules:
            if dnt.domain not in {"general", self._domain}:
                continue
            source_span = _find_english_term_span(source_text, dnt.src_pattern)
            if source_span is None:
                continue
            matches = _find_dnt_target_matches(target_text, target_tokens, dnt.src_pattern)
            if not matches:
                issues.append(
                    QualityIssue(
                        segment_id=segment_id,
                        category=Category.TERMINOLOGY,
                        subtype="dnt_violation",
                        severity=Severity.MAJOR,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span=source_text[source_span[0] : source_span[1]],
                        target_span="",
                        source_char_span=source_span,
                        target_char_span=None,
                        explanation=(
                            f"Do-Not-Translate term '{dnt.src_pattern}' must remain "
                            f"untranslated in domain '{self._domain}'."
                        ),
                        suggested_fix=dnt.src_pattern,
                        confidence=0.95,
                        rule_id="TERM_DNT_VIOLATION",
                        document_revision=document_revision,
                        is_hard_gate=False,
                        is_repairable=True,
                    )
                )
                continue
            term_len = len(dnt.src_pattern)
            for tgt_span, missing_hyphen in matches:
                surface = target_text[tgt_span[0] : tgt_span[1]]
                if dnt.hyphenate_suffix and missing_hyphen and len(surface) > term_len:
                    fixed = f"{surface[:term_len]}-{surface[term_len:]}"
                    issues.append(
                        QualityIssue(
                            segment_id=segment_id,
                            category=Category.TERMINOLOGY,
                            subtype="dnt_hyphen_missing",
                            severity=Severity.MINOR,
                            detector=Detector.MORPHOLOGICAL_VALIDATOR,
                            source_span=source_text[source_span[0] : source_span[1]],
                            target_span=surface,
                            source_char_span=source_span,
                            target_char_span=tgt_span,
                            explanation=(
                                f"DNT term '{dnt.src_pattern}' requires a hyphen before "
                                f"Hungarian suffixes (use '{fixed}')."
                            ),
                            suggested_fix=fixed,
                            confidence=0.92,
                            rule_id="TERM_DNT_HYPHEN_MISSING",
                            document_revision=document_revision,
                            is_hard_gate=False,
                            is_repairable=True,
                        )
                    )
                if dnt.article in {"a", "az"}:
                    prefix_match = _ARTICLE_BEFORE_RE.search(target_text[: tgt_span[0]])
                    if prefix_match is not None:
                        actual_art = prefix_match.group(1)
                        if actual_art.lower() != dnt.article:
                            expected_art = (
                                dnt.article.capitalize()
                                if actual_art[0].isupper()
                                else dnt.article
                            )
                            issues.append(
                                QualityIssue(
                                    segment_id=segment_id,
                                    category=Category.LINGUISTIC,
                                    subtype="dnt_article_mismatch",
                                    severity=Severity.MINOR,
                                    detector=Detector.DETERMINISTIC_RULE,
                                    source_span=source_text[source_span[0] : source_span[1]],
                                    target_span=target_text[prefix_match.start(1) : tgt_span[1]],
                                    source_char_span=source_span,
                                    target_char_span=(prefix_match.start(1), tgt_span[1]),
                                    explanation=(
                                        f"Use article '{expected_art}' (not '{actual_art}') "
                                        f"before '{dnt.src_pattern}'."
                                    ),
                                    suggested_fix=f"{expected_art} {surface}",
                                    confidence=0.95,
                                    rule_id="TERM_DNT_ARTICLE_MISMATCH",
                                    document_revision=document_revision,
                                    is_hard_gate=False,
                                    is_repairable=True,
                                )
                            )

        # Stage 7: Learned style / calque rules (optional trigger, regex or lemma match).
        if self._kb.style_rules:
            masked_target = mask_math_spans(target_text)
            masked_tokens: tuple[MorphologicalToken, ...] | None = None
            for style_rule in self._kb.style_rules:
                if style_rule.domain not in {"general", self._domain}:
                    continue
                if style_rule.trigger_pattern:
                    source_span = _find_exact_phrase_span(source_text, style_rule.trigger_pattern)
                    if source_span is None:
                        continue
                    src_span_text = source_text[source_span[0] : source_span[1]]
                else:
                    source_span = None
                    src_span_text = ""
                if style_rule.is_regex:
                    compiled = _compiled_style_regex(style_rule.bad_pattern)
                    if compiled is None:
                        continue
                    match = compiled.search(masked_target)
                    target_span = (match.start(), match.end()) if match is not None else None
                else:
                    target_span = _find_exact_phrase_span(masked_target, style_rule.bad_pattern)
                    if target_span is None and self._analyzer.available:
                        if masked_tokens is None:
                            masked_tokens = self._analyzer.analyze(masked_target)
                        target_span = _find_lemma_sequence_span(
                            masked_tokens,
                            self._lemmas_for(style_rule.bad_pattern),
                        )
                if target_span is None:
                    continue
                explanation = (
                    f"Avoid '{style_rule.bad_pattern}' for '{style_rule.trigger_pattern}'; "
                    f"prefer '{style_rule.preferred_pattern}'."
                    if style_rule.trigger_pattern
                    else f"Avoid '{style_rule.bad_pattern}'; prefer '{style_rule.preferred_pattern}'."
                )
                issues.append(
                    QualityIssue(
                        segment_id=segment_id,
                        category=Category.STYLE,
                        subtype="style_rule_violation",
                        severity=Severity.MINOR,
                        detector=Detector.DETERMINISTIC_RULE,
                        source_span=src_span_text,
                        target_span=target_text[target_span[0] : target_span[1]],
                        source_char_span=source_span,
                        target_char_span=target_span,
                        explanation=explanation,
                        suggested_fix=style_rule.preferred_pattern,
                        confidence=0.90,
                        rule_id="STYLE_RULE_VIOLATION",
                        document_revision=document_revision,
                        is_hard_gate=False,
                        is_repairable=True,
                    )
                )
        return tuple(issues)


__all__ = [
    "AcceptedVariantEntry",
    "DntRuleEntry",
    "DeterministicHungarianAnalyzer",
    "DomainRuleEntry",
    "FalseFriendEntry",
    "GlossaryEntry",
    "KeepEnglishEntry",
    "StyleRuleEntry",
    "MorphologicalAnalyzer",
    "MorphologicalToken",
    "NullMorphologicalAnalyzer",
    "TerminologyKnowledgeBase",
    "TerminologyValidator",
    "_english_term_variants",
    "_find_english_term_span",
    "_find_exact_phrase_span",
    "_find_lemma_sequence_span",
    "_is_keep_english_inflection",
]
