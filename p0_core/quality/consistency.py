"""Chapter-level Hungarian terminology consistency analysis.

Builds a canonical term map from observed glossary/variant/keep-English
realizations, flags inconsistent forms and missing tracked terms, and exposes
the canonical map for repair prompts and MQM context.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from p0_core.quality.models import Category, Detector, QualityIssue, Severity
from p0_core.quality.terminology import (
    KeepEnglishEntry,
    NullMorphologicalAnalyzer,
    MorphologicalAnalyzer,
    MorphologicalToken,
    TerminologyKnowledgeBase,
    _find_english_term_span,
    _find_exact_phrase_span,
    _find_lemma_sequence_span,
    _is_keep_english_inflection,
)


@dataclass(frozen=True, slots=True)
class TermOccurrence:
    """Single observed Hungarian realization of a tracked English source term."""

    segment_id: str
    source_term: str
    matched_form: str
    surface_text: str
    source_char_span: tuple[int, int]
    target_char_span: tuple[int, int]


@dataclass(frozen=True, slots=True)
class TermConsistencySummary:
    """Chapter-level usage breakdown for one English source term."""

    source_term: str
    chapter_canonical: str
    glossary_canonical: str
    counts_by_form: tuple[tuple[str, int], ...]
    total_occurrences: int
    consistent_occurrences: int

    @property
    def is_consistent(self) -> bool:
        return len(self.counts_by_form) <= 1


@dataclass(frozen=True, slots=True)
class ChapterConsistencyResult:
    """Chapter canonical term map, inconsistency issues, and diagnostic consistency rate."""

    canonical_term_map: tuple[tuple[str, str], ...]
    term_summaries: tuple[TermConsistencySummary, ...]
    issues: tuple[QualityIssue, ...]
    consistency_ratio: float

    def as_prompt_dict(self) -> dict[str, str]:
        """Return {source_term: chapter_canonical_hu} for injection into repair prompts."""
        return dict(self.canonical_term_map)


def _find_keep_english_span(
    target_text: str,
    tokens: Sequence[MorphologicalToken],
    entry: KeepEnglishEntry,
) -> tuple[int, int] | None:
    exact = _find_exact_phrase_span(target_text, entry.term)
    if exact is not None:
        return exact
    if not entry.allow_hungarian_inflection:
        return None
    term_lower = entry.term.lower()
    for token in tokens:
        if token.lemma == term_lower:
            return (token.start, token.end)
        if _is_keep_english_inflection(token.text.lower(), term_lower):
            return (token.start, token.end)
    return None


class ChapterConsistencyAnalyzer:
    """Builds a chapter-level canonical term map and flags inconsistent Hungarian translations."""

    def __init__(
        self,
        kb: TerminologyKnowledgeBase,
        *,
        analyzer: MorphologicalAnalyzer | None = None,
        domain: str = "general",
        prefer_glossary_canonical: bool = True,
        inconsistency_severity: Severity = Severity.MINOR,
        missing_term_severity: Severity = Severity.MAJOR,
        flag_missing_terms: bool = False,
    ) -> None:
        self._kb = kb
        self._analyzer = (
            analyzer if analyzer is not None else NullMorphologicalAnalyzer()
        )
        self._domain = domain
        self._prefer_glossary_canonical = prefer_glossary_canonical
        self._inconsistency_severity = inconsistency_severity
        self._missing_term_severity = missing_term_severity
        self._flag_missing_terms = flag_missing_terms
        self._glossary_by_source: dict[str, str] = {}
        for entry in kb.glossary:
            if entry.domain in {"general", domain}:
                self._glossary_by_source[entry.source_term.lower()] = entry.canonical_hu
        self._variants_by_source: dict[str, list[str]] = defaultdict(list)
        for variant in kb.accepted_variants:
            if variant.domain in {"general", domain}:
                self._variants_by_source[variant.source_term.lower()].append(
                    variant.variant_hu
                )
        self._keep_en_by_source: dict[str, KeepEnglishEntry] = {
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

    def _candidate_forms_for(self, source_term_lower: str) -> list[str]:
        forms: list[str] = []
        canonical = self._glossary_by_source.get(source_term_lower)
        if canonical:
            forms.append(canonical)
        for variant in self._variants_by_source.get(source_term_lower, ()):
            if variant not in forms:
                forms.append(variant)
        return forms

    def _match_realization(
        self,
        source_term_lower: str,
        target_text: str,
        target_tokens: Sequence[MorphologicalToken],
    ) -> tuple[str, tuple[int, int]] | None:
        """Identify which known Hungarian (or permitted English) form appears in target_text."""
        candidates = self._candidate_forms_for(source_term_lower)
        # Prefer longer phrases first so "eltolási paraméter" matches before "eltolás".
        for form in sorted(candidates, key=len, reverse=True):
            span = _find_exact_phrase_span(target_text, form)
            if span is not None:
                return form, span
            if self._analyzer.available:
                span = _find_lemma_sequence_span(target_tokens, self._lemmas_for(form))
                if span is not None:
                    return form, span
        keep_en = self._keep_en_by_source.get(source_term_lower)
        if keep_en is not None:
            span = _find_keep_english_span(target_text, target_tokens, keep_en)
            if span is not None:
                return keep_en.term, span
        return None

    def _select_chapter_canonical(
        self,
        source_term_lower: str,
        counts: Counter[str],
    ) -> str:
        glossary_canonical = self._glossary_by_source.get(source_term_lower, "")
        if (
            self._prefer_glossary_canonical
            and glossary_canonical
            and counts.get(glossary_canonical, 0) > 0
        ):
            return glossary_canonical
        # Majority vote; deterministic tie-break by alphabetical order.
        return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]

    def _fallback_canonical(self, source_term_lower: str) -> str:
        canonical = self._glossary_by_source.get(source_term_lower)
        if canonical:
            return canonical
        keep_en = self._keep_en_by_source.get(source_term_lower)
        if keep_en is not None:
            return keep_en.term
        return source_term_lower

    def analyze_chapter(
        self,
        segments: Mapping[str, tuple[str, str]],
        *,
        document_revision: str | None = None,
    ) -> ChapterConsistencyResult:
        """Analyze all (source_text, target_text) pairs in a chapter.

        Args:
            segments: Mapping of segment_id -> (source_text, target_text).
            document_revision: Optional immutable revision identifier for QualityIssue.
        """
        tracked_terms = sorted(
            set(self._glossary_by_source.keys()) | set(self._keep_en_by_source.keys())
        )
        occurrences_by_term: dict[str, list[TermOccurrence]] = defaultdict(list)
        missing_by_term: dict[str, list[tuple[str, str, tuple[int, int]]]] = (
            defaultdict(list)
        )
        for segment_id in sorted(segments):
            source_text, target_text = segments[segment_id]
            target_tokens = self._analyzer.analyze(target_text)
            for source_term in tracked_terms:
                src_span = _find_english_term_span(source_text, source_term)
                if src_span is None:
                    continue
                matched = self._match_realization(
                    source_term, target_text, target_tokens
                )
                if matched is None:
                    if self._flag_missing_terms:
                        missing_by_term[source_term].append(
                            (
                                segment_id,
                                source_text[src_span[0] : src_span[1]],
                                src_span,
                            )
                        )
                    continue
                matched_form, tgt_span = matched
                occurrences_by_term[source_term].append(
                    TermOccurrence(
                        segment_id=segment_id,
                        source_term=source_term,
                        matched_form=matched_form,
                        surface_text=target_text[tgt_span[0] : tgt_span[1]],
                        source_char_span=src_span,
                        target_char_span=tgt_span,
                    )
                )

        canonical_lookup: dict[str, str] = {}
        summary_lookup: dict[str, TermConsistencySummary] = {}
        issues: list[QualityIssue] = []
        total_tracked = 0
        total_consistent = 0

        for source_term in sorted(occurrences_by_term):
            occurrences = occurrences_by_term[source_term]
            counts = Counter(item.matched_form for item in occurrences)
            chapter_canonical = self._select_chapter_canonical(source_term, counts)
            glossary_canonical = self._glossary_by_source.get(
                source_term, chapter_canonical
            )
            consistent_count = counts[chapter_canonical]
            total_tracked += len(occurrences)
            total_consistent += consistent_count
            canonical_lookup[source_term] = chapter_canonical
            summary_lookup[source_term] = TermConsistencySummary(
                source_term=source_term,
                chapter_canonical=chapter_canonical,
                glossary_canonical=glossary_canonical,
                counts_by_form=tuple(
                    sorted(counts.items(), key=lambda item: (-item[1], item[0]))
                ),
                total_occurrences=len(occurrences),
                consistent_occurrences=consistent_count,
            )
            if len(counts) <= 1:
                continue
            for occurrence in occurrences:
                if occurrence.matched_form == chapter_canonical:
                    continue
                issues.append(
                    QualityIssue(
                        segment_id=occurrence.segment_id,
                        category=Category.TERMINOLOGY,
                        subtype="inconsistent_translation",
                        severity=self._inconsistency_severity,
                        detector=Detector.MORPHOLOGICAL_VALIDATOR,
                        source_span=occurrence.source_term,
                        target_span=occurrence.surface_text,
                        source_char_span=occurrence.source_char_span,
                        target_char_span=occurrence.target_char_span,
                        explanation=(
                            f"Inconsistent translation of '{occurrence.source_term}': "
                            f"used '{occurrence.matched_form}', but chapter canonical "
                            f"term is '{chapter_canonical}' "
                            f"({consistent_count}/{len(occurrences)} occurrences)."
                        ),
                        suggested_fix=chapter_canonical,
                        confidence=0.95 if self._analyzer.available else 0.80,
                        rule_id="TERM_CHAPTER_INCONSISTENCY",
                        document_revision=document_revision,
                        is_hard_gate=False,
                        is_repairable=True,
                    )
                )

        for source_term in sorted(missing_by_term):
            chapter_canonical = canonical_lookup.get(source_term)
            if chapter_canonical is None:
                chapter_canonical = self._fallback_canonical(source_term)
                canonical_lookup[source_term] = chapter_canonical
            for segment_id, source_surface, src_span in missing_by_term[source_term]:
                issues.append(
                    QualityIssue(
                        segment_id=segment_id,
                        category=Category.TERMINOLOGY,
                        subtype="missing_term",
                        severity=self._missing_term_severity,
                        detector=Detector.MORPHOLOGICAL_VALIDATOR,
                        source_span=source_surface,
                        target_span="",
                        source_char_span=src_span,
                        target_char_span=None,
                        explanation=(
                            f"Missing realization of '{source_surface}': expected "
                            f"chapter canonical term '{chapter_canonical}'."
                        ),
                        suggested_fix=chapter_canonical,
                        confidence=0.95 if self._analyzer.available else 0.70,
                        rule_id="TERM_CHAPTER_MISSING",
                        document_revision=document_revision,
                        is_hard_gate=False,
                        is_repairable=True,
                    )
                )

        canonical_term_map = tuple(sorted(canonical_lookup.items()))
        term_summaries = tuple(
            summary_lookup[source_term] for source_term in sorted(summary_lookup)
        )
        consistency_ratio = (
            total_consistent / total_tracked if total_tracked > 0 else 1.0
        )
        return ChapterConsistencyResult(
            canonical_term_map=canonical_term_map,
            term_summaries=term_summaries,
            issues=tuple(issues),
            consistency_ratio=round(consistency_ratio, 4),
        )
