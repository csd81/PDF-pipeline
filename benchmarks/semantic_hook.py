"""SegmentValidatorHook adapter bridging p0_core.semantic_qa into p0_core.quality."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from p0_core.quality.models import Category, Detector, QualityIssue, Severity
from p0_core.semantic_qa import evaluate_semantic_qa

_HEURISTIC_CODES = frozenset({
    "semantic_negation_mismatch",
    "semantic_length_truncation",
    "semantic_length_expansion",
    "untranslated_source_copy",
})

_CATEGORY_MAP: dict[str, Category] = {
    "accuracy": Category.ACCURACY,
    "polarity": Category.ACCURACY,
    "omission": Category.ACCURACY,
    "addition": Category.ACCURACY,
    "mistranslation": Category.ACCURACY,
    "terminology": Category.TERMINOLOGY,
    "math": Category.MATHEMATICS,
    "mathematics": Category.MATHEMATICS,
    "fluency": Category.LINGUISTIC,
    "linguistic": Category.LINGUISTIC,
    "style": Category.STYLE,
    "structure": Category.STRUCTURE,
}

_SEVERITY_MAP: dict[str, Severity] = {
    "critical": Severity.CRITICAL,
    "major": Severity.MAJOR,
    "minor": Severity.MINOR,
    "neutral": Severity.NEUTRAL,
}


class SemanticQAHook:
    """Adapter exposing p0_core.semantic_qa.evaluate_semantic_qa as a SegmentValidatorHook."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        source_language: str = "en",
        target_language: str = "hu",
        use_strong_detector: bool = False,
    ) -> None:
        self._config = dict(config or {})
        self._source_language = source_language
        self._target_language = target_language
        self._llm_detector = (
            Detector.STRONG_REASONING_JUDGE
            if use_strong_detector
            else Detector.ECONOMICAL_LLM_JUDGE
        )

    def validate_segment(
        self,
        segment_id: str,
        source_text: str,
        target_text: str,
        *,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]:
        sem = evaluate_semantic_qa(
            [
                {
                    "segment_id": segment_id,
                    "source_text": source_text,
                    "target_text": target_text,
                }
            ],
            source_language=self._source_language,
            target_language=self._target_language,
            config=self._config,
        )
        issues: list[QualityIssue] = []
        for raw in sem.get("issues") or ():
            if not isinstance(raw, Mapping):
                continue
            code = str(raw.get("code") or "semantic_issue")
            if code == "semantic_evaluator_missing":
                continue
            detector = (
                Detector.DETERMINISTIC_RULE
                if code in _HEURISTIC_CODES
                else self._llm_detector
            )
            raw_cat = str(raw.get("category") or "").strip().casefold()
            category = _CATEGORY_MAP.get(raw_cat, Category.ACCURACY)
            raw_sev = str(raw.get("severity") or "").strip().casefold()
            if code in {"semantic_evaluator_invalid", "semantic_evaluator_failed"}:
                severity = Severity.CRITICAL
            elif raw_sev in _SEVERITY_MAP:
                severity = _SEVERITY_MAP[raw_sev]
            else:
                severity = Severity.MAJOR
            explanation = str(
                raw.get("message")
                or raw.get("suggestion")
                or f"Semantic QA flagged {code}"
            )
            issues.append(
                QualityIssue(
                    segment_id=segment_id,
                    category=category,
                    subtype=code,
                    severity=severity,
                    detector=detector,
                    source_span=str(raw.get("source_span") or ""),
                    target_span=str(raw.get("target_span") or ""),
                    explanation=explanation,
                    rule_id=code.upper(),
                    document_revision=document_revision,
                    is_hard_gate=False,
                    is_repairable=True,
                )
            )
        return tuple(issues)
