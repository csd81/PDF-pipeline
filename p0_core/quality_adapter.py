"""Adapter between the shared MTQA ``p0_core.quality`` package and pipeline gates.

The quality package returns rich ``QualityReport`` records; the pipeline requires
fail-closed gate reports with flat issue dicts. This module maps hard/terminology
and linguistic findings into pipeline issues. PDF layout adaptation lives in
``p0_core.layout_adapter``, and terminology table loading lives in
``p0_core.terminology_loader``.

Hungarian-target specific validators (terminology, linguistic/register, and the
en->hu structural locale checks) are enabled only for ``target_language == "hu"``
(en->hu locale pair for structural checks). Other directions still receive
language-agnostic mathematical validation here; numeric, protected-token and
named-entity checks are enforced by the phase validators for every language pair.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from typing import Any

from p0_core.gates import QAReport, evaluator_verdict_failure
from p0_core.phase_contract import resolve_resource_limits
from p0_core.pre_translation import extract_named_entities, extract_protected_tokens
from p0_core.quality import (
    Category,
    ChapterConsistencyAnalyzer,
    Detector,
    DeterministicHungarianAnalyzer,
    HuSpaCyAnalyzer,
    LinguisticValidator,
    MathValidator,
    MorphologicalAnalyzer,
    QualityEvaluator,
    QualityIssue,
    QualityPolicy,
    Register,
    RegisterPolicy,
    Severity,
    StructuralValidator,
    TerminologyValidator,
)
from p0_core.terminology_loader import (  # noqa: F401 - re-export
    _DEFAULT_KB_DIR,
    DEFAULT_KB_DIR,
    _kb_dir,
    _knowledge_base,
    kb_dir,
    load_knowledge_base,
    terminology_hints,
    terminology_input_files,
)
from p0_core.usage_tracker import run_bounded


class _GenericLinguisticValidator:
    """Language-agnostic baseline linguistic/register checks for non-Hungarian targets."""

    _CONTRACTIONS = re.compile(
        r"\b(?:can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|"
        r"haven't|hasn't|hadn't|shouldn't|couldn't|wouldn't|it's|we're|they're|i'm|you're)\b",
        re.IGNORECASE,
    )
    _EXCESS_PUNCT = re.compile(r"[!?]{3,}")

    def __init__(self, register: str = "academic", target_language: str = "") -> None:
        self.register = str(register or "academic").casefold()
        self.target_language = str(target_language or "").casefold()

    @staticmethod
    def _translatable_text(text: str) -> str:
        masked = str(text or "")
        for token in sorted(
            (item["token"] for item in extract_protected_tokens(masked)),
            key=len, reverse=True,
        ):
            masked = masked.replace(token, " ")
        for entity in sorted(extract_named_entities(masked), key=len, reverse=True):
            masked = masked.replace(entity, " ")
        # Count only prose-like words; capitalized proper-noun candidates are
        # deliberately excluded from the "untouched copy" evidence.
        words = [word for word in re.findall(r"[^\W\d_]+", masked) if word[:1].islower()]
        return " ".join(words)

    def validate_segment(self, segment_id: str, source_text: str, target_text: str, *,
                         document_revision: str | None = None) -> tuple[QualityIssue, ...]:
        issues: list[QualityIssue] = []
        src = " ".join(str(source_text or "").split())
        tgt = " ".join(str(target_text or "").split())
        src_cmp = self._translatable_text(src)
        tgt_cmp = self._translatable_text(tgt)
        if (
            len(src_cmp) >= 20
            and src_cmp.casefold() == tgt_cmp.casefold()
            and len(re.findall(r"[^\W\d_]{3,}", src_cmp)) >= 3
        ):
            issues.append(QualityIssue(
                segment_id=segment_id, category=Category.LINGUISTIC,
                subtype="untranslated_copy", severity=Severity.MAJOR,
                detector=Detector.DETERMINISTIC_RULE, source_span=src[:120], target_span=tgt[:120],
                explanation="Target segment is an unchanged copy of the source text.",
                rule_id="LING_UNTRANSLATED_COPY", document_revision=document_revision,
                is_hard_gate=True, is_repairable=True,
            ))
        if self._EXCESS_PUNCT.search(tgt):
            issues.append(QualityIssue(
                segment_id=segment_id, category=Category.STYLE,
                subtype="excessive_punctuation", severity=Severity.MAJOR,
                detector=Detector.DETERMINISTIC_RULE, source_span="", target_span=tgt[:120],
                explanation="Target segment contains excessive punctuation.",
                rule_id="LING_EXCESSIVE_PUNCTUATION", document_revision=document_revision,
                is_hard_gate=True, is_repairable=True,
            ))
        if self.target_language == "en" and self.register in {"academic", "academic_impersonal", "formal"}:
            match = self._CONTRACTIONS.search(tgt)
            if match:
                issues.append(QualityIssue(
                    segment_id=segment_id, category=Category.LINGUISTIC,
                    subtype="informal_register", severity=Severity.MAJOR,
                    detector=Detector.DETERMINISTIC_RULE, source_span="",
                    target_span=tgt[max(0, match.start() - 30):match.end() + 30],
                    explanation=f"Informal contraction '{match.group(0)}' is not allowed in academic register.",
                    rule_id="LING_INFORMAL_REGISTER", document_revision=document_revision,
                    is_hard_gate=True, is_repairable=True,
                ))
        return tuple(issues)


def run_custom_evaluators(
    doc: Mapping[str, Any] | dict[str, Any],
    config: Mapping[str, Any],
    keys: tuple[str, ...],
) -> tuple[list[dict[str, Any]], bool]:
    """Run configured evaluator callables and normalize their verdicts.

    An explicit failure verdict is always preserved, even when the evaluator
    returns no issues or only issue records that a downstream filter ignores.
    """
    issues: list[dict[str, Any]] = []
    passed = True
    for key in keys:
        qa_fn = config.get(key)
        if not callable(qa_fn):
            continue
        report = QAReport.from_value(qa_fn(dict(doc))).to_dict()
        custom_issues = list(report.get("issues") or [])
        issues.extend(custom_issues)
        verdict_failure = evaluator_verdict_failure(report)
        rejected = verdict_failure is not None or report.get("passed") is not True
        if rejected:
            passed = False
            if not custom_issues:
                code = f"{key}_invalid_verdict" if verdict_failure == "invalid" else f"{key}_failed"
                issues.append({"code": code})
    return issues, passed


def _register_policy(config: dict[str, Any]) -> RegisterPolicy:
    style = config.get("style") if isinstance(config.get("style"), dict) else {}
    register = str(config.get("register") or style.get("register") or "academic").strip().casefold()
    if register in {"informal_singular", "tegezes", "udl"}:
        return RegisterPolicy.for_informal_textbook()
    if register in {"preserve_source", "source"}:
        return RegisterPolicy.for_preserve_source()
    if register in {"academic_impersonal", "impersonal"}:
        return RegisterPolicy(register=Register.ACADEMIC_IMPERSONAL, allow_impersonal=True)
    if register in {"formal_singular", "magazas"}:
        return RegisterPolicy(register=Register.FORMAL_SINGULAR, allow_impersonal=True, allow_formal_singular=True)
    return RegisterPolicy()


def _build_quality_evaluator(
    config: dict[str, Any],
    *,
    source_language: str,
    target_language: str,
    include_linguistic: bool,
    include_terminology: bool,
    include_consistency: bool,
) -> QualityEvaluator:
    en_hu = source_language == "en" and target_language == "hu"
    if en_hu:
        structural = StructuralValidator()
    else:
        structural = StructuralValidator(
            check_cross_references=(source_language == "hu" and target_language == "en"),
            check_numbers_and_units=(source_language == "hu" and target_language == "en"),
            source_locale=source_language,
            target_locale=target_language,
        )
    style = config.get("style") if isinstance(config.get("style"), dict) else {}
    domain = str(config.get("terminology_domain") or style.get("domain") or "ml")
    terminology = None
    consistency = None
    if include_terminology and target_language == "hu":
        kb = load_knowledge_base(config)
        analyzer, _analyzer_id = _configured_hungarian_analyzer(config)
        terminology = TerminologyValidator(kb, analyzer=analyzer, domain=domain)
        if include_consistency:
            consistency = ChapterConsistencyAnalyzer(kb, analyzer=analyzer, domain=domain)
    extra: tuple[Any, ...] = ()
    if include_linguistic and target_language == "hu":
        extra = (LinguisticValidator(_register_policy(config)),)
    elif include_linguistic:
        register = str(config.get("register") or style.get("register") or "academic")
        extra = (_GenericLinguisticValidator(register, target_language),)
    return QualityEvaluator(
        QualityPolicy(),
        structural=structural,
        math_validator=MathValidator(),
        terminology=terminology,
        consistency=consistency,
        extra_segment_validators=extra,
    )


@functools.lru_cache(maxsize=8)
def resolve_hungarian_analyzer(
    mode: str = "auto",
    model_name: str = "hu_core_news_lg",
) -> tuple[MorphologicalAnalyzer, str]:
    """Resolve and cache the Hungarian morphological analyzer for production QA."""
    normalized = str(mode or "auto").strip().lower()
    if normalized == "deterministic":
        return DeterministicHungarianAnalyzer(), "deterministic"
    if normalized == "huspacy":
        analyzer = HuSpaCyAnalyzer(model_name=model_name)
        if not analyzer.available:
            raise RuntimeError(
                f"HuSpaCy analyzer requested (model={model_name!r}) but unavailable."
            )
        return analyzer, f"huspacy:{model_name}"
    if normalized == "auto":
        analyzer = HuSpaCyAnalyzer(model_name=model_name)
        if analyzer.available:
            return analyzer, f"huspacy:{model_name}"
        return DeterministicHungarianAnalyzer(), "deterministic"
    raise ValueError(
        f"Unsupported hungarian_analyzer mode {mode!r}; expected 'auto', 'huspacy', or 'deterministic'."
    )


def _configured_hungarian_analyzer(config: Mapping[str, Any]) -> tuple[MorphologicalAnalyzer, str]:
    mode = str(config.get("hungarian_analyzer") or "auto")
    model_name = str(config.get("huspacy_model") or "hu_core_news_lg")
    return resolve_hungarian_analyzer(mode, model_name)


def _run_quality(
    segments: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    source_language: str,
    target_language: str,
    include_linguistic: bool,
    include_terminology: bool,
) -> Any:
    source: dict[str, str] = {}
    target: dict[str, str] = {}
    ordered_ids: list[str] = []
    for seg in segments:
        sid = str(seg.get("segment_id") or "")
        if not sid:
            continue
        if sid not in source:
            ordered_ids.append(sid)
        source[sid] = str(seg.get("source_text") or "")
        target[sid] = str(seg.get("target_text") or "")
    if not source:
        return None

    revision = str(config.get("run_id") or "live")
    cpu_workers = resolve_resource_limits(config)["cpu"]

    # Small batches execute inline to avoid thread-pool overhead.
    if cpu_workers <= 1 or len(ordered_ids) < 8:
        evaluator = _build_quality_evaluator(
            config,
            source_language=source_language,
            target_language=target_language,
            include_linguistic=include_linguistic,
            include_terminology=include_terminology,
            include_consistency=True,
        )
        return evaluator.evaluate_chapter(
            document_id="pipeline",
            document_revision=revision,
            source_segments=source,
            target_segments=target,
        )

    worker_count = min(cpu_workers, len(ordered_ids))
    chunk_size = (len(ordered_ids) + worker_count - 1) // worker_count
    chunks = [
        ordered_ids[start : start + chunk_size]
        for start in range(0, len(ordered_ids), chunk_size)
    ]

    def _eval_chunk(chunk_ids: list[str]) -> Any:
        evaluator = _build_quality_evaluator(
            config,
            source_language=source_language,
            target_language=target_language,
            include_linguistic=include_linguistic,
            include_terminology=include_terminology,
            include_consistency=False,
        )
        return evaluator.evaluate_chapter(
            document_id="pipeline",
            document_revision=revision,
            source_segments={sid: source[sid] for sid in chunk_ids},
            target_segments={sid: target[sid] for sid in chunk_ids},
        )

    chunk_results = run_bounded(_eval_chunk, chunks, worker_count)
    merged_issues = [
        issue for result in chunk_results for issue in result.report.issues
    ]
    validation_complete = all(result.report.validation_complete for result in chunk_results)

    if include_terminology and target_language == "hu":
        style = config.get("style") if isinstance(config.get("style"), dict) else {}
        domain = str(config.get("terminology_domain") or style.get("domain") or "ml")
        kb = load_knowledge_base(config)
        analyzer, _analyzer_id = _configured_hungarian_analyzer(config)
        consistency = ChapterConsistencyAnalyzer(
            kb, analyzer=analyzer, domain=domain,
        )
        paired = {sid: (source[sid], target[sid]) for sid in ordered_ids if source[sid].strip() and target[sid].strip()}
        consistency_res = consistency.analyze_chapter(paired, document_revision=revision)
        if consistency_res.issues:
            from p0_core.quality.deduplication import deduplicate_issues
            raw_all: list[Any] = []
            for merged in merged_issues:
                raw_all.append(merged.primary)
                raw_all.extend(merged.supporting)
            raw_all.extend(consistency_res.issues)
            merged_issues = list(deduplicate_issues(raw_all, QualityPolicy()))
    merged_issues.sort(key=lambda merged: str(merged.primary.segment_id or ""))

    from types import SimpleNamespace
    return SimpleNamespace(
        report=SimpleNamespace(
            issues=tuple(merged_issues),
            validation_complete=validation_complete,
        )
    )

def _issue_dict(issue: Any, segment_ids: set[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "code": issue.rule_id or issue.subtype,
        "source": "quality",
        "category": issue.category.value,
        "subtype": issue.subtype,
        "severity": issue.severity.value,
        "hard_gate": bool(issue.is_hard_gate),
        "message": issue.explanation,
    }
    seg_id = str(issue.segment_id or "")
    if seg_id in segment_ids:
        payload["id"] = seg_id
    return payload


def quality_hard_issues(
    segments: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    *,
    source_language: str = "en",
    target_language: str = "hu",
    decisions: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic quality hard gates and return pipeline issue dicts."""
    cfg = dict(config or {})
    result = _run_quality(
        segments, cfg, source_language=source_language, target_language=target_language,
        include_linguistic=False, include_terminology=True,
    )
    if result is None:
        return []
    segment_ids = {str(s.get("segment_id")) for s in segments if s.get("segment_id")}
    override_ids = set((decisions or {}).keys())
    issues: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for merged in result.report.issues:
        primary = merged.primary
        if primary.category is Category.TERMINOLOGY and primary.segment_id in override_ids:
            continue
        if not (primary.is_hard_gate or primary.category in {Category.MATHEMATICS, Category.TERMINOLOGY}):
            continue
        payload = _issue_dict(primary, segment_ids)
        key = (payload["code"], payload.get("id"), primary.subtype, primary.target_span[:60])
        if key not in seen:
            seen.add(key)
            issues.append(payload)
    if not result.report.validation_complete:
        issues.append({"code": "QUALITY_VALIDATION_INCOMPLETE", "source": "quality"})
    return issues


def quality_qa_issues(
    segments: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    *,
    source_language: str = "en",
    target_language: str = "hu",
) -> list[dict[str, Any]]:
    """Run linguistic/register quality checks (Hungarian target) for proofreading QA."""
    cfg = dict(config or {})
    result = _run_quality(
        segments, cfg, source_language=source_language, target_language=target_language,
        include_linguistic=True, include_terminology=False,
    )
    if result is None:
        return []
    segment_ids = {str(s.get("segment_id")) for s in segments if s.get("segment_id")}
    issues: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for merged in result.report.issues:
        primary = merged.primary
        if primary.category not in {Category.LINGUISTIC, Category.STYLE}:
            continue
        if primary.severity is Severity.NEUTRAL:
            continue
        payload = _issue_dict(primary, segment_ids)
        key = (payload["code"], payload.get("id"), primary.target_span[:60])
        if key not in seen:
            seen.add(key)
            issues.append(payload)
    if include_linguistic_register_validation(target_language):
        triples = [
            (str(seg.get("segment_id") or ""), str(seg.get("source_text") or ""),
             str(seg.get("target_text") or ""))
            for seg in segments if str(seg.get("segment_id") or "")
        ]
        if triples:
            validator = LinguisticValidator(_register_policy(cfg))
            document_issues = validator.validate_segments(
                triples, document_revision=str(cfg.get("run_id") or "live"),
            )
            for issue in document_issues:
                if issue.rule_id != "LING_REGISTER_DOC_MIXED":
                    continue
                payload = _issue_dict(issue, segment_ids)
                key = (payload["code"], payload.get("id"), issue.target_span[:60])
                if key not in seen:
                    seen.add(key)
                    issues.append(payload)
    return issues


def include_linguistic_register_validation(target_language: str) -> bool:
    return str(target_language or "").strip().lower() == "hu"


__all__ = [
    "quality_hard_issues",
    "quality_qa_issues",
    "resolve_hungarian_analyzer",
    "terminology_input_files",
]
