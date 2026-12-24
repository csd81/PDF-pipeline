"""Thin DIP adapter bridging benchmark cases to p0_core.quality and optional semantic/repair hooks."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from benchmarks.cache import BenchmarkCache, compute_cache_key
from benchmarks.schema import (
    BenchmarkCase,
    CaseRunResult,
    RecordedIssue,
    RepairOutcome,
    to_coarse_decision,
)
from benchmarks.semantic_hook import SemanticQAHook
from p0_core.quality import (
    ChapterConsistencyAnalyzer,
    LinguisticValidator,
    MathValidator,
    MorphologicalAnalyzer,
    QualityEvaluator,
    QualityIssue,
    QualityPolicy,
    Register,
    RegisterPolicy,
    SegmentValidatorHook,
    StructuralValidator,
    TerminologyValidator,
)
from p0_core.quality.evaluator import count_source_words
from p0_core.quality.models import MergedQualityIssue
from p0_core.quality.policy import policy_digest
from p0_core.quality_adapter import resolve_hungarian_analyzer as _resolve_analyzer
from p0_core.terminology_loader import load_knowledge_base


def resolve_hungarian_analyzer(
    backend: str = "auto",
    model_name: str = "hu_core_news_lg",
) -> tuple[MorphologicalAnalyzer, str]:
    """Resolve and cache the Hungarian analyzer via the shared production resolver.

    ``backend`` is one of ``auto`` (try HuSpaCy, fall back to deterministic),
    ``huspacy`` (require HuSpaCy), or ``deterministic`` (offline suffix stripper).
    Returns ``(analyzer, analyzer_id)`` where ``analyzer_id`` is safe for cache keys.
    """
    return _resolve_analyzer(str(backend or "auto"), model_name)


class RepairHook(Protocol):
    """Optional callable that proposes a repaired Hungarian target given a case and its issues."""

    def __call__(
        self,
        case: BenchmarkCase,
        issues: tuple[RecordedIssue, ...],
    ) -> str | None: ...


def _resolve_register_policy(register: str) -> RegisterPolicy:
    reg = str(register or "academic").strip().casefold()
    if reg in {"informal_singular", "tegezes", "udl"}:
        return RegisterPolicy.for_informal_textbook()
    if reg in {"preserve_source", "source"}:
        return RegisterPolicy.for_preserve_source()
    if reg in {"academic_impersonal", "impersonal"}:
        return RegisterPolicy(register=Register.ACADEMIC_IMPERSONAL, allow_impersonal=True)
    if reg in {"formal_singular", "magazas"}:
        return RegisterPolicy(
            register=Register.FORMAL_SINGULAR,
            allow_impersonal=True,
            allow_formal_singular=True,
        )
    return RegisterPolicy()


def _to_recorded(issue: MergedQualityIssue | QualityIssue) -> RecordedIssue:
    primary = issue.primary if isinstance(issue, MergedQualityIssue) else issue
    return RecordedIssue(
        segment_id=primary.segment_id,
        category=primary.category.value,
        subtype=primary.subtype,
        severity=primary.severity.value,
        detector=primary.detector.value,
        source_span=primary.source_span,
        target_span=primary.target_span,
        explanation=primary.explanation,
        rule_id=primary.rule_id,
        is_hard_gate=primary.is_hard_gate,
        is_repairable=primary.is_repairable,
    )


class QualityEngineAdapter:
    """Runs BenchmarkCase instances through p0_core.quality.QualityEvaluator."""

    def __init__(
        self,
        *,
        policy: QualityPolicy | None = None,
        config: Mapping[str, Any] | None = None,
        semantic_hooks: tuple[SegmentValidatorHook, ...] = (),
        repair_hook: RepairHook | None = None,
        cache: BenchmarkCache | None = None,
        model_id: str = "deterministic",
        prompt_hash: str = "none",
        analyzer_backend: str = "auto",
        huspacy_model: str = "hu_core_news_lg",
    ) -> None:
        self._policy = policy or QualityPolicy()
        self._config = dict(config or {})
        self._semantic_hooks = semantic_hooks
        self._repair_hook = repair_hook
        self._cache = cache
        self._model_id = model_id
        self._prompt_hash = prompt_hash
        self._kb = load_knowledge_base(self._config)
        self._analyzer, self._analyzer_id = resolve_hungarian_analyzer(
            backend=analyzer_backend,
            model_name=huspacy_model,
        )

    @property
    def policy(self) -> QualityPolicy:
        return self._policy

    @property
    def policy_digest(self) -> str:
        return policy_digest(self._policy)

    @property
    def analyzer_id(self) -> str:
        return self._analyzer_id

    def _build_evaluator(self, case: BenchmarkCase, *, mode: str) -> QualityEvaluator:
        domain = case.domain or "ml"
        terminology = TerminologyValidator(self._kb, analyzer=self._analyzer, domain=domain)
        consistency = (
            ChapterConsistencyAnalyzer(self._kb, analyzer=self._analyzer, domain=domain)
            if case.context_prev_en.strip()
            else None
        )
        linguistic = LinguisticValidator(_resolve_register_policy(case.register))
        extra: tuple[SegmentValidatorHook, ...] = (linguistic,)
        if mode == "full":
            if self._semantic_hooks:
                extra = (*extra, *self._semantic_hooks)
            else:
                use_strong = bool(self._config.get("llm_strong_model"))
                extra = (
                    *extra,
                    SemanticQAHook(
                        self._config,
                        source_language=str(self._config.get("source_language") or "en"),
                        target_language=str(self._config.get("target_language") or "hu"),
                        use_strong_detector=use_strong,
                    ),
                )
        return QualityEvaluator(
            self._policy,
            structural=StructuralValidator(),
            math_validator=MathValidator(),
            terminology=terminology,
            consistency=consistency,
            extra_segment_validators=extra,
        )

    def _segment_maps(
        self,
        case: BenchmarkCase,
        *,
        target_override: str | None = None,
    ) -> tuple[dict[str, str], dict[str, str]]:
        src: dict[str, str] = {}
        tgt: dict[str, str] = {}
        if case.context_prev_en.strip():
            src["seg_0_ctx"] = case.context_prev_en
            tgt["seg_0_ctx"] = case.context_prev_hu
        src["seg_1_target"] = case.source_en
        tgt["seg_1_target"] = target_override if target_override is not None else case.target_hu
        return src, tgt

    def evaluate_case(
        self,
        case: BenchmarkCase,
        *,
        mode: str = "deterministic",
        eval_repair: bool = False,
        use_cache: bool = True,
    ) -> CaseRunResult:
        if mode not in {"deterministic", "full"}:
            raise ValueError(f"Unsupported mode: {mode!r}")

        cache_key = compute_cache_key(
            case_id=case.id,
            target_hu=case.target_hu,
            mode=f"{mode}:repair={int(eval_repair)}",
            model_id=self._model_id if mode == "full" else "deterministic",
            prompt_hash=self._prompt_hash if mode == "full" else "none",
            policy_digest=self.policy_digest,
            analyzer_id=self._analyzer_id,
        )
        if use_cache and self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                cached["from_cache"] = True
                return CaseRunResult.from_dict(cached)

        evaluator = self._build_evaluator(case, mode=mode)
        src_map, tgt_map = self._segment_maps(case)
        eval_res = evaluator.evaluate_chapter(
            document_id=f"bench:{case.id}",
            document_revision="v1",
            source_segments=src_map,
            target_segments=tgt_map,
        )
        report = eval_res.report
        # Filter issues to the target segment (keep cross-segment consistency issues too)
        target_issues = tuple(
            _to_recorded(i)
            for i in report.issues
            if i.segment_id in {"seg_1_target", "__chapter__", "<document>"}
            or i.category.value == "terminology"
        )

        repair_outcome: RepairOutcome | None = None
        if eval_repair and self._repair_hook is not None and to_coarse_decision(report.decision).value != "accept":
            repair_outcome = self._evaluate_repair(case, evaluator, report.total_penalty, target_issues)

        result = CaseRunResult(
            case_id=case.id,
            bucket=case.bucket,
            source_word_count=count_source_words(case.source_en),
            expected_decision=case.expected_decision.value,
            actual_decision=report.decision.value,
            actual_coarse_decision=to_coarse_decision(report.decision).value,
            mqm_per_1000=report.mqm_per_1000,
            total_penalty=report.total_penalty,
            expected_defects=tuple(d.to_dict() for d in case.expected_defects),
            actual_issues=target_issues,
            repair_outcome=repair_outcome,
            from_cache=False,
        )

        if use_cache and self._cache is not None:
            self._cache.put(cache_key, result.to_dict())
        return result

    def _evaluate_repair(
        self,
        case: BenchmarkCase,
        evaluator: QualityEvaluator,
        before_penalty: int,
        before_issues: tuple[RecordedIssue, ...],
    ) -> RepairOutcome:
        assert self._repair_hook is not None
        candidate = self._repair_hook(case, before_issues)
        if not candidate or candidate.strip() == case.target_hu.strip():
            return RepairOutcome(status="unchanged", repaired_hu=case.target_hu)

        src_map, tgt_map = self._segment_maps(case, target_override=candidate)
        after = evaluator.evaluate_chapter(
            document_id=f"bench:{case.id}:repaired",
            document_revision="v1-repair",
            source_segments=src_map,
            target_segments=tgt_map,
        ).report

        missing_forbidden = tuple(
            tok for tok in case.forbidden_regressions if tok not in candidate
        )
        before_keys = {(i.category, i.subtype, i.rule_id) for i in before_issues}
        after_issues = tuple(_to_recorded(i) for i in after.issues if i.segment_id == "seg_1_target")
        new_issues = [
            i for i in after_issues if (i.category, i.subtype, i.rule_id) not in before_keys
        ]

        if missing_forbidden or new_issues:
            return RepairOutcome(
                status="regressed",
                repaired_hu=candidate,
                new_issue_count=len(new_issues),
                missing_forbidden_tokens=missing_forbidden,
            )
        if after.total_penalty < before_penalty and to_coarse_decision(after.decision).value == "accept":
            return RepairOutcome(status="fixed_cleanly", repaired_hu=candidate)
        return RepairOutcome(status="unchanged", repaired_hu=candidate)
