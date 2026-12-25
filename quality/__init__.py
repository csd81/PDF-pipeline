"""Shared deterministic translation/quality validators used by pipeline gates."""

from __future__ import annotations

from quality.consistency import (
    ChapterConsistencyAnalyzer,
    ChapterConsistencyResult,
    TermConsistencySummary,
    TermOccurrence,
)
from quality.deduplication import deduplicate_issues
from quality.evaluator import (
    EvaluationResult,
    QualityEvaluator,
    SegmentValidatorHook,
    count_source_words,
)
from quality.layout_validation import (
    BlockKind,
    BoundingBox,
    LayoutAction,
    LayoutValidationResult,
    LayoutValidator,
    MISSING_GLYPH_CHARS,
    RenderedBlock,
    RenderedDocumentSnapshot,
    RenderedPage,
)
from quality.linguistic import (
    DEFAULT_CALQUE_RULES,
    CalqueRule,
    LinguisticProofreader,
    LinguisticValidator,
)
from quality.math_validation import (
    AstComparator,
    MathSpan,
    MathValidator,
    SymPyAstComparator,
    extract_math_spans,
    tokenize_math,
)
from quality.models import (
    Category,
    Decision,
    Detector,
    DiagnosticScores,
    MergedQualityIssue,
    QualityIssue,
    QualityReport,
    Register,
    RepairState,
    SegmentQualitySummary,
    Severity,
)
from quality.policy import (
    DEFAULT_DETECTOR_PRECEDENCE,
    QUALITY_POLICY_SCHEMA_VERSION,
    QUALITY_POLICY_VERSION,
    QualityPolicy,
    RegisterPolicy,
    policy_digest,
    policy_to_dict,
    register_policy_to_dict,
)
from quality.routing import (
    build_quality_report,
    decide_route,
    segments_requiring_repair,
)
from quality.scoring import (
    ScoringResult,
    compute_mqm_per_1000,
    score_issues,
)
from quality.structural import StructuralValidator
from quality.terminology import (
    AcceptedVariantEntry,
    DeterministicHungarianAnalyzer,
    DomainRuleEntry,
    FalseFriendEntry,
    GlossaryEntry,
    KeepEnglishEntry,
    MorphologicalAnalyzer,
    MorphologicalToken,
    NullMorphologicalAnalyzer,
    TerminologyAdjudicator,
    TerminologyKnowledgeBase,
    TerminologyValidator,
)

__all__ = [
    "Category", "Decision", "Detector", "DiagnosticScores", "MergedQualityIssue",
    "QualityIssue", "QualityReport", "Register", "RepairState", "SegmentQualitySummary", "Severity",
    "DEFAULT_DETECTOR_PRECEDENCE", "QUALITY_POLICY_SCHEMA_VERSION", "QUALITY_POLICY_VERSION",
    "QualityPolicy", "RegisterPolicy", "policy_digest", "policy_to_dict", "register_policy_to_dict",
    "StructuralValidator", "AstComparator", "MathSpan", "MathValidator", "SymPyAstComparator",
    "extract_math_spans", "tokenize_math",
    "AcceptedVariantEntry", "DomainRuleEntry", "FalseFriendEntry", "GlossaryEntry",
    "DeterministicHungarianAnalyzer", "KeepEnglishEntry",
    "MorphologicalAnalyzer", "MorphologicalToken", "NullMorphologicalAnalyzer",
    "TerminologyAdjudicator", "TerminologyKnowledgeBase", "TerminologyValidator",
    "ChapterConsistencyAnalyzer", "ChapterConsistencyResult", "TermConsistencySummary", "TermOccurrence",
    "CalqueRule", "DEFAULT_CALQUE_RULES", "LinguisticProofreader", "LinguisticValidator",
    "deduplicate_issues", "ScoringResult", "compute_mqm_per_1000", "score_issues",
    "build_quality_report", "decide_route", "segments_requiring_repair",
    "EvaluationResult", "QualityEvaluator", "SegmentValidatorHook", "count_source_words",
    "BlockKind", "BoundingBox", "LayoutAction", "LayoutValidationResult", "LayoutValidator", "MISSING_GLYPH_CHARS",
    "RenderedBlock", "RenderedDocumentSnapshot", "RenderedPage",
]
