from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

from p0_core.quality.models import Detector, Register, Severity

# Frozen identity of the shared MQM/MTQA policy contract. Bump the version
# whenever weights, routing bands, retry budgets or detector precedence change
# so cache keys and persisted quality reports invalidate deterministically.
QUALITY_POLICY_VERSION = 2
QUALITY_POLICY_SCHEMA_VERSION = 2

DEFAULT_DETECTOR_PRECEDENCE: tuple[Detector, ...] = (
    Detector.HUMAN_ADJUDICATION,
    Detector.DETERMINISTIC_RULE,
    Detector.MORPHOLOGICAL_VALIDATOR,
    Detector.STRONG_REASONING_JUDGE,
    Detector.ECONOMICAL_LLM_JUDGE,
    Detector.EMBEDDING_ANOMALY,
)


@dataclass(frozen=True, slots=True)
class RegisterPolicy:
    """Configurable Hungarian academic register rules."""

    register: Register = Register.ACADEMIC_PLURAL
    allow_impersonal: bool = True
    allow_informal_singular: bool = False
    allow_formal_singular: bool = False

    @classmethod
    def for_informal_textbook(cls) -> RegisterPolicy:
        """Preset for existing translations using consistent tegezés (e.g., UDL)."""
        return cls(
            register=Register.INFORMAL_SINGULAR,
            allow_impersonal=True,
            allow_informal_singular=True,
            allow_formal_singular=False,
        )

    @classmethod
    def for_preserve_source(cls) -> RegisterPolicy:
        """Preset for following an established source/editorial register convention."""
        return cls(
            register=Register.PRESERVE_SOURCE,
            allow_impersonal=True,
            allow_informal_singular=True,
            allow_formal_singular=True,
        )


@dataclass(frozen=True, slots=True)
class QualityPolicy:
    """Single source of truth for MQM weights, routing limits, and retry budgets."""

    # Retry budgets
    max_repair_attempts: int = 2
    max_retranslation_attempts: int = 1
    max_layout_attempts: int = 2

    # MQM severity weights
    critical_weight: int = 25
    major_weight: int = 5
    minor_weight: int = 1
    neutral_weight: int = 0

    # Chapter/document normalized MQM_1000 thresholds
    pass_limit: float = 10.0
    repair_limit: float = 15.0
    rework_limit: float = 25.0

    # Segment-level localized defect guards (prevents bad paragraphs hiding in
    # passing chapters)
    segment_repair_penalty_threshold: int = 5
    repair_any_major_segment: bool = True

    # Critical override & transactional repair guards
    reject_on_critical: bool = True
    require_strict_improvement: bool = True
    forbid_new_hard_failures: bool = True
    forbid_new_critical_errors: bool = True
    forbid_new_major_errors: bool = True

    # Language & deduplication rules
    register_policy: RegisterPolicy = field(default_factory=RegisterPolicy)
    detector_precedence: tuple[Detector, ...] = DEFAULT_DETECTOR_PRECEDENCE

    def __post_init__(self) -> None:
        numeric_fields = (
            self.max_repair_attempts,
            self.max_retranslation_attempts,
            self.max_layout_attempts,
            self.critical_weight,
            self.major_weight,
            self.minor_weight,
            self.neutral_weight,
            self.segment_repair_penalty_threshold,
        )
        if any(isinstance(v, bool) or v < 0 for v in numeric_fields):
            raise ValueError(
                "Retry budgets, weights, and segment thresholds must be non-negative."
            )
        thresholds = (self.pass_limit, self.repair_limit, self.rework_limit)
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(float(v))
            for v in thresholds
        ):
            raise ValueError("MQM thresholds must be finite numbers.")
        if not (0.0 <= self.pass_limit <= self.repair_limit <= self.rework_limit):
            raise ValueError(
                "MQM thresholds must satisfy "
                "0 <= pass_limit <= repair_limit <= rework_limit."
            )
        if len(self.detector_precedence) != len(Detector) or set(
            self.detector_precedence
        ) != set(Detector):
            raise ValueError(
                "detector_precedence must include every Detector exactly once."
            )

    def penalty_for(self, severity: Severity) -> int:
        match severity:
            case Severity.CRITICAL:
                return self.critical_weight
            case Severity.MAJOR:
                return self.major_weight
            case Severity.MINOR:
                return self.minor_weight
            case Severity.NEUTRAL:
                return self.neutral_weight

    def precedence_of(self, detector: Detector) -> int:
        """Lower integer means higher authority during issue deduplication."""
        return self.detector_precedence.index(detector)


def register_policy_to_dict(policy: RegisterPolicy) -> dict[str, Any]:
    """Canonical JSON-safe representation of a register policy."""
    return {
        "register": policy.register.value,
        "allow_impersonal": bool(policy.allow_impersonal),
        "allow_informal_singular": bool(policy.allow_informal_singular),
        "allow_formal_singular": bool(policy.allow_formal_singular),
    }


def policy_to_dict(policy: QualityPolicy) -> dict[str, Any]:
    """Canonical JSON-safe representation of the complete quality policy."""
    return {
        "policy_version": QUALITY_POLICY_VERSION,
        "schema_version": QUALITY_POLICY_SCHEMA_VERSION,
        "max_repair_attempts": int(policy.max_repair_attempts),
        "max_retranslation_attempts": int(policy.max_retranslation_attempts),
        "max_layout_attempts": int(policy.max_layout_attempts),
        "critical_weight": int(policy.critical_weight),
        "major_weight": int(policy.major_weight),
        "minor_weight": int(policy.minor_weight),
        "neutral_weight": int(policy.neutral_weight),
        "pass_limit": float(policy.pass_limit),
        "repair_limit": float(policy.repair_limit),
        "rework_limit": float(policy.rework_limit),
        "segment_repair_penalty_threshold": int(
            policy.segment_repair_penalty_threshold
        ),
        "repair_any_major_segment": bool(policy.repair_any_major_segment),
        "reject_on_critical": bool(policy.reject_on_critical),
        "require_strict_improvement": bool(policy.require_strict_improvement),
        "forbid_new_hard_failures": bool(policy.forbid_new_hard_failures),
        "forbid_new_critical_errors": bool(policy.forbid_new_critical_errors),
        "forbid_new_major_errors": bool(policy.forbid_new_major_errors),
        "register_policy": register_policy_to_dict(policy.register_policy),
        "detector_precedence": [detector.value for detector in policy.detector_precedence],
    }


def policy_digest(policy: QualityPolicy) -> str:
    """Stable SHA-256 digest of the effective policy configuration."""
    canonical = json.dumps(
        policy_to_dict(policy),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
