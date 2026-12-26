"""Domain exception hierarchy."""
from __future__ import annotations


class PipelineError(RuntimeError):
    """Base exception for pipeline errors."""


class ConfigurationError(PipelineError):
    """Invalid configuration or CLI arguments."""


class ArtifactIntegrityError(PipelineError):
    """Artifact missing, malformed, or hash mismatch."""


class StageExecutionError(PipelineError):
    """Required phase failed to execute."""


class BudgetExceededError(PipelineError):
    """Raised when cumulative API spend exceeds the configured budget ceiling."""
