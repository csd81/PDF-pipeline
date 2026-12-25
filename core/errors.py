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


class InsufficientDiskSpaceError(PipelineError):
    """Raised when filesystem free space cannot accommodate a required write."""

    def __init__(self, message: str, *, code: str = "insufficient_disk_space",
                 required_bytes: int = 0, available_bytes: int = 0, path: str = "") -> None:
        super().__init__(message)
        self.code = str(code)
        self.required_bytes = int(required_bytes)
        self.available_bytes = int(available_bytes)
        self.path = str(path)

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "message": str(self),
            "required_bytes": self.required_bytes,
            "available_bytes": self.available_bytes,
            "path": self.path,
        }
