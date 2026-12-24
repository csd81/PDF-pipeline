"""Phase identity and configuration keys participating in resume fingerprints."""
from p0_core.config import (
    BUDGET_CONFIG_KEYS,
    LLM_CONFIG_KEYS,
    PROVIDER_CONFIG_KEYS,
    VERIFICATION_CONFIG_KEYS,
)

PHASE = "p5_verify"
CONFIG_KEYS: tuple[str, ...] = (
    "vision_caller",
    "verification_vision_caller",
    "render_dpi",
    "mock_mode",
    "source_language",
    "llm_verification_prompt_version",
    "cpu_max_workers",
    "pages",
    *VERIFICATION_CONFIG_KEYS,
    *PROVIDER_CONFIG_KEYS,
    *BUDGET_CONFIG_KEYS,
    *LLM_CONFIG_KEYS,
)
