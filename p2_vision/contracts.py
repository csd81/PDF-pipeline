"""Phase identity and configuration keys participating in resume fingerprints."""
from p0_core.config import BUDGET_CONFIG_KEYS, LLM_CONFIG_KEYS, PROVIDER_CONFIG_KEYS

PHASE = "p2_vision"
CONFIG_KEYS: tuple[str, ...] = (
    "vision_caller",
    "vision_verifier",
    "verification_vision_caller",
    "render_dpi",
    "mock_mode",
    "llm_vision_prompt_version",
    "cpu_max_workers",
    "pages",
    *PROVIDER_CONFIG_KEYS,
    *BUDGET_CONFIG_KEYS,
    *LLM_CONFIG_KEYS,
)
