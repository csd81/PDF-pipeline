"""Phase identity and configuration keys participating in resume fingerprints."""
from p0_core.config import BUDGET_CONFIG_KEYS, LLM_CONFIG_KEYS, PROVIDER_CONFIG_KEYS

PHASE = "p7_figures"
CONFIG_KEYS: tuple[str, ...] = (
    "figure_translator",
    "translator",
    "figure_verification_caller",
    "verification_vision_caller",
    "figure_qa",
    "glossary",
    "source_language",
    "target_language",
    "decisions_path",
    "review_tsv_path",
    "mock_mode",
    "min_readable_font_size",
    "terminology_dir",
    "kb_dir",
    "terminology_domain",
    "cpu_max_workers",
    "pages",
    *PROVIDER_CONFIG_KEYS,
    *BUDGET_CONFIG_KEYS,
    *LLM_CONFIG_KEYS,
)
