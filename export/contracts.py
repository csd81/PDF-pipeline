"""Phase identity and configuration keys participating in resume fingerprints."""
from core.config import BUDGET_CONFIG_KEYS, LLM_CONFIG_KEYS, PROVIDER_CONFIG_KEYS

PHASE = "export"
CONFIG_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys((
        "pdf_mode",
        "target_pdf_compiler",
        "tex_compiler",
        "target_pdf_engine",
        "tex_engine",
        "tex_timeout_s",
        "max_expansion_ratio",
        "min_free_disk_bytes",
        "source_language",
        "target_language",
        "cpu_max_workers",
        "pages",
        *PROVIDER_CONFIG_KEYS,
        *BUDGET_CONFIG_KEYS,
        *LLM_CONFIG_KEYS,
    ))
)
