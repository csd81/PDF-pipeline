"""Phase identity and configuration keys participating in resume fingerprints."""
PHASE = "p9_export"
CONFIG_KEYS: tuple[str, ...] = (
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
)
