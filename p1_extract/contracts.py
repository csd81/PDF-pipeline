"""Phase identity and configuration keys participating in resume fingerprints."""
PHASE = "p1_extract"
CONFIG_KEYS: tuple[str, ...] = (
    "pdf_password",
    "source_pdf",
    "source_pdf_path",
    "cpu_max_workers",
    "pages",
)
