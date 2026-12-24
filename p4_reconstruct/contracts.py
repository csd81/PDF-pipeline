"""Phase identity and configuration keys participating in resume fingerprints."""
PHASE = "p4_reconstruct"
CONFIG_KEYS: tuple[str, ...] = (
    "tex_compiler",
    "tex_engine",
    "tex_timeout_s",
    "min_free_disk_bytes",
    "reconstruction_ocr_caller",
    "ocr_verifier",
    "vision_verifier",
    "reconstruction_verifier",
    "provider_max_workers",
    "cpu_max_workers",
    "pages",
)
