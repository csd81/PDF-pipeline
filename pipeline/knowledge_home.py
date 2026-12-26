"""Centralized pipeline Knowledge Home: global terminology TSVs and candidate rules.

All projects read from and write back to one centralized ``kb/`` directory
(default: ``<repo_root>/kb``, overridable via ``PIPELINE_KB_DIR`` or
``config["kb_dir"]``) so accumulated glossaries, false friends, accepted
variants, and candidate rules are never scattered across disposable project
workspaces.
"""
from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_TERMINOLOGY_DIR = REPO_ROOT / "kb" / "terminology"
DEFAULT_KB_HOME = REPO_ROOT / "kb"


def resolve_kb_home(config: Mapping[str, Any] | None = None) -> Path:
    """Resolve the single centralized Knowledge Home directory."""
    raw = (config or {}).get("kb_dir")
    if raw:
        return Path(str(raw)).expanduser().resolve()
    env_dir = os.environ.get("PIPELINE_KB_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return DEFAULT_KB_HOME.resolve()


def ensure_kb_home(kb_home: Path | str | None = None) -> Path:
    """Ensure ``kb/terminology`` exists, seeding built-in TSVs on first run."""
    home = Path(kb_home).resolve() if kb_home is not None else resolve_kb_home()
    term_dir = home / "terminology"
    term_dir.mkdir(parents=True, exist_ok=True)
    if BUILTIN_TERMINOLOGY_DIR.is_dir():
        for src_tsv in sorted(BUILTIN_TERMINOLOGY_DIR.glob("*.tsv")):
            dest = term_dir / src_tsv.name
            if not dest.exists():
                shutil.copy2(src_tsv, dest)
    return home


def resolve_central_terminology_dir(config: Mapping[str, Any] | None = None) -> Path:
    """Resolve terminology directory: explicit config override > centralized kb/terminology."""
    cfg = config or {}
    if cfg.get("terminology_dir"):
        return Path(str(cfg["terminology_dir"])).expanduser().resolve()
    home = ensure_kb_home(resolve_kb_home(cfg))
    return home / "terminology"


__all__ = [
    "BUILTIN_TERMINOLOGY_DIR",
    "DEFAULT_KB_HOME",
    "ensure_kb_home",
    "resolve_central_terminology_dir",
    "resolve_kb_home",
]
