"""Centralized pipeline Knowledge Home: global terminology TSVs + JSONL translation memory.

All projects read from and write back to one centralized ``kb/`` directory
(default: ``<repo_root>/kb``, overridable via ``PIPELINE_KB_DIR`` or
``config["kb_dir"]``) so accumulated glossaries, false friends, accepted
variants, and human-approved translation examples are never scattered across
disposable project workspaces.

Trust tiers:
- ``1``: Human-reviewed / approved in ``ui`` (highest priority; never overwritten by lower tiers)
- ``2``: Curated gold parallel books
- ``3``: Bulk aligned bitext (filtered by deterministic admission gates)
"""
from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from core.concurrency import locked_path
from core.io_utils import iter_jsonl_objects, write_text_atomic
from core.text_utils import alnum_tokens

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_TERMINOLOGY_DIR = Path(__file__).resolve().parent.parent / "terminology"
DEFAULT_KB_HOME = REPO_ROOT / "kb"

TRUST_TIER_HUMAN = 1
TRUST_TIER_CURATED = 2
TRUST_TIER_BULK = 3
VALID_TRUST_TIERS = frozenset({TRUST_TIER_HUMAN, TRUST_TIER_CURATED, TRUST_TIER_BULK})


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


def resolve_knowledge_db_path(config: Mapping[str, Any] | None = None) -> Path:
    """Resolve the centralized JSONL translation-memory path without creating files."""
    cfg = config or {}
    if cfg.get("knowledge_db_path"):
        return Path(str(cfg["knowledge_db_path"])).expanduser().resolve()
    return resolve_kb_home(cfg) / "memory.jsonl"


def _normalize_trust_tier(tier: int) -> int:
    val = int(tier)
    if val not in VALID_TRUST_TIERS:
        raise ValueError(f"trust_tier must be one of {sorted(VALID_TRUST_TIERS)}; got {tier!r}")
    return val


def _coerce_trust_tier(raw: Any, default: int) -> int:
    """Validate a row-level trust tier, falling back to the batch default when absent/invalid."""
    fallback = _normalize_trust_tier(default)
    if raw is None or str(raw).strip() == "":
        return fallback
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return fallback
    return value if value in VALID_TRUST_TIERS else fallback


class KnowledgeStore:
    """Zero-dependency JSONL translation memory with trust-tier protection and token-overlap retrieval.

    The historical ``sqlite_store`` attribute referenced by callers is kept as an alias
    to this store; all persistence is a single ``memory.jsonl`` file with atomic locked writes.
    """

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = (
            Path(db_path).resolve()
            if db_path is not None
            else resolve_knowledge_db_path()
        )
        self._rows_cache: list[dict[str, Any]] | None = None
        self._index_cache: tuple[
            tuple[str, str, int, bool, frozenset[str], dict[str, Any]], ...
        ] | None = None
        self._cache_stamp: tuple[int, int, int, int] | None = None

    def _current_stamp(self) -> tuple[int, int, int, int] | None:
        try:
            stat = self.db_path.stat()
        except OSError:
            return None
        return (
            int(stat.st_ino),
            int(stat.st_size),
            int(stat.st_mtime_ns),
            int(stat.st_ctime_ns),
        )

    def _build_index(
        self, rows: list[dict[str, Any]]
    ) -> tuple[tuple[str, str, int, bool, frozenset[str], dict[str, Any]], ...]:
        indexed: list[tuple[str, str, int, bool, frozenset[str], dict[str, Any]]] = []
        for row in rows:
            row_src = str(row.get("source_en") or "")
            src_norm = " ".join(row_src.split()).casefold()
            if not src_norm:
                continue
            indexed.append((
                src_norm,
                str(row.get("domain") or "ml").strip().casefold(),
                int(row.get("trust_tier") or TRUST_TIER_BULK),
                bool(row.get("was_edited")),
                frozenset(alnum_tokens(row_src, min_length=3)),
                row,
            ))
        return tuple(indexed)

    def _indexed_rows(self) -> tuple[tuple[str, str, int, bool, frozenset[str], dict[str, Any]], ...]:
        stamp = self._current_stamp()
        if self._rows_cache is not None and self._index_cache is not None and self._cache_stamp == stamp:
            return self._index_cache
        self._read_rows()
        return self._index_cache or ()

    def _read_rows(self) -> list[dict[str, Any]]:
        stamp = self._current_stamp()
        if self._rows_cache is not None and self._cache_stamp == stamp:
            return [dict(row) for row in self._rows_cache]
        rows = list(iter_jsonl_objects(self.db_path))
        self._rows_cache = [dict(row) for row in rows]
        self._index_cache = self._build_index(self._rows_cache)
        self._cache_stamp = stamp
        return rows

    def _write_rows(self, rows: list[dict[str, Any]]) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(row, ensure_ascii=False, sort_keys=True)
            for row in rows
        ]
        write_text_atomic(self.db_path, ("\n".join(lines) + "\n") if lines else "")
        self._rows_cache = [dict(row) for row in rows]
        self._index_cache = self._build_index(self._rows_cache)
        self._cache_stamp = self._current_stamp()

    def _upsert(
        self,
        rows: list[dict[str, Any]],
        *,
        source_en: str,
        approved_hu: str,
        draft_hu: str = "",
        trust_tier: int = TRUST_TIER_HUMAN,
        domain: str = "ml",
        project_id: str = "",
        alignment_id: str = "",
        page: int = 0,
        issues: Iterable[str] = (),
        now: str = "",
    ) -> tuple[str, dict[str, Any] | None]:
        src = " ".join(str(source_en or "").split())
        approved = " ".join(str(approved_hu or "").split())
        draft = " ".join(str(draft_hu or "").split())
        if not src or not approved:
            return "empty", None
        tier = _normalize_trust_tier(trust_tier)
        dom = str(domain or "ml").strip().casefold() or "ml"
        ts = now or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        issue_list = [str(i) for i in issues if str(i).strip()]
        was_edited = bool(draft and draft != approved)

        for idx, existing in enumerate(rows):
            if (
                " ".join(str(existing.get("source_en") or "").split()) == src
                and str(existing.get("domain") or "ml").strip().casefold() == dom
            ):
                existing_tier = int(existing.get("trust_tier") or TRUST_TIER_BULK)
                if tier > existing_tier:
                    return "skipped_lower_trust", None
                if not draft and bool(existing.get("was_edited")):
                    prior_draft = " ".join(str(existing.get("draft_hu") or "").split())
                    if prior_draft:
                        draft = prior_draft
                        was_edited = bool(draft and draft != approved)
                updated = {
                    **existing,
                    "source_en": src,
                    "draft_hu": draft,
                    "approved_hu": approved,
                    "was_edited": was_edited,
                    "trust_tier": tier,
                    "domain": dom,
                    "project_id": str(project_id or ""),
                    "alignment_id": str(alignment_id or ""),
                    "page": int(page or 0),
                    "issues": issue_list,
                    "updated_at": ts,
                }
                rows[idx] = updated
                return "updated", updated
        record = {
            "source_en": src,
            "draft_hu": draft,
            "approved_hu": approved,
            "was_edited": was_edited,
            "trust_tier": tier,
            "domain": dom,
            "project_id": str(project_id or ""),
            "alignment_id": str(alignment_id or ""),
            "page": int(page or 0),
            "issues": issue_list,
            "updated_at": ts,
        }
        rows.append(record)
        return "added", record

    def record_example(
        self,
        *,
        source_en: str,
        approved_hu: str,
        draft_hu: str = "",
        trust_tier: int = TRUST_TIER_HUMAN,
        domain: str = "ml",
        project_id: str = "",
        alignment_id: str = "",
        page: int = 0,
        issues: list[str] | tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Upsert a single approved sentence pair into the JSONL memory file."""
        with locked_path(self.db_path):
            rows = self._read_rows()
            action, record = self._upsert(
                rows,
                source_en=source_en,
                approved_hu=approved_hu,
                draft_hu=draft_hu,
                trust_tier=trust_tier,
                domain=domain,
                project_id=project_id,
                alignment_id=alignment_id,
                page=page,
                issues=issues,
            )
            if action in {"added", "updated"}:
                self._write_rows(rows)
        if action == "empty":
            return {"recorded": False, "reason": "empty_text"}
        return {
            "recorded": action in {"added", "updated"},
            "action": action,
            "path": str(self.db_path),
            "trust_tier": _normalize_trust_tier(trust_tier),
            "was_edited": bool(draft_hu and draft_hu.strip() != approved_hu.strip()),
            "record": record,
        }

    def record_examples_batch(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        default_trust_tier: int = TRUST_TIER_BULK,
        default_domain: str = "ml",
        default_project_id: str = "",
    ) -> dict[str, int]:
        """Upsert many examples in one locked read-modify-write pass."""
        counts = {"added": 0, "updated": 0, "skipped_lower_trust": 0, "empty": 0}
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with locked_path(self.db_path):
            existing_rows = self._read_rows()
            for row in rows:
                action, _record = self._upsert(
                    existing_rows,
                    source_en=str(row.get("source_en") or ""),
                    approved_hu=str(row.get("approved_hu") or ""),
                    draft_hu=str(row.get("draft_hu") or ""),
                    trust_tier=_coerce_trust_tier(row.get("trust_tier"), default_trust_tier),
                    domain=str(row.get("domain") or default_domain),
                    project_id=str(row.get("project_id") or default_project_id),
                    alignment_id=str(row.get("alignment_id") or ""),
                    page=int(row.get("page") or 0),
                    issues=list(row.get("issues") or ()),
                    now=now,
                )
                counts[action] = counts.get(action, 0) + 1
            if counts["added"] or counts["updated"]:
                self._write_rows(existing_rows)
        return counts

    def retrieve_few_shot(
        self,
        source_text: str,
        *,
        domain: str = "",
        max_examples: int = 3,
        max_trust_tier: int = TRUST_TIER_BULK,
        include_rejected: bool = True,
    ) -> list[dict[str, str]]:
        """Retrieve top-k past approved translations via exact match + token overlap + trust tier."""
        limit = max(0, int(max_examples or 0))
        if limit == 0:
            return []
        query_tokens = frozenset(alnum_tokens(source_text, min_length=3))
        if not query_tokens:
            return []
        src_norm = " ".join(str(source_text or "").split()).casefold()
        dom = str(domain or "").strip().casefold()
        max_tier = _normalize_trust_tier(max_trust_tier)

        scored: list[tuple[int, int, float, int, dict[str, Any]]] = []
        for row_src_norm, row_domain, row_tier, was_edited, row_tokens, row in self._indexed_rows():
            if row_tier > max_tier:
                continue
            if dom and row_domain not in {dom, "general"}:
                continue
            exact = 0 if row_src_norm == src_norm else 1
            if exact and not (query_tokens & row_tokens):
                continue
            union = len(query_tokens | row_tokens)
            score = len(query_tokens & row_tokens) / union if union else 0.0
            if not exact and score < 0.12:
                continue
            edited = 1 if was_edited else 0
            scored.append((exact, row_tier, -score, -edited, row))

        scored.sort(key=lambda item: (item[0], item[1], item[2], item[3], str(item[4].get("source_en") or "")))
        out: list[dict[str, str]] = []
        for _exact, _tier, _neg_score, _neg_edit, row in scored[:limit]:
            entry: dict[str, str] = {
                "source_text": str(row.get("source_en") or ""),
                "approved_target": str(row.get("approved_hu") or ""),
            }
            draft = str(row.get("draft_hu") or "").strip()
            if include_rejected and bool(row.get("was_edited")) and draft:
                entry["rejected_draft"] = draft
            out.append(entry)
        return out

    def import_jsonl(
        self,
        jsonl_path: Path | str,
        *,
        trust_tier: int = TRUST_TIER_HUMAN,
    ) -> int:
        """Import records from a learned/examples JSONL file with an explicit trust tier."""
        tier = _normalize_trust_tier(trust_tier)
        parsed_rows = [
            {**row, "trust_tier": tier} for row in iter_jsonl_objects(jsonl_path)
        ]
        if not parsed_rows:
            return 0
        res = self.record_examples_batch(parsed_rows, default_trust_tier=tier)
        return res["added"] + res["updated"]

    def stats(self) -> dict[str, Any]:
        rows = self._read_rows()
        by_tier = {TRUST_TIER_HUMAN: 0, TRUST_TIER_CURATED: 0, TRUST_TIER_BULK: 0}
        projects: set[str] = set()
        edited = 0
        for row in rows:
            tier = int(row.get("trust_tier") or TRUST_TIER_BULK)
            by_tier[tier] = by_tier.get(tier, 0) + 1
            if bool(row.get("was_edited")):
                edited += 1
            project = str(row.get("project_id") or "").strip()
            if project:
                projects.add(project)
        return {
            "db_path": str(self.db_path),
            "examples": len(rows),
            "edited_examples": edited,
            "projects_seen": len(projects),
            "by_tier": {
                "tier_1_human": by_tier.get(TRUST_TIER_HUMAN, 0),
                "tier_2_curated": by_tier.get(TRUST_TIER_CURATED, 0),
                "tier_3_bulk": by_tier.get(TRUST_TIER_BULK, 0),
            },
        }


__all__ = [
    "BUILTIN_TERMINOLOGY_DIR",
    "DEFAULT_KB_HOME",
    "TRUST_TIER_BULK",
    "TRUST_TIER_CURATED",
    "TRUST_TIER_HUMAN",
    "VALID_TRUST_TIERS",
    "KnowledgeStore",
    "ensure_kb_home",
    "resolve_central_terminology_dir",
    "resolve_kb_home",
    "resolve_knowledge_db_path",
]
