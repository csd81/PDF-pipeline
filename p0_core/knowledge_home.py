"""Centralized pipeline Knowledge Home: global terminology TSVs + SQLite FTS5 memory.

All projects read from and write back to one centralized ``kb/`` directory
(default: ``<repo_root>/kb``, overridable via ``PIPELINE_KB_DIR`` or
``config["kb_dir"]``) so accumulated glossaries, false friends, accepted
variants, and human-approved translation examples are never scattered across
disposable project workspaces.

Trust tiers:
- ``1``: Human-reviewed / approved in ``review_ui`` (highest priority; never overwritten by lower tiers)
- ``2``: Curated gold parallel books
- ``3``: Bulk aligned bitext (filtered by deterministic admission gates)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from p0_core.text_utils import alnum_tokens

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_TERMINOLOGY_DIR = Path(__file__).resolve().parent / "terminology"
DEFAULT_KB_HOME = REPO_ROOT / "kb"

TRUST_TIER_HUMAN = 1
TRUST_TIER_CURATED = 2
TRUST_TIER_BULK = 3
VALID_TRUST_TIERS = frozenset({TRUST_TIER_HUMAN, TRUST_TIER_CURATED, TRUST_TIER_BULK})

_FTS_TOKEN_RE = re.compile(r"[0-9A-Za-zÁÉÍÓÖŐÚÜŰáéíóöőúüű]{3,}")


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
    """Resolve the centralized SQLite + FTS5 database path without creating files.

    Read-only callers (e.g. few-shot lookup on first pipeline run) can therefore
    check ``db_path.is_file()`` without seeding a Knowledge Home on disk.
    """
    cfg = config or {}
    if cfg.get("knowledge_db_path"):
        return Path(str(cfg["knowledge_db_path"])).expanduser().resolve()
    return resolve_kb_home(cfg) / "knowledge.sqlite3"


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


def _fts_match_query(source_text: str, *, max_terms: int = 16) -> str:
    """Build a safe FTS5 OR query from alphanumeric tokens (no FTS5 syntax injection)."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for token in _FTS_TOKEN_RE.findall(str(source_text or "").casefold()):
        if token not in seen_set:
            seen_set.add(token)
            seen.append(f'"{token}"')
        if len(seen) >= max_terms:
            break
    if not seen:
        for token in alnum_tokens(source_text, min_length=2):
            if token not in seen_set:
                seen_set.add(token)
                seen.append(f'"{token}"')
            if len(seen) >= max_terms:
                break
    return " OR ".join(seen)


class KnowledgeStore:
    """Zero-dependency SQLite + FTS5 (BM25) store for centralized translation memory."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = (
            Path(db_path).resolve()
            if db_path is not None
            else resolve_knowledge_db_path()
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS examples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_en TEXT NOT NULL,
                    draft_hu TEXT NOT NULL DEFAULT '',
                    approved_hu TEXT NOT NULL,
                    was_edited INTEGER NOT NULL DEFAULT 0,
                    trust_tier INTEGER NOT NULL DEFAULT 1,
                    domain TEXT NOT NULL DEFAULT 'ml',
                    project_id TEXT NOT NULL DEFAULT '',
                    alignment_id TEXT NOT NULL DEFAULT '',
                    page INTEGER NOT NULL DEFAULT 0,
                    issues_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL,
                    UNIQUE(source_en, domain)
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS examples_fts USING fts5(
                    source_en,
                    approved_hu,
                    domain,
                    content='examples',
                    content_rowid='id',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS examples_ai AFTER INSERT ON examples BEGIN
                    INSERT INTO examples_fts(rowid, source_en, approved_hu, domain)
                    VALUES (new.id, new.source_en, new.approved_hu, new.domain);
                END;

                CREATE TRIGGER IF NOT EXISTS examples_ad AFTER DELETE ON examples BEGIN
                    INSERT INTO examples_fts(examples_fts, rowid, source_en, approved_hu, domain)
                    VALUES ('delete', old.id, old.source_en, old.approved_hu, old.domain);
                END;

                CREATE TRIGGER IF NOT EXISTS examples_au AFTER UPDATE ON examples BEGIN
                    INSERT INTO examples_fts(examples_fts, rowid, source_en, approved_hu, domain)
                    VALUES ('delete', old.id, old.source_en, old.approved_hu, old.domain);
                    INSERT INTO examples_fts(rowid, source_en, approved_hu, domain)
                    VALUES (new.id, new.source_en, new.approved_hu, new.domain);
                END;
                """
            )
            # In-place schema migration for databases created before trust_tier existed
            cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(examples)").fetchall()
            }
            if "trust_tier" not in cols:
                conn.execute(
                    "ALTER TABLE examples ADD COLUMN trust_tier INTEGER NOT NULL DEFAULT 1"
                )

    def _upsert_one_conn(
        self,
        conn: sqlite3.Connection,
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
        now: str = "",
    ) -> str:
        src = " ".join(str(source_en or "").split())
        approved = " ".join(str(approved_hu or "").split())
        draft = " ".join(str(draft_hu or "").split())
        if not src or not approved:
            return "empty"

        tier = _normalize_trust_tier(trust_tier)
        dom = str(domain or "ml").strip().casefold() or "ml"
        was_edited = 1 if (draft and draft != approved) else 0
        issues_json = json.dumps([str(i) for i in issues if str(i).strip()], ensure_ascii=False)
        ts = now or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        existing = conn.execute(
            "SELECT id, trust_tier, draft_hu, approved_hu, was_edited "
            "FROM examples WHERE source_en = ? AND domain = ?",
            (src, dom),
        ).fetchone()
        if existing is not None:
            existing_tier = int(existing["trust_tier"])
            # Never allow lower-trust bulk data to overwrite higher-trust human/curated entries.
            if tier > existing_tier:
                return "skipped_lower_trust"
            # Re-locking an already edited human pair without a draft (e.g. finalize)
            # must not erase the contrastive rejected draft signal.
            if not draft and int(existing["was_edited"] or 0) == 1:
                prior_draft = " ".join(str(existing["draft_hu"] or "").split())
                if prior_draft:
                    draft = prior_draft
                    was_edited = 1 if draft != approved else 0
            conn.execute(
                """
                UPDATE examples
                SET draft_hu = ?, approved_hu = ?, was_edited = ?, trust_tier = ?,
                    project_id = ?, alignment_id = ?, page = ?,
                    issues_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    draft,
                    approved,
                    was_edited,
                    tier,
                    str(project_id or ""),
                    str(alignment_id or ""),
                    int(page or 0),
                    issues_json,
                    ts,
                    int(existing["id"]),
                ),
            )
            return "updated"

        conn.execute(
            """
            INSERT INTO examples (
                source_en, draft_hu, approved_hu, was_edited, trust_tier,
                domain, project_id, alignment_id, page, issues_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                src,
                draft,
                approved,
                was_edited,
                tier,
                dom,
                str(project_id or ""),
                str(alignment_id or ""),
                int(page or 0),
                issues_json,
                ts,
            ),
        )
        return "added"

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
        """Upsert a single approved sentence pair into SQLite + FTS5."""
        with self._connect() as conn:
            action = self._upsert_one_conn(
                conn,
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
        if action == "empty":
            return {"recorded": False, "reason": "empty_text"}
        return {
            "recorded": action in {"added", "updated"},
            "action": action,
            "path": str(self.db_path),
            "trust_tier": _normalize_trust_tier(trust_tier),
            "was_edited": bool(draft_hu and draft_hu.strip() != approved_hu.strip()),
        }

    def record_examples_batch(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        default_trust_tier: int = TRUST_TIER_BULK,
        default_domain: str = "ml",
        default_project_id: str = "",
    ) -> dict[str, int]:
        """Insert/upsert many examples in a single SQLite transaction for fast bulk ingest."""
        counts = {"added": 0, "updated": 0, "skipped_lower_trust": 0, "empty": 0}
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as conn:
            for row in rows:
                action = self._upsert_one_conn(
                    conn,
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
        """Retrieve top-k most relevant past approved translations via FTS5 BM25 + trust tier."""
        limit = max(0, int(max_examples or 0))
        if limit == 0:
            return []
        query = _fts_match_query(source_text)
        if not query:
            return []

        src_norm = " ".join(str(source_text or "").split()).casefold()
        dom = str(domain or "").strip().casefold()
        max_tier = _normalize_trust_tier(max_trust_tier)
        sql = """
            SELECT e.source_en, e.draft_hu, e.approved_hu, e.was_edited, e.trust_tier,
                   bm25(examples_fts) AS score
            FROM examples_fts
            JOIN examples e ON e.id = examples_fts.rowid
            WHERE examples_fts MATCH ?
              AND e.trust_tier <= ?
        """
        params: list[Any] = [query, max_tier]
        if dom:
            sql += " AND e.domain IN (?, 'general')"
            params.append(dom)
        # Exact match wins first, then higher trust tier (1 > 2 > 3), then BM25 relevance.
        sql += """
            ORDER BY
                CASE WHEN lower(e.source_en) = ? THEN 0 ELSE 1 END ASC,
                e.trust_tier ASC,
                bm25(examples_fts) ASC,
                e.was_edited DESC
            LIMIT ?
        """
        params.extend([src_norm, limit])

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        out: list[dict[str, str]] = []
        for row in rows:
            entry: dict[str, str] = {
                "source_text": str(row["source_en"]),
                "approved_target": str(row["approved_hu"]),
            }
            if include_rejected and int(row["was_edited"]) == 1 and str(row["draft_hu"]).strip():
                entry["rejected_draft"] = str(row["draft_hu"])
            out.append(entry)
        return out

    def import_jsonl(
        self,
        jsonl_path: Path | str,
        *,
        trust_tier: int = TRUST_TIER_HUMAN,
    ) -> int:
        """Migrate existing learned_v1.jsonl records into the centralized SQLite FTS5 store."""
        from p0_core.io_utils import iter_jsonl_objects

        tier = _normalize_trust_tier(trust_tier)
        parsed_rows = [
            {**row, "trust_tier": tier} for row in iter_jsonl_objects(jsonl_path)
        ]
        if not parsed_rows:
            return 0
        res = self.record_examples_batch(parsed_rows, default_trust_tier=tier)
        return res["added"] + res["updated"]

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN was_edited = 1 THEN 1 ELSE 0 END) AS edited,
                    COUNT(DISTINCT NULLIF(project_id, '')) AS projects
                FROM examples
                """
            ).fetchone()
            tier_rows = conn.execute(
                "SELECT trust_tier, COUNT(*) AS cnt FROM examples GROUP BY trust_tier"
            ).fetchall()
        by_tier = {int(r["trust_tier"]): int(r["cnt"]) for r in tier_rows}
        return {
            "db_path": str(self.db_path),
            "examples": int(row["total"] or 0),
            "edited_examples": int(row["edited"] or 0),
            "projects_seen": int(row["projects"] or 0),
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
