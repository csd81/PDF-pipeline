"""Incremental Knowledge DB: atomic promotion to terminology TSVs and learned JSONL."""
from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from typing import Any

from p0_core.concurrency import locked_path
from p0_core.io_utils import write_text_atomic
from p0_core.knowledge_home import (
    KnowledgeStore,
    resolve_central_terminology_dir,
    resolve_knowledge_db_path,
)

_TSV_SCHEMAS: dict[str, tuple[str, tuple[str, ...]]] = {
    "glossary": ("glossary.tsv", ("source_term", "canonical_hu", "domain")),
    "variant": ("accepted_variants.tsv", ("source_term", "variant_hu", "domain")),
    "false_friend": (
        "false_friends.tsv",
        ("source_term", "forbidden_hu", "preferred_hu", "context_keywords", "domain"),
    ),
}


def _clean_cell(value: Any) -> str:
    return " ".join(str(value or "").replace("\t", " ").replace("\r", " ").replace("\n", " ").split())


class KnowledgeDB:
    """Thread- and process-safe writer for terminology TSVs and learned examples JSONL."""

    def __init__(
        self,
        *,
        kb_dir: Path | str | None = None,
        terminology_dir: Path | str | None = None,
        learned_jsonl: Path | str | None = None,
        knowledge_db_path: Path | str | None = None,
    ) -> None:
        cfg: dict[str, Any] = {}
        if kb_dir is not None:
            cfg["kb_dir"] = str(kb_dir)
        if terminology_dir is not None:
            cfg["terminology_dir"] = str(terminology_dir)
        if knowledge_db_path is not None:
            cfg["knowledge_db_path"] = str(knowledge_db_path)

        self.terminology_dir = resolve_central_terminology_dir(cfg)
        self.sqlite_store = KnowledgeStore(resolve_knowledge_db_path(cfg))
        self.learned_jsonl = (
            Path(learned_jsonl).resolve()
            if learned_jsonl is not None
            else self.sqlite_store.db_path.parent / "learned_v1.jsonl"
        )

    def _read_tsv_rows(self, path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
        if not path.is_file():
            return []
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            rows: list[dict[str, str]] = []
            for raw in reader:
                row = {col: _clean_cell(raw.get(col)) for col in columns}
                if any(row.values()):
                    rows.append(row)
            return rows

    def _write_tsv_rows(
        self, path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_clean_cell(row.get(col)) for col in columns])
        write_text_atomic(path, buf.getvalue())

    def promote_glossary(
        self, source_term: str, canonical_hu: str, *, domain: str = "ml"
    ) -> dict[str, Any]:
        src = _clean_cell(source_term)
        tgt = _clean_cell(canonical_hu)
        dom = _clean_cell(domain) or "ml"
        if not src or not tgt:
            raise ValueError("source_term and canonical_hu are required.")
        filename, cols = _TSV_SCHEMAS["glossary"]
        path = self.terminology_dir / filename
        with locked_path(path):
            rows = self._read_tsv_rows(path, cols)
            key = (src.casefold(), dom.casefold())
            updated = False
            for row in rows:
                if (row["source_term"].casefold(), row["domain"].casefold()) == key:
                    row["canonical_hu"] = tgt
                    updated = True
                    break
            if not updated:
                rows.append({"source_term": src, "canonical_hu": tgt, "domain": dom})
            self._write_tsv_rows(path, cols, rows)
        return {
            "kind": "glossary",
            "action": "updated" if updated else "added",
            "path": str(path),
            "entry": {"source_term": src, "canonical_hu": tgt, "domain": dom},
        }

    def promote_variant(
        self, source_term: str, variant_hu: str, *, domain: str = "ml"
    ) -> dict[str, Any]:
        src = _clean_cell(source_term)
        var = _clean_cell(variant_hu)
        dom = _clean_cell(domain) or "ml"
        if not src or not var:
            raise ValueError("source_term and variant_hu are required.")
        filename, cols = _TSV_SCHEMAS["variant"]
        path = self.terminology_dir / filename
        with locked_path(path):
            rows = self._read_tsv_rows(path, cols)
            key = (src.casefold(), var.casefold(), dom.casefold())
            exists = any(
                (r["source_term"].casefold(), r["variant_hu"].casefold(), r["domain"].casefold()) == key
                for r in rows
            )
            if not exists:
                rows.append({"source_term": src, "variant_hu": var, "domain": dom})
                self._write_tsv_rows(path, cols, rows)
        return {
            "kind": "variant",
            "action": "exists" if exists else "added",
            "path": str(path),
            "entry": {"source_term": src, "variant_hu": var, "domain": dom},
        }

    def promote_false_friend(
        self,
        source_term: str,
        forbidden_hu: str,
        preferred_hu: str,
        *,
        context_keywords: str = "",
        domain: str = "ml",
    ) -> dict[str, Any]:
        src = _clean_cell(source_term)
        forb = _clean_cell(forbidden_hu)
        pref = _clean_cell(preferred_hu)
        ctx = ",".join(
            part.strip().lower()
            for part in str(context_keywords or "").split(",")
            if part.strip()
        )
        dom = _clean_cell(domain) or "ml"
        if not src or not forb or not pref:
            raise ValueError("source_term, forbidden_hu, and preferred_hu are required.")
        filename, cols = _TSV_SCHEMAS["false_friend"]
        path = self.terminology_dir / filename
        with locked_path(path):
            rows = self._read_tsv_rows(path, cols)
            key = (src.casefold(), forb.casefold(), dom.casefold())
            updated = False
            for row in rows:
                if (
                    row["source_term"].casefold(),
                    row["forbidden_hu"].casefold(),
                    row["domain"].casefold(),
                ) == key:
                    row["preferred_hu"] = pref
                    if ctx:
                        row["context_keywords"] = ctx
                    updated = True
                    break
            if not updated:
                rows.append({
                    "source_term": src,
                    "forbidden_hu": forb,
                    "preferred_hu": pref,
                    "context_keywords": ctx,
                    "domain": dom,
                })
            self._write_tsv_rows(path, cols, rows)
        return {
            "kind": "false_friend",
            "action": "updated" if updated else "added",
            "path": str(path),
            "entry": {
                "source_term": src,
                "forbidden_hu": forb,
                "preferred_hu": pref,
                "context_keywords": ctx,
                "domain": dom,
            },
        }

    def record_learned_example(
        self,
        *,
        alignment_id: str,
        source_en: str,
        draft_hu: str,
        approved_hu: str,
        issues: list[str] | tuple[str, ...] = (),
        page: int = 0,
        domain: str = "ml",
        project_id: str = "",
    ) -> dict[str, Any]:
        """Auto-log a human-reviewed sentence pair into learned_v1.jsonl (deduplicated)."""
        src = str(source_en or "").strip()
        draft = str(draft_hu or "").strip()
        approved = str(approved_hu or "").strip()
        if not src or not approved:
            return {"recorded": False, "reason": "empty_text"}

        was_edited = draft != approved
        self.sqlite_store.record_example(
            source_en=src,
            approved_hu=approved,
            draft_hu=draft,
            domain=domain,
            project_id=project_id,
            alignment_id=alignment_id,
            page=page,
            issues=issues,
        )
        record = {
            "id": f"learned-{alignment_id}",
            "alignment_id": alignment_id,
            "page": int(page or 0),
            "domain": _clean_cell(domain) or "ml",
            "source_en": src,
            "draft_hu": draft,
            "approved_hu": approved,
            "was_edited": was_edited,
            "issues": [str(i) for i in issues if str(i).strip()],
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        path = self.learned_jsonl
        path.parent.mkdir(parents=True, exist_ok=True)
        with locked_path(path):
            existing: list[dict[str, Any]] = []
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        existing.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            replaced = False
            for idx, prev in enumerate(existing):
                if prev.get("alignment_id") == alignment_id and prev.get("source_en") == src:
                    existing[idx] = record
                    replaced = True
                    break
            if not replaced:
                existing.append(record)
            payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n"
            write_text_atomic(path, payload)
        return {
            "recorded": True,
            "action": "updated" if replaced else "added",
            "path": str(path),
            "was_edited": was_edited,
        }

    def stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for kind, (filename, cols) in _TSV_SCHEMAS.items():
            counts[kind] = len(self._read_tsv_rows(self.terminology_dir / filename, cols))
        learned_count = 0
        if self.learned_jsonl.is_file():
            learned_count = sum(
                1
                for line in self.learned_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        counts["learned_examples"] = learned_count
        sql_stats = self.sqlite_store.stats()
        counts["sqlite_examples"] = sql_stats["examples"]
        counts["projects_seen"] = sql_stats["projects_seen"]
        return {
            "terminology_dir": str(self.terminology_dir),
            "knowledge_db": sql_stats["db_path"],
            "learned_jsonl": str(self.learned_jsonl),
            "counts": counts,
        }
