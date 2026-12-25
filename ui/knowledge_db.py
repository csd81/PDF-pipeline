"""Incremental Knowledge DB: atomic promotion to terminology TSVs and learned JSONL."""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from core.concurrency import locked_path
from core.io_utils import write_text_atomic
from core.knowledge_home import (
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
        if knowledge_db_path is not None:
            memory_path = Path(knowledge_db_path).resolve()
        elif learned_jsonl is not None:
            memory_path = Path(learned_jsonl).resolve()
        else:
            memory_path = resolve_knowledge_db_path(cfg)
        self.memory_store = KnowledgeStore(memory_path)
        self.learned_jsonl = self.memory_store.db_path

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

    def _promote_tsv_entry(
        self,
        kind: str,
        key_cols: tuple[str, ...],
        entry: dict[str, str],
        *,
        update_fields: tuple[str, ...] = (),
        optional_update_fields: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        filename, cols = _TSV_SCHEMAS[kind]
        path = self.terminology_dir / filename
        target_key = tuple(entry[col].casefold() for col in key_cols)
        action = "added"
        with locked_path(path):
            rows = self._read_tsv_rows(path, cols)
            for row in rows:
                if tuple(row[col].casefold() for col in key_cols) == target_key:
                    if update_fields or optional_update_fields:
                        for col in update_fields:
                            row[col] = entry[col]
                        for col in optional_update_fields:
                            if entry[col]:
                                row[col] = entry[col]
                        action = "updated"
                    else:
                        action = "exists"
                    break
            if action == "added":
                rows.append(dict(entry))
            if action != "exists":
                self._write_tsv_rows(path, cols, rows)
        return {"kind": kind, "action": action, "path": str(path), "entry": dict(entry)}

    def promote_glossary(
        self, source_term: str, canonical_hu: str, *, domain: str = "ml"
    ) -> dict[str, Any]:
        src, tgt, dom = _clean_cell(source_term), _clean_cell(canonical_hu), _clean_cell(domain) or "ml"
        if not src or not tgt:
            raise ValueError("source_term and canonical_hu are required.")
        return self._promote_tsv_entry(
            "glossary",
            ("source_term", "domain"),
            {"source_term": src, "canonical_hu": tgt, "domain": dom},
            update_fields=("canonical_hu",),
        )

    def promote_variant(
        self, source_term: str, variant_hu: str, *, domain: str = "ml"
    ) -> dict[str, Any]:
        src, var, dom = _clean_cell(source_term), _clean_cell(variant_hu), _clean_cell(domain) or "ml"
        if not src or not var:
            raise ValueError("source_term and variant_hu are required.")
        return self._promote_tsv_entry(
            "variant",
            ("source_term", "variant_hu", "domain"),
            {"source_term": src, "variant_hu": var, "domain": dom},
        )

    def promote_false_friend(
        self,
        source_term: str,
        forbidden_hu: str,
        preferred_hu: str,
        *,
        context_keywords: str = "",
        domain: str = "ml",
    ) -> dict[str, Any]:
        src, forb, pref = _clean_cell(source_term), _clean_cell(forbidden_hu), _clean_cell(preferred_hu)
        ctx = ",".join(part.strip().lower() for part in str(context_keywords or "").split(",") if part.strip())
        dom = _clean_cell(domain) or "ml"
        if not src or not forb or not pref:
            raise ValueError("source_term, forbidden_hu, and preferred_hu are required.")
        return self._promote_tsv_entry(
            "false_friend",
            ("source_term", "forbidden_hu", "domain"),
            {"source_term": src, "forbidden_hu": forb, "preferred_hu": pref, "context_keywords": ctx, "domain": dom},
            update_fields=("preferred_hu",),
            optional_update_fields=("context_keywords",),
        )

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
        result = self.memory_store.record_example(
            source_en=src,
            approved_hu=approved,
            draft_hu=draft,
            trust_tier=1,
            domain=domain,
            project_id=project_id,
            alignment_id=alignment_id,
            page=page,
            issues=issues,
        )
        return {
            "recorded": bool(result.get("recorded")),
            "action": str(result.get("action") or ("added" if result.get("recorded") else "skipped")),
            "path": str(self.learned_jsonl),
            "was_edited": was_edited,
        }

    def stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for kind, (filename, cols) in _TSV_SCHEMAS.items():
            counts[kind] = len(self._read_tsv_rows(self.terminology_dir / filename, cols))
        memory_stats = self.memory_store.stats()
        counts["memory_examples"] = memory_stats["examples"]
        counts["learned_examples"] = memory_stats["examples"]
        counts["projects_seen"] = memory_stats["projects_seen"]
        return {
            "terminology_dir": str(self.terminology_dir),
            "knowledge_db": memory_stats["db_path"],
            "learned_jsonl": str(self.learned_jsonl),
            "counts": counts,
        }
