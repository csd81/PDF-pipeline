"""Zero-dependency bulk bitext importer (.tsv, .jsonl, .tmx) into centralized SQLite FTS5 KB.

Filters every aligned EN->HU pair through fast deterministic QA admission gates
(length bounds, untranslated-copy check, length ratio, numeric equality, LaTeX
math preservation, and optional negation polarity check) before batch-inserting
into ``kb/knowledge.sqlite3`` with explicit ``trust_tier`` isolation.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from p0_core.knowledge_home import (
    TRUST_TIER_BULK,
    KnowledgeStore,
    resolve_knowledge_db_path,
)
from p0_core.numeric_validation import numeric__equal
from p0_core.quality.math_validation import MathValidator
from p0_core.semantic_qa import negation_mismatch

SUPPORTED_BITEXT_EXTS = frozenset({".tsv", ".jsonl", ".tmx"})
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


@dataclass(frozen=True, slots=True)
class AdmissionConfig:
    """Deterministic quality filters applied before admitting bitext into the KB."""

    min_chars: int = 8
    max_chars: int = 2500
    min_length_ratio: float = 0.45
    max_length_ratio: float = 2.25
    ratio_min_source_chars: int = 30
    check_numbers: bool = True
    check_math: bool = True
    check_negation: bool = True
    source_lang: str = "en"
    target_lang: str = "hu"


@dataclass
class IngestStats:
    files_processed: int = 0
    total_seen: int = 0
    accepted: int = 0
    added: int = 0
    updated: int = 0
    skipped_lower_trust: int = 0
    rejected_by_reason: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        rejected = sum(self.rejected_by_reason.values())
        return {
            "files_processed": self.files_processed,
            "total_seen": self.total_seen,
            "accepted": self.accepted,
            "rejected": rejected,
            "acceptance_rate": round(self.accepted / self.total_seen, 4) if self.total_seen else 0.0,
            "added": self.added,
            "updated": self.updated,
            "skipped_lower_trust": self.skipped_lower_trust,
            "rejected_by_reason": dict(sorted(self.rejected_by_reason.items())),
        }


def check_bitext_pair(
    source_en: str,
    target_hu: str,
    *,
    cfg: AdmissionConfig | None = None,
    math_validator: MathValidator | None = None,
) -> str | None:
    """Return None if pair passes deterministic QA admission, else a short rejection reason."""
    c = cfg or AdmissionConfig()
    src = " ".join(str(source_en or "").split())
    tgt = " ".join(str(target_hu or "").split())
    if not src or not tgt:
        return "empty"
    if len(src) < c.min_chars or len(tgt) < c.min_chars:
        return "too_short"
    if len(src) > c.max_chars or len(tgt) > c.max_chars:
        return "too_long"

    if src.casefold() == tgt.casefold() and any(ch.isalpha() for ch in src):
        return "untranslated_copy"

    if len(src) >= c.ratio_min_source_chars:
        ratio = len(tgt) / max(len(src), 1)
        if ratio < c.min_length_ratio or ratio > c.max_length_ratio:
            return "length_ratio"

    if c.check_math and any(tok in src or tok in tgt for tok in ("$", "\\[", "\\(")):
        mv = math_validator if math_validator is not None else MathValidator()
        if mv.validate_segment("bitext", src, tgt):
            return "math_mismatch"

    if c.check_numbers and not numeric__equal(
        src, tgt, source_lang=c.source_lang, target_lang=c.target_lang
    ):
        return "numeric_mismatch"

    if c.check_negation and negation_mismatch(
        src, tgt, source_language=c.source_lang, target_language=c.target_lang
    ):
        return "negation_mismatch"

    return None


def _iter_tsv_pairs(path: Path) -> Iterator[tuple[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        first = next(reader, None)
        if first is None:
            return
        lowered = [c.strip().lower() for c in first]
        src_idx, tgt_idx = 0, 1
        is_header = False
        for s_name in ("source_en", "source_text", "source", "en"):
            if s_name in lowered:
                src_idx = lowered.index(s_name)
                is_header = True
                break
        for t_name in ("approved_hu", "target_hu", "target_text", "target", "hu"):
            if t_name in lowered:
                tgt_idx = lowered.index(t_name)
                is_header = True
                break
        if not is_header and len(first) >= 2:
            yield first[0], first[1]
        for row in reader:
            if len(row) > max(src_idx, tgt_idx):
                yield row[src_idx], row[tgt_idx]


def _iter_jsonl_pairs(path: Path) -> Iterator[tuple[str, str]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, Mapping):
                continue
            src = (
                obj.get("source_en")
                or obj.get("source_text")
                or obj.get("source")
                or obj.get("en")
                or ""
            )
            tgt = (
                obj.get("approved_hu")
                or obj.get("target_hu")
                or obj.get("target_text")
                or obj.get("target")
                or obj.get("hu")
                or ""
            )
            yield str(src), str(tgt)


def _iter_tmx_pairs(
    path: Path, *, source_lang: str = "en", target_lang: str = "hu"
) -> Iterator[tuple[str, str]]:
    """Stream Translation Memory eXchange (.tmx) files with constant memory via iterparse."""
    src_prefix = source_lang.strip().lower()
    tgt_prefix = target_lang.strip().lower()
    for _event, elem in ET.iterparse(str(path), events=("end",)):
        tag = elem.tag.rsplit("}", 1)[-1].lower()
        if tag != "tu":
            continue
        src_text = ""
        tgt_text = ""
        for tuv in elem:
            if tuv.tag.rsplit("}", 1)[-1].lower() != "tuv":
                continue
            lang = str(
                tuv.attrib.get(_XML_LANG) or tuv.attrib.get("lang") or ""
            ).strip().lower()
            seg_text = ""
            for child in tuv:
                if child.tag.rsplit("}", 1)[-1].lower() == "seg":
                    seg_text = "".join(child.itertext())
                    break
            if lang == src_prefix or lang.startswith(f"{src_prefix}-"):
                src_text = seg_text
            elif lang == tgt_prefix or lang.startswith(f"{tgt_prefix}-"):
                tgt_text = seg_text
        if src_text or tgt_text:
            yield src_text, tgt_text
        elem.clear()


def iter_bitext_pairs(
    path: Path, *, source_lang: str = "en", target_lang: str = "hu"
) -> Iterator[tuple[str, str]]:
    ext = path.suffix.lower()
    if ext == ".tsv":
        yield from _iter_tsv_pairs(path)
    elif ext == ".jsonl":
        yield from _iter_jsonl_pairs(path)
    elif ext == ".tmx":
        yield from _iter_tmx_pairs(path, source_lang=source_lang, target_lang=target_lang)
    else:
        raise ValueError(f"Unsupported bitext format: {path.suffix!r}")


def _collect_input_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_BITEXT_EXTS:
            raise ValueError(f"Unsupported file extension: {input_path.suffix!r}")
        return [input_path]
    if input_path.is_dir():
        files = sorted(
            p for p in input_path.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_BITEXT_EXTS
        )
        if not files:
            raise ValueError(f"No .tsv/.jsonl/.tmx files found under {input_path}")
        return files
    raise FileNotFoundError(f"Input path not found: {input_path}")


def ingest_bitext(
    input_path: Path | str,
    *,
    store: KnowledgeStore | None = None,
    kb_dir: Path | str | None = None,
    domain: str = "ml",
    trust_tier: int = TRUST_TIER_BULK,
    admission: AdmissionConfig | None = None,
    batch_size: int = 2000,
    dry_run: bool = False,
) -> IngestStats:
    """Filter aligned bitext file(s) through deterministic QA and load into KnowledgeStore."""
    files = _collect_input_files(Path(input_path).resolve())
    cfg = admission or AdmissionConfig()
    mv = MathValidator()
    target_store = store
    if target_store is None and not dry_run:
        db_path = resolve_knowledge_db_path({"kb_dir": str(kb_dir)} if kb_dir else None)
        target_store = KnowledgeStore(db_path)

    stats = IngestStats()
    rejections: Counter[str] = Counter()
    batch: list[dict[str, Any]] = []
    flush_size = max(1, int(batch_size or 2000))

    def _flush() -> None:
        if not batch or dry_run or target_store is None:
            batch.clear()
            return
        res = target_store.record_examples_batch(
            batch,
            default_trust_tier=trust_tier,
            default_domain=domain,
        )
        stats.added += res["added"]
        stats.updated += res["updated"]
        stats.skipped_lower_trust += res["skipped_lower_trust"]
        batch.clear()

    for file_path in files:
        stats.files_processed += 1
        project_id = f"bitext:{file_path.stem}"
        for idx, (src, tgt) in enumerate(
            iter_bitext_pairs(file_path, source_lang=cfg.source_lang, target_lang=cfg.target_lang),
            start=1,
        ):
            stats.total_seen += 1
            reason = check_bitext_pair(src, tgt, cfg=cfg, math_validator=mv)
            if reason is not None:
                rejections[reason] += 1
                continue
            stats.accepted += 1
            if not dry_run:
                batch.append({
                    "source_en": src,
                    "approved_hu": tgt,
                    "draft_hu": "",
                    "trust_tier": trust_tier,
                    "domain": domain,
                    "project_id": project_id,
                    "alignment_id": f"{file_path.stem}:{idx}",
                })
                if len(batch) >= flush_size:
                    _flush()

    _flush()
    stats.rejected_by_reason = dict(rejections)
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m p0_core.kb_ingest",
        description="Bulk bitext importer (.tsv/.jsonl/.tmx) with deterministic QA admission & trust tiers.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a .tsv, .jsonl, or .tmx file, or a directory of aligned book files.",
    )
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=None,
        help="Centralized Knowledge Home directory (default: <repo>/kb or PIPELINE_KB_DIR).",
    )
    parser.add_argument("--domain", default="ml", help="Domain tag (default: ml).")
    parser.add_argument(
        "--trust-tier",
        type=int,
        choices=(1, 2, 3),
        default=TRUST_TIER_BULK,
        help="1=human, 2=curated gold book, 3=bulk aligned bitext (default: 3).",
    )
    parser.add_argument("--batch-size", type=int, default=2000, help="SQLite transaction batch size.")
    parser.add_argument(
        "--allow-negation-mismatch",
        action="store_true",
        help="Disable the EN/HU negation parity filter (useful for literary/idiomatic books).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run admission filters and print stats without writing to SQLite.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    admission = AdmissionConfig(check_negation=not args.allow_negation_mismatch)
    stats = ingest_bitext(
        args.input,
        kb_dir=args.kb_dir,
        domain=args.domain,
        trust_tier=args.trust_tier,
        admission=admission,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats.to_dict(), indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "SUPPORTED_BITEXT_EXTS",
    "AdmissionConfig",
    "IngestStats",
    "check_bitext_pair",
    "ingest_bitext",
    "iter_bitext_pairs",
]

if __name__ == "__main__":
    sys.exit(main())
