"""Immutable Hungarian terminology knowledge-base models and strict TSV table loaders."""
from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class GlossaryEntry:
    source_term: str
    canonical_hu: str
    domain: str = "general"


@dataclass(frozen=True, slots=True)
class KeepEnglishEntry:
    term: str
    allow_hungarian_inflection: bool = True
    domain: str = "general"


@dataclass(frozen=True, slots=True)
class FalseFriendEntry:
    source_term: str
    forbidden_hu: str
    preferred_hu: str
    context_keywords: tuple[str, ...] = ()
    domain: str = "general"


@dataclass(frozen=True, slots=True)
class AcceptedVariantEntry:
    source_term: str
    variant_hu: str
    domain: str = "general"


@dataclass(frozen=True, slots=True)
class DomainRuleEntry:
    domain: str
    source_term: str
    preferred_hu: str
    context_keywords: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DntRuleEntry:
    src_pattern: str
    hyphenate_suffix: bool = False
    domain: str = "general"
    article: str = ""


@dataclass(frozen=True, slots=True)
class StyleRuleEntry:
    trigger_pattern: str
    bad_pattern: str
    preferred_pattern: str
    domain: str = "general"
    is_regex: bool = False


@dataclass(frozen=True, slots=True)
class TerminologyKnowledgeBase:
    """Immutable terminology tables separated from morphological analysis."""

    glossary: tuple[GlossaryEntry, ...] = ()
    keep_english: tuple[KeepEnglishEntry, ...] = ()
    false_friends: tuple[FalseFriendEntry, ...] = ()
    accepted_variants: tuple[AcceptedVariantEntry, ...] = ()
    domain_rules: tuple[DomainRuleEntry, ...] = ()
    dnt_rules: tuple[DntRuleEntry, ...] = ()
    style_rules: tuple[StyleRuleEntry, ...] = ()

    @classmethod
    def from_directory(cls, directory: str | Path) -> TerminologyKnowledgeBase:
        base = Path(directory)
        return cls(
            glossary=_load_glossary(base / "glossary.tsv"),
            keep_english=_load_keep_english(base / "keep_english.tsv"),
            false_friends=_load_false_friends(base / "false_friends.tsv"),
            accepted_variants=_load_accepted_variants(base / "accepted_variants.tsv"),
            domain_rules=_load_domain_rules(base / "domain_rules.tsv"),
            dnt_rules=_load_dnt_rules(base / "dnt.tsv"),
            style_rules=_load_style_rules(base / "style_rules.tsv"),
        )


def _read_tsv(
    path: Path,
    *,
    required_columns: Sequence[str],
) -> list[tuple[int, dict[str, str]]]:
    """Read a strict UTF-8, tab-separated table with a validated header."""
    if not path.exists():
        return []
    if not path.is_file():
        raise ValueError(f"Terminology table is not a file: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            try:
                header = next(reader)
            except StopIteration:
                return []
            columns = [column.strip() for column in header]
            if not any(columns):
                return []
            if any(not column for column in columns):
                raise ValueError(f"{path}: header contains an empty column name")
            if len(set(columns)) != len(columns):
                raise ValueError(f"{path}: header contains duplicate column names")
            missing = [name for name in required_columns if name not in columns]
            if missing:
                joined = ", ".join(missing)
                raise ValueError(f"{path}: missing required column(s): {joined}")
            rows: list[tuple[int, dict[str, str]]] = []
            for line_number, fields in enumerate(reader, start=2):
                if not fields or not any(field.strip() for field in fields):
                    continue
                if len(fields) != len(columns):
                    raise ValueError(
                        f"{path}:{line_number}: expected {len(columns)} tab-separated "
                        f"fields, got {len(fields)}"
                    )
                rows.append(
                    (
                        line_number,
                        {
                            column: value.strip()
                            for column, value in zip(columns, fields, strict=True)
                        },
                    )
                )
            return rows
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: file is not valid UTF-8") from exc
    except csv.Error as exc:
        raise ValueError(f"{path}: malformed TSV: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"{path}: unable to read terminology table: {exc}") from exc


def _require_fields(
    row: dict[str, str],
    fields: Sequence[str],
    *,
    path: Path,
    line_number: int,
) -> None:
    missing = [field for field in fields if not row.get(field)]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{path}:{line_number}: missing required value(s): {joined}")


def _parse_bool(raw: str, *, path: Path, line_number: int, column: str) -> bool:
    lowered = raw.lower()
    if lowered in {"1", "true", "yes"}:
        return True
    if lowered in {"0", "false", "no"}:
        return False
    raise ValueError(
        f"{path}:{line_number}: invalid boolean value for {column}: {raw!r}"
    )


def _split_keywords(raw: str) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(
        keyword.strip().lower() for keyword in raw.split(",") if keyword.strip()
    )


def _load_glossary(path: Path) -> tuple[GlossaryEntry, ...]:
    entries: list[GlossaryEntry] = []
    for line_number, row in _read_tsv(
        path,
        required_columns=("source_term", "canonical_hu", "domain"),
    ):
        _require_fields(
            row,
            ("source_term", "canonical_hu"),
            path=path,
            line_number=line_number,
        )
        entries.append(
            GlossaryEntry(
                source_term=row["source_term"],
                canonical_hu=row["canonical_hu"],
                domain=row["domain"] or "general",
            )
        )
    return tuple(entries)


def _load_keep_english(path: Path) -> tuple[KeepEnglishEntry, ...]:
    entries: list[KeepEnglishEntry] = []
    for line_number, row in _read_tsv(
        path,
        required_columns=("term", "allow_hungarian_inflection", "domain"),
    ):
        _require_fields(
            row,
            ("term", "allow_hungarian_inflection"),
            path=path,
            line_number=line_number,
        )
        entries.append(
            KeepEnglishEntry(
                term=row["term"],
                allow_hungarian_inflection=_parse_bool(
                    row["allow_hungarian_inflection"],
                    path=path,
                    line_number=line_number,
                    column="allow_hungarian_inflection",
                ),
                domain=row["domain"] or "general",
            )
        )
    return tuple(entries)


def _load_false_friends(path: Path) -> tuple[FalseFriendEntry, ...]:
    entries: list[FalseFriendEntry] = []
    for line_number, row in _read_tsv(
        path,
        required_columns=(
            "source_term",
            "forbidden_hu",
            "preferred_hu",
            "context_keywords",
            "domain",
        ),
    ):
        _require_fields(
            row,
            ("source_term", "forbidden_hu", "preferred_hu"),
            path=path,
            line_number=line_number,
        )
        entries.append(
            FalseFriendEntry(
                source_term=row["source_term"],
                forbidden_hu=row["forbidden_hu"],
                preferred_hu=row["preferred_hu"],
                context_keywords=_split_keywords(row["context_keywords"]),
                domain=row["domain"] or "general",
            )
        )
    return tuple(entries)


def _load_accepted_variants(path: Path) -> tuple[AcceptedVariantEntry, ...]:
    entries: list[AcceptedVariantEntry] = []
    for line_number, row in _read_tsv(
        path,
        required_columns=("source_term", "variant_hu", "domain"),
    ):
        _require_fields(
            row,
            ("source_term", "variant_hu"),
            path=path,
            line_number=line_number,
        )
        entries.append(
            AcceptedVariantEntry(
                source_term=row["source_term"],
                variant_hu=row["variant_hu"],
                domain=row["domain"] or "general",
            )
        )
    return tuple(entries)


def _load_domain_rules(path: Path) -> tuple[DomainRuleEntry, ...]:
    entries: list[DomainRuleEntry] = []
    for line_number, row in _read_tsv(
        path,
        required_columns=("domain", "source_term", "preferred_hu", "context_keywords"),
    ):
        _require_fields(
            row,
            ("source_term", "preferred_hu"),
            path=path,
            line_number=line_number,
        )
        entries.append(
            DomainRuleEntry(
                domain=row["domain"] or "general",
                source_term=row["source_term"],
                preferred_hu=row["preferred_hu"],
                context_keywords=_split_keywords(row["context_keywords"]),
            )
        )
    return tuple(entries)


def _load_dnt_rules(path: Path) -> tuple[DntRuleEntry, ...]:
    entries: list[DntRuleEntry] = []
    for line_number, row in _read_tsv(
        path,
        required_columns=("src_pattern", "hyphenate_suffix", "domain"),
    ):
        _require_fields(row, ("src_pattern",), path=path, line_number=line_number)
        article = row.get("article", "").strip().lower()
        if article not in {"", "a", "az"}:
            raise ValueError(
                f"{path}:{line_number}: invalid article value: {article!r} "
                "(expected 'a', 'az', or empty)"
            )
        entries.append(
            DntRuleEntry(
                src_pattern=row["src_pattern"],
                hyphenate_suffix=_parse_bool(
                    row["hyphenate_suffix"] or "0",
                    path=path,
                    line_number=line_number,
                    column="hyphenate_suffix",
                ),
                domain=row["domain"] or "general",
                article=article,
            )
        )
    return tuple(entries)


def _load_style_rules(path: Path) -> tuple[StyleRuleEntry, ...]:
    entries: list[StyleRuleEntry] = []
    for line_number, row in _read_tsv(
        path,
        required_columns=("bad_pattern", "preferred_pattern", "domain"),
    ):
        _require_fields(
            row, ("bad_pattern", "preferred_pattern"),
            path=path, line_number=line_number,
        )
        is_regex = (
            _parse_bool(
                row["is_regex"] or "0",
                path=path,
                line_number=line_number,
                column="is_regex",
            )
            if "is_regex" in row
            else False
        )
        if is_regex:
            try:
                compiled = re.compile(row["bad_pattern"], re.IGNORECASE)
            except re.error as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid regex in bad_pattern: {exc}"
                ) from exc
            if compiled.search("") is not None:
                raise ValueError(
                    f"{path}:{line_number}: style regex must not match empty string"
                )
        entries.append(
            StyleRuleEntry(
                trigger_pattern=row.get("trigger_pattern", ""),
                bad_pattern=row["bad_pattern"],
                preferred_pattern=row["preferred_pattern"],
                domain=row["domain"] or "general",
                is_regex=is_regex,
            )
        )
    return tuple(entries)


__all__ = [
    "AcceptedVariantEntry",
    "DntRuleEntry",
    "DomainRuleEntry",
    "FalseFriendEntry",
    "GlossaryEntry",
    "KeepEnglishEntry",
    "StyleRuleEntry",
    "TerminologyKnowledgeBase",
]
