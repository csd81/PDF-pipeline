"""Hungarian terminology validation and knowledge-base loading.

The knowledge base is immutable tab-separated data. Morphological analysis is
injected through :class:`MorphologicalAnalyzer`; a deterministic suffix
stripper is available as an offline fallback when an external backend is not
installed. The validator itself never calls an LLM directly except through an
optional injected :class:`TerminologyAdjudicator`.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from p0_core.quality.models import Category, Detector, QualityIssue, Severity

_WORD_RE = re.compile(r"[0-9A-Za-zÁÉÍÓÖŐÚÜŰáéíóöőúüű\-]+")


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
class TerminologyKnowledgeBase:
    """Immutable terminology tables separated from morphological analysis."""

    glossary: tuple[GlossaryEntry, ...] = ()
    keep_english: tuple[KeepEnglishEntry, ...] = ()
    false_friends: tuple[FalseFriendEntry, ...] = ()
    accepted_variants: tuple[AcceptedVariantEntry, ...] = ()
    domain_rules: tuple[DomainRuleEntry, ...] = ()

    @classmethod
    def from_directory(cls, directory: str | Path) -> TerminologyKnowledgeBase:
        base = Path(directory)
        return cls(
            glossary=_load_glossary(base / "glossary.tsv"),
            keep_english=_load_keep_english(base / "keep_english.tsv"),
            false_friends=_load_false_friends(base / "false_friends.tsv"),
            accepted_variants=_load_accepted_variants(base / "accepted_variants.tsv"),
            domain_rules=_load_domain_rules(base / "domain_rules.tsv"),
        )


def _read_tsv(
    path: Path,
    *,
    required_columns: Sequence[str],
) -> list[tuple[int, dict[str, str]]]:
    """Read a strict UTF-8, tab-separated table with a validated header.

    Missing files yield an empty table so optional terminology tables can be
    absent. Blank lines are ignored; malformed headers or row widths raise
    ``ValueError`` mentioning the file and line number.
    """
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


@dataclass(frozen=True, slots=True)
class MorphologicalToken:
    """Single Hungarian token with lemma and half-open [start, end) character offsets."""

    text: str
    lemma: str
    start: int
    end: int


class MorphologicalAnalyzer(Protocol):
    """Injectable CPU-capable Hungarian morphological backend (e.g., HuSpaCy, emtsv)."""

    @property
    def available(self) -> bool: ...

    def analyze(self, text: str) -> tuple[MorphologicalToken, ...]: ...


class NullMorphologicalAnalyzer:
    """Explicit fallback when no Hungarian morphological backend is installed."""

    @property
    def available(self) -> bool:
        return False

    def analyze(self, text: str) -> tuple[MorphologicalToken, ...]:
        return tuple(
            MorphologicalToken(
                text=match.group(0),
                lemma=match.group(0).lower(),
                start=match.start(),
                end=match.end(),
            )
            for match in _WORD_RE.finditer(text)
        )


# Assimilated instrumental endings whose stem-final digraph must be restored.
_SUFFIX_REWRITES: tuple[tuple[str, str], ...] = (
    ("nnyel", "ny"),
    ("ggyel", "gy"),
    ("sszal", "sz"),
    ("sszel", "sz"),
    ("ccsal", "cs"),
    ("ccsel", "cs"),
)

# Ordered longest-first at import time; suffix chains may require several passes.
_HUNGARIAN_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            "beli",
            "atok",
            "etek",
            "otok",
            "ötök",
            "unk",
            "ünk",
            "juk",
            "jük",
            "aink",
            "eink",
            "aitok",
            "eitek",
            "aik",
            "eik",
            "ának",
            "ének",
            "ában",
            "ében",
            "ából",
            "éből",
            "ához",
            "éhez",
            "ától",
            "étől",
            "áról",
            "éről",
            "áig",
            "éig",
            "aként",
            "eként",
            "ként",
            "val",
            "vel",
            "szal",
            "szel",
            "csal",
            "csel",
            "kal",
            "kel",
            "gal",
            "gel",
            "tal",
            "tel",
            "zal",
            "zel",
            "sal",
            "sel",
            "ral",
            "rel",
            "lal",
            "lel",
            "mal",
            "mel",
            "nal",
            "nel",
            "bal",
            "bel",
            "dal",
            "del",
            "fal",
            "fel",
            "jal",
            "jel",
            "pal",
            "pel",
            "cal",
            "cel",
            "zá",
            "zé",
            "nak",
            "nek",
            "ban",
            "ben",
            "ból",
            "ből",
            "ról",
            "ről",
            "tól",
            "től",
            "hoz",
            "hez",
            "höz",
            "nál",
            "nél",
            "ba",
            "be",
            "ra",
            "re",
            "ig",
            "ul",
            "ül",
            "kor",
            "ott",
            "ért",
            "vá",
            "vé",
            "okat",
            "eket",
            "öket",
            "akat",
            "om",
            "em",
            "öm",
            "am",
            "od",
            "ed",
            "öd",
            "ad",
            "ja",
            "je",
            "ai",
            "ei",
            "ok",
            "ek",
            "ök",
            "ak",
            "ot",
            "et",
            "öt",
            "on",
            "en",
            "ön",
            "t",
            "k",
            "a",
            "e",
            "i",
        },
        key=len,
        reverse=True,
    )
)

_MIN_STEM_LENGTH = 2
_MAX_SUFFIX_PASSES = 6


def _strip_hungarian_suffixes(token: str) -> str:
    """Return a deterministic lemma approximation for one lower-case token.

    This is intentionally a conservative offline fallback, not a full
    morphological analyzer. It repeatedly removes productive Hungarian suffix
    chains while preserving a minimum stem and handling common assimilated
    instrumental endings such as ``függvénnyel`` and ``jeggyel``.
    """
    if not token or any(character.isdigit() for character in token):
        return token
    current = token
    for _ in range(_MAX_SUFFIX_PASSES):
        candidate: str | None = None
        for ending, replacement in _SUFFIX_REWRITES:
            if (
                current.endswith(ending)
                and len(current) - len(ending) >= _MIN_STEM_LENGTH
            ):
                rewritten = current[: -len(ending)] + replacement
                if not rewritten.endswith("-"):
                    candidate = rewritten
                    break
        if candidate is None:
            for suffix in _HUNGARIAN_SUFFIXES:
                if (
                    current.endswith(suffix)
                    and len(current) - len(suffix) >= _MIN_STEM_LENGTH
                ):
                    stripped = current[: -len(suffix)]
                    if stripped and not stripped.endswith("-"):
                        candidate = stripped
                        break
        if candidate is None or candidate == current:
            break
        current = candidate
    return current


class DeterministicHungarianAnalyzer:
    """Offline deterministic Hungarian lemmatizer using suffix stripping.

    Useful as the default fallback when HuSpaCy/emtsv and its models are not
    installed. It reports ``available == True`` because its output is fully
    deterministic, while :class:`NullMorphologicalAnalyzer` remains available
    as an explicit "no morphology" mode for strict degradation tests.
    """

    @property
    def available(self) -> bool:
        return True

    def analyze(self, text: str) -> tuple[MorphologicalToken, ...]:
        tokens: list[MorphologicalToken] = []
        for match in _WORD_RE.finditer(text):
            raw = match.group(0)
            tokens.append(
                MorphologicalToken(
                    text=raw,
                    lemma=_strip_hungarian_suffixes(raw.lower()),
                    start=match.start(),
                    end=match.end(),
                )
            )
        return tuple(tokens)


class HuSpaCyAnalyzer:
    """Optional HuSpaCy backend; degrades cleanly when spacy/model is unavailable."""

    def __init__(self, model_name: str = "hu_core_news_lg") -> None:
        self._nlp = None
        self._unavailable_reason = ""
        try:
            import spacy  # type: ignore[import-not-found]
        except ImportError:
            self._unavailable_reason = "spacy_not_installed"
        except OSError:
            self._unavailable_reason = "spacy_import_failed"
        else:
            try:
                self._nlp = spacy.load(model_name, disable=["ner", "parser"])
            except Exception:  # noqa: BLE001 - optional model must degrade cleanly
                self._nlp = None
                self._unavailable_reason = "model_load_failed"

    @property
    def available(self) -> bool:
        return self._nlp is not None

    def analyze(self, text: str) -> tuple[MorphologicalToken, ...]:
        if self._nlp is None:
            return NullMorphologicalAnalyzer().analyze(text)
        doc = self._nlp(text)
        return tuple(
            MorphologicalToken(
                text=token.text,
                lemma=(token.lemma_ or token.text).lower(),
                start=token.idx,
                end=token.idx + len(token.text),
            )
            for token in doc
            if not token.is_space
        )


class TerminologyAdjudicator(Protocol):
    """Step 5 fallback: LLM adjudication for unresolved morphological/context cases."""

    def is_acceptable_translation(
        self,
        *,
        source_text: str,
        target_text: str,
        source_term: str,
        expected_hu: str,
    ) -> bool | None:
        """Return True if acceptable, False if incorrect, None if uncertain."""
        ...


@lru_cache(maxsize=1024)
def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)


def _find_exact_phrase_span(text: str, phrase: str) -> tuple[int, int] | None:
    if not phrase:
        return None
    match = _phrase_pattern(phrase).search(text)
    return (match.start(), match.end()) if match else None


def _find_lemma_sequence_span(
    tokens: Sequence[MorphologicalToken],
    target_lemmas: Sequence[str],
) -> tuple[int, int] | None:
    if not target_lemmas or len(tokens) < len(target_lemmas):
        return None
    width = len(target_lemmas)
    for index in range(len(tokens) - width + 1):
        window = tuple(token.lemma for token in tokens[index : index + width])
        if window == tuple(target_lemmas):
            return (
                tokens[index].start,
                tokens[index + width - 1].end,
            )
    return None


def _is_keep_english_inflection(token_lower: str, term_lower: str) -> bool:
    """Return True when token_lower is term_lower plus known Hungarian suffixes."""
    if not token_lower or not term_lower:
        return False
    if token_lower == term_lower:
        return True
    if not token_lower.startswith(term_lower):
        return False
    remainder = token_lower[len(term_lower):]
    if remainder.startswith("-"):
        remainder = remainder[1:]
    if not remainder:
        return True
    # Deterministic path search over productive suffix chains (e.g. -okkal).
    frontier = [remainder]
    seen: set[str] = set()
    for _ in range(_MAX_SUFFIX_PASSES):
        next_frontier: list[str] = []
        for current in frontier:
            if not current:
                return True
            if current in seen:
                continue
            seen.add(current)
            for suffix in _HUNGARIAN_SUFFIXES:
                if current == suffix:
                    return True
                if current.endswith(suffix) and len(current) > len(suffix):
                    next_frontier.append(current[: -len(suffix)])
        if not next_frontier:
            break
        frontier = next_frontier
    return False


def _matches_keep_english(
    target_text: str,
    tokens: Sequence[MorphologicalToken],
    entry: KeepEnglishEntry,
) -> bool:
    if _find_exact_phrase_span(target_text, entry.term) is not None:
        return True
    if not entry.allow_hungarian_inflection:
        return False
    term_lower = entry.term.lower()
    for token in tokens:
        # Accepts inflected hybrid forms such as "softmaxot", "dropouttal".
        if token.lemma == term_lower:
            return True
        if _is_keep_english_inflection(token.text.lower(), term_lower):
            return True
    return False


def _context_matches(source_lower: str, keywords: tuple[str, ...]) -> bool:
    if not keywords:
        return True
    return any(keyword in source_lower for keyword in keywords)


class TerminologyValidator:
    """Five-stage Hungarian terminology validator.

    Matching order:
    1. Context-sensitive false-friend checks (checked first for precision).
    2. Exact canonical glossary matching (with domain/context overrides).
    3. Accepted variant and permitted keep-English/hybrid matching.
    4. Morphological lemma matching for inflected Hungarian forms.
    5. Optional LLM adjudication for unresolved compounds/derivations.
    """

    def __init__(
        self,
        kb: TerminologyKnowledgeBase,
        *,
        analyzer: MorphologicalAnalyzer | None = None,
        adjudicator: TerminologyAdjudicator | None = None,
        domain: str = "general",
        require_morphology_backend: bool = False,
    ) -> None:
        self._kb = kb
        self._analyzer = (
            analyzer if analyzer is not None else NullMorphologicalAnalyzer()
        )
        self._adjudicator = adjudicator
        self._domain = domain
        self._require_morphology = require_morphology_backend
        self._variants_by_source: dict[str, list[str]] = {}
        for variant in kb.accepted_variants:
            if variant.domain in {"general", domain}:
                self._variants_by_source.setdefault(
                    variant.source_term.lower(), []
                ).append(variant.variant_hu)
        self._keep_en_by_term: dict[str, KeepEnglishEntry] = {
            entry.term.lower(): entry
            for entry in kb.keep_english
            if entry.domain in {"general", domain}
        }
        self._lemma_cache: dict[str, tuple[str, ...]] = {}

    def _lemmas_for(self, phrase: str) -> tuple[str, ...]:
        key = phrase.lower()
        if key not in self._lemma_cache:
            self._lemma_cache[key] = tuple(
                token.lemma for token in self._analyzer.analyze(phrase)
            )
        return self._lemma_cache[key]

    def _resolve_expected_hu(
        self,
        source_term: str,
        default_hu: str,
        source_lower: str,
    ) -> str:
        """Apply the most specific matching context-sensitive domain override."""
        source_key = source_term.lower()
        contextual: str | None = None
        fallback: str | None = None
        for rule in self._kb.domain_rules:
            if rule.domain not in {"general", self._domain}:
                continue
            if rule.source_term.lower() != source_key:
                continue
            if rule.context_keywords:
                if contextual is None and _context_matches(
                    source_lower, rule.context_keywords
                ):
                    contextual = rule.preferred_hu
            elif fallback is None:
                fallback = rule.preferred_hu
        if contextual is not None:
            return contextual
        return fallback if fallback is not None else default_hu

    def validate_segment(
        self,
        segment_id: str,
        source_text: str,
        target_text: str,
        *,
        document_revision: str | None = None,
    ) -> tuple[QualityIssue, ...]:
        issues: list[QualityIssue] = []
        source_lower = source_text.lower()
        target_tokens = self._analyzer.analyze(target_text)
        if self._require_morphology and not self._analyzer.available:
            issues.append(
                QualityIssue(
                    segment_id=segment_id,
                    category=Category.TERMINOLOGY,
                    subtype="morphology_backend_unavailable",
                    severity=Severity.MAJOR,
                    detector=Detector.DETERMINISTIC_RULE,
                    source_span="",
                    target_span="",
                    explanation="Required Hungarian morphological backend is unavailable.",
                    rule_id="TERM_MORPH_UNAVAILABLE",
                    document_revision=document_revision,
                    is_hard_gate=True,
                    is_repairable=False,
                )
            )
            return tuple(issues)

        # Stage 1 (contextual pre-check): high-precision false friends first.
        for false_friend in self._kb.false_friends:
            if false_friend.domain not in {"general", self._domain}:
                continue
            source_span = _find_exact_phrase_span(source_text, false_friend.source_term)
            if source_span is None or not _context_matches(
                source_lower, false_friend.context_keywords
            ):
                continue
            target_span = _find_exact_phrase_span(
                target_text, false_friend.forbidden_hu
            )
            if target_span is None and self._analyzer.available:
                target_span = _find_lemma_sequence_span(
                    target_tokens, self._lemmas_for(false_friend.forbidden_hu)
                )
            if target_span is not None:
                issues.append(
                    QualityIssue(
                        segment_id=segment_id,
                        category=Category.TERMINOLOGY,
                        subtype="false_friend",
                        severity=Severity.MAJOR,
                        detector=Detector.MORPHOLOGICAL_VALIDATOR,
                        source_span=source_text[source_span[0] : source_span[1]],
                        target_span=target_text[target_span[0] : target_span[1]],
                        source_char_span=source_span,
                        target_char_span=target_span,
                        explanation=(
                            f"False friend '{false_friend.forbidden_hu}' used for "
                            f"'{false_friend.source_term}' in domain '{self._domain}'."
                        ),
                        suggested_fix=false_friend.preferred_hu,
                        confidence=0.98,
                        rule_id="TERM_FALSE_FRIEND",
                        document_revision=document_revision,
                        is_hard_gate=False,
                        is_repairable=True,
                    )
                )

        # Stages 2 -> 3 -> 4 -> 5: glossary compliance.
        for entry in self._kb.glossary:
            if entry.domain not in {"general", self._domain}:
                continue
            source_span = _find_exact_phrase_span(source_text, entry.source_term)
            if source_span is None:
                continue
            expected_hu = self._resolve_expected_hu(
                entry.source_term, entry.canonical_hu, source_lower
            )
            # Stage 2: exact canonical match.
            if _find_exact_phrase_span(target_text, expected_hu) is not None:
                continue
            # Stage 3: accepted variant or permitted keep-English/hybrid term.
            variants = self._variants_by_source.get(entry.source_term.lower(), ())
            if any(
                _find_exact_phrase_span(target_text, variant) is not None
                for variant in variants
            ):
                continue
            keep_english = self._keep_en_by_term.get(entry.source_term.lower())
            if keep_english is not None and _matches_keep_english(
                target_text, target_tokens, keep_english
            ):
                continue
            # Stage 4: morphological lemma match (canonical + accepted variants).
            if self._analyzer.available:
                if (
                    _find_lemma_sequence_span(
                        target_tokens, self._lemmas_for(expected_hu)
                    )
                    is not None
                ):
                    continue
                if any(
                    _find_lemma_sequence_span(target_tokens, self._lemmas_for(variant))
                    is not None
                    for variant in variants
                ):
                    continue
            # Stage 5: optional LLM adjudication for unresolved compounds.
            if self._adjudicator is not None:
                verdict = self._adjudicator.is_acceptable_translation(
                    source_text=source_text,
                    target_text=target_text,
                    source_term=entry.source_term,
                    expected_hu=expected_hu,
                )
                if verdict is True:
                    continue
            issues.append(
                QualityIssue(
                    segment_id=segment_id,
                    category=Category.TERMINOLOGY,
                    subtype="incorrect_domain_term",
                    severity=Severity.MAJOR,
                    detector=Detector.MORPHOLOGICAL_VALIDATOR,
                    source_span=source_text[source_span[0] : source_span[1]],
                    target_span="",
                    source_char_span=source_span,
                    target_char_span=None,
                    explanation=(
                        f"Expected Hungarian term '{expected_hu}' for "
                        f"'{entry.source_term}' was not found "
                        f"(morphological_backend={self._analyzer.available})."
                    ),
                    suggested_fix=expected_hu,
                    confidence=0.95 if self._analyzer.available else 0.70,
                    rule_id="TERM_GLOSSARY_MISS",
                    document_revision=document_revision,
                    is_hard_gate=False,
                    is_repairable=True,
                )
            )
        return tuple(issues)
