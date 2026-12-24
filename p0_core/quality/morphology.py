"""Hungarian morphological analyzer protocol, HuSpaCy adapter, and deterministic suffix fallback."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

_WORD_RE = re.compile(r"[0-9A-Za-zÁÉÍÓÖŐÚÜŰáéíóöőúüű\-]+")
_ALPHA_NUM_WORD_RE = re.compile(r"[0-9A-Za-zÁÉÍÓÖŐÚÜŰáéíóöőúüű]+")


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
            "beli", "atok", "etek", "otok", "ötök", "unk", "ünk", "juk", "jük",
            "aink", "eink", "aitok", "eitek", "aik", "eik", "ának", "ének",
            "ában", "ében", "ából", "éből", "ához", "éhez", "ától", "étől",
            "áról", "éről", "áig", "éig", "aként", "eként", "ként",
            "val", "vel", "szal", "szel", "csal", "csel", "kal", "kel",
            "gal", "gel", "tal", "tel", "zal", "zel", "sal", "sel",
            "ral", "rel", "lal", "lel", "mal", "mel", "nal", "nel",
            "bal", "bel", "dal", "del", "fal", "fel", "jal", "jel",
            "pal", "pel", "cal", "cel", "zá", "zé",
            "nak", "nek", "ban", "ben", "ból", "ből", "ról", "ről",
            "tól", "től", "hoz", "hez", "höz", "nál", "nél",
            "ba", "be", "ra", "re", "ig", "ul", "ül", "kor", "ott", "ért",
            "vá", "vé", "okat", "eket", "öket", "akat",
            "om", "em", "öm", "am", "od", "ed", "öd", "ad",
            "ja", "je", "ai", "ei", "ok", "ek", "ök", "ak",
            "ot", "et", "öt", "on", "en", "ön", "t", "k", "a", "e", "i",
        },
        key=len,
        reverse=True,
    )
)

_MIN_STEM_LENGTH = 2
_MAX_SUFFIX_PASSES = 6
_FINAL_VOWEL_RESTORE = {"á": "a", "é": "e"}
_KEEP_FINAL_LONG_VOWEL = frozenset({
    "alá", "elé", "felé", "köré", "mellé", "mögé", "fölé", "elébe",
})
# Single-letter vowel endings are usually part of the Hungarian stem (ráta, hiba);
# stripping them turns base forms into unrelated fragments.
_SKIP_SINGLE_VOWEL_SUFFIXES = frozenset({"a", "e", "i"})


def strip_hungarian_suffixes(token: str) -> str:
    """Return a deterministic lemma approximation for one lower-case token.

    Only the longest matching inflectional suffix is removed per token.  This
    keeps stems such as ``korszak`` and ``ráta`` predictable while still
    normalising common case/plural endings and restoring stem-final vowel
    lengthening (``rátával`` -> ``ráta``, ``hibát`` -> ``hiba``).
    """
    if not token or any(character.isdigit() for character in token):
        return token
    current = token
    stripped_any = False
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
            if suffix in _SKIP_SINGLE_VOWEL_SUFFIXES:
                continue
            if (
                current.endswith(suffix)
                and len(current) - len(suffix) >= _MIN_STEM_LENGTH
            ):
                stripped = current[: -len(suffix)]
                if stripped and not stripped.endswith("-"):
                    candidate = stripped
                    break
    if candidate is not None and candidate != current:
        current = candidate
        stripped_any = True
    if (
        stripped_any
        and len(current) >= 3
        and current not in _KEEP_FINAL_LONG_VOWEL
        and current[-1] in _FINAL_VOWEL_RESTORE
    ):
        current = current[:-1] + _FINAL_VOWEL_RESTORE[current[-1]]
    return current


class DeterministicHungarianAnalyzer:
    """Offline deterministic Hungarian lemmatizer using suffix stripping."""

    @property
    def available(self) -> bool:
        return True

    def analyze(self, text: str) -> tuple[MorphologicalToken, ...]:
        tokens: list[MorphologicalToken] = []
        for match in _ALPHA_NUM_WORD_RE.finditer(text):
            raw = match.group(0)
            tokens.append(
                MorphologicalToken(
                    text=raw,
                    lemma=strip_hungarian_suffixes(raw.lower()),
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


def is_keep_english_inflection(token_lower: str, term_lower: str) -> bool:
    """Return True when token_lower is term_lower plus known Hungarian suffixes."""
    if not token_lower or not term_lower:
        return False
    if token_lower == term_lower:
        return True
    if not token_lower.startswith(term_lower):
        return False
    remainder = token_lower[len(term_lower):]
    remainder = remainder.removeprefix("-")
    if not remainder:
        return True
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


__all__ = [
    "DeterministicHungarianAnalyzer",
    "HuSpaCyAnalyzer",
    "MorphologicalAnalyzer",
    "MorphologicalToken",
    "NullMorphologicalAnalyzer",
    "is_keep_english_inflection",
    "strip_hungarian_suffixes",
]
