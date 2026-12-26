"""Hungarian morphological analyzer protocol and Snowball-backed analyzer."""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Protocol

import snowballstemmer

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
    """Injectable CPU-capable Hungarian morphological backend."""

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

_MAX_SUFFIX_PASSES = 6
_HU_STEMMER = snowballstemmer.stemmer("hungarian")


@functools.lru_cache(maxsize=8192)
def strip_hungarian_suffixes(token: str) -> str:
    """Return a deterministic Hungarian stem via Snowball."""
    if not token or any(character.isdigit() for character in token):
        return token
    return _HU_STEMMER.stemWord(token.casefold())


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
    "MorphologicalAnalyzer",
    "MorphologicalToken",
    "NullMorphologicalAnalyzer",
    "is_keep_english_inflection",
    "strip_hungarian_suffixes",
]
