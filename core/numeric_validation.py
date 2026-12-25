"""Single source of truth for numeric extraction, canonicalization, and comparison."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from decimal import Decimal, InvalidOperation
from typing import Any

MD_MARK = re.compile(r"@(\d+)@")

NUMBER_CITATION = re.compile(r"\[\s*\^?\d+(?:\s*[,;–—−-]\s*\^?\d+)*\s*\]")
NUMBER_EN = re.compile(
    r"(?P<sign>(?<![\w])[+\-−])?"
    r"(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?"
    r"|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?P<percent>[   ]*%)?"
)
NUMBER_HU = re.compile(
    r"(?P<sign>(?<![\w])[+\-−])?"
    r"(?P<number>\d{1,3}(?:[   ]\d{3})+(?:,\d+)?(?:[eE][+-]?\d+)?"
    r"|\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)"
    r"(?P<percent>[   ]*%)?"
)
_HU_SPACES = re.compile(r"[   ]")

EN_NUMBER_WORDS: dict[str, str] = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
HU_NUMBER_WORDS: dict[str, str] = {
    "egy": "1",
    "kettő": "2",
    "két": "2",
    "három": "3",
    "négy": "4",
    "öt": "5",
    "hat": "6",
    "hét": "7",
    "nyolc": "8",
    "kilenc": "9",
    "tíz": "10",
}

_YEAR_RE = re.compile(r"(?:1[89]|20)\d{2}")


def _auto_canonical_spelling(text: str) -> str:
    cleaned = re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", "", text)
    if "," in cleaned and "." in cleaned:
        last = max(cleaned.rfind(","), cleaned.rfind("."))
        return re.sub(r"[.,]", "", cleaned[:last]) + "." + cleaned[last + 1 :]
    sep = "," if "," in cleaned else ("." if "." in cleaned else None)
    if not sep:
        return cleaned
    parts = cleaned.split(sep)
    if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and parts[0] not in ("", "0")):
        return "".join(parts)
    if len(parts) == 2:
        return parts[0] + "." + parts[1]
    return "".join(parts)


def numeric__canonical(raw: Any, lang: str = "auto") -> str:
    text = unicodedata.normalize("NFKC", str(raw or "")).strip()
    lang_norm = str(lang or "auto").strip().lower()
    sign = ""
    if text.startswith(("-", "−")):
        sign = "-"
        text = text[1:].lstrip()
    elif text.startswith("+"):
        sign = "+"
        text = text[1:].lstrip()

    percent = ""
    if text.endswith("%"):
        percent = "%"
        text = text[:-1].strip()

    if lang_norm == "hu":
        text = _HU_SPACES.sub("", text).replace(",", ".")
    elif lang_norm == "en":
        text = text.replace(",", "")
    else:
        text = _auto_canonical_spelling(text)

    try:
        canonical = format(Decimal(text).normalize(), "f")
    except InvalidOperation:
        canonical = text
    if canonical in ("0", "-0", "+0"):
        sign = ""
    return f"{sign}{canonical}{percent}"


def numeric__values(text: Any, lang: str = "en") -> list[str]:
    source = NUMBER_CITATION.sub(" ", str(text or ""))
    lang_norm = str(lang or "en").strip().lower()
    pattern = NUMBER_HU if lang_norm == "hu" else NUMBER_EN
    return [numeric__canonical(match.group(0), lang_norm) for match in pattern.finditer(source)]


def numeric__counts(text: Any, lang: str = "en") -> Counter[str]:
    return Counter(numeric__values(text, lang))


def reconcile_numeric_deltas(
    src_counts: Counter[Any],
    missing_counter: Counter[Any],
    extra_counter: Counter[Any],
    target_text: Any,
    *,
    target_lang: str,
    allow_number_words: bool = True,
    number_of_key: Callable[[Any], str | None] = str,
) -> tuple[Counter[Any], Counter[Any]]:
    """Apply spelled-out target numeral and repeated source-year tolerances."""
    missing = Counter(missing_counter)
    extra = Counter(extra_counter)
    tgt_lang_norm = str(target_lang or "").strip().lower()
    if missing and allow_number_words:
        words = HU_NUMBER_WORDS if tgt_lang_norm == "hu" else (
            EN_NUMBER_WORDS if tgt_lang_norm == "en" else {}
        )
        tgt_words = numeric__number_words_count(target_text, words) if words else Counter()
        for key, count in list(missing.items()):
            num_str = number_of_key(key)
            if not num_str or num_str == "1" or num_str not in tgt_words:
                continue
            take = min(count, tgt_words[num_str])
            if take:
                remaining = count - take
                if remaining:
                    missing[key] = remaining
                else:
                    del missing[key]
    if not missing:
        def _is_repeated_year(key: Any) -> bool:
            num_str = number_of_key(key)
            return bool(num_str and _YEAR_RE.fullmatch(num_str) and key in src_counts)

        extra = Counter({
            key: count for key, count in extra.items()
            if not _is_repeated_year(key)
        })
    return missing, extra


def numeric__compare(
    source: Any,
    target: Any,
    source_lang: str = "en",
    target_lang: str = "hu",
) -> dict[str, Any]:
    src_lang_norm = str(source_lang or "en").strip().lower()
    tgt_lang_norm = str(target_lang or "hu").strip().lower()
    src = numeric__counts(source, src_lang_norm)
    tgt = numeric__counts(target, tgt_lang_norm)
    missing_counter, extra_counter = reconcile_numeric_deltas(
        src, src - tgt, tgt - src, target, target_lang=tgt_lang_norm,
    )
    missing = sorted(missing_counter.elements())
    extra = sorted(extra_counter.elements())
    return {
        "match": not missing and not extra,
        "missing": missing,
        "extra": extra,
        "source": dict(src),
        "target": dict(tgt),
    }


def numeric__equal(
    source: Any,
    target: Any,
    source_lang: str = "en",
    target_lang: str = "hu",
) -> bool:
    return bool(numeric__compare(source, target, source_lang=source_lang, target_lang=target_lang)["match"])


def md__numbers(s: str) -> Iterator[str]:
    raw = unicodedata.normalize("NFKC", MD_MARK.sub(" ", s))
    raw = re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", "", raw)
    for num in re.findall(r"(?:(?<!\w)[+−-])?\d+(?:[.,]\d+)*", raw):
        prev = None
        while prev != num:
            prev = num
            num = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", num)
        parts = re.split("[.,]", num)
        if len(parts) == 2 and (len(parts[1]) != 3 or parts[0].lstrip("+-−") == "0"):
            num = ".".join(parts)
        yield num.replace("−", "-")



def numeric__number_words_count(
    text: Any,
    table: Mapping[str, str],
    *,
    trailing: bool = False,
) -> Counter[str]:
    out: Counter[str] = Counter()
    raw = str(text or "")
    for word, digit in table.items():
        pattern = r"(?i)(?<!\w)" + re.escape(word) + (r"(?!\w)" if trailing else "")
        count = len(re.findall(pattern, raw))
        if count:
            out[digit] += count
    return out


__all__ = [
    "EN_NUMBER_WORDS",
    "HU_NUMBER_WORDS",
    "NUMBER_CITATION",
    "NUMBER_EN",
    "NUMBER_HU",
    "md__numbers",
    "numeric__canonical",
    "numeric__compare",
    "numeric__counts",
    "numeric__equal",
    "numeric__number_words_count",
    "numeric__values",
    "reconcile_numeric_deltas",
]
