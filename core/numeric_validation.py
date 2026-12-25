"""Single source of truth for numeric extraction, canonicalization, and comparison."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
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

_NUM_KM = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)*)([KkMm])\b")
_YEAR_RE = re.compile(r"(?:1[89]|20)\d{2}")
_NUM_KM_LIMIT = 64
_PROOFREAD_KM = _NUM_KM
_TRANSLATE_KM = _NUM_KM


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


def _num_km_forms(match: re.Match[str]) -> tuple[str, str] | None:
    raw, suffix = match.group(1), match.group(2).lower()
    parts = re.split(r"[.,]", raw)

    def _fmt(number: float) -> str:
        return str(int(number)) if float(number).is_integer() else str(number)

    try:
        if len(parts) == 2 and len(parts[1]) != 3:
            value = float(parts[0] + "." + parts[1])
            value_form = parts[0] + "." + parts[1]
        else:
            value = float(raw.replace(",", ""))
            value_form = _fmt(value)
        mult = 1000 if suffix == "k" else 1_000_000
        return value_form, _fmt(value * mult)
    except (ValueError, OverflowError):
        return None


def num__km_expand(text: str, limit: int = _NUM_KM_LIMIT) -> list[str]:
    """Expand K/M abbreviations without combinatorial blowup (deterministic cap)."""
    if not _NUM_KM.search(text):
        return [text]
    cap = max(1, int(limit or _NUM_KM_LIMIT))
    out: list[str] = []
    seen: set[str] = set()
    stack: list[str] = [text]
    while stack and len(out) < cap:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        match = _NUM_KM.search(current)
        if not match:
            out.append(current)
            continue
        forms = _num_km_forms(match)
        if forms is None:
            out.append(current)
            continue
        for form in reversed(list(dict.fromkeys(forms))):
            stack.append(current[: match.start()] + form + current[match.end() :])
    return out


def num__km_split(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Separate K/M tokens: fixed text plus per-token (raw, expanded) choices."""
    accepted: list[tuple[int, int, tuple[str, str]]] = []
    for match in _NUM_KM.finditer(text):
        forms = _num_km_forms(match)
        if forms is None:
            continue
        tail_match = re.match(r"[.,]\d+(?:[.,]\d+)*", text[match.end() :])
        tail = tail_match.group(0) if tail_match else ""
        sign = ""
        if (
            (match.start() > 0 and text[match.start() - 1] in "+-−")
            and (match.start() < 2 or not re.match(r"\w", text[match.start() - 2]))
        ):
            sign = text[match.start() - 1]
        accepted.append(
            (match.start(), match.end() + len(tail), (sign + forms[0] + tail, sign + forms[1] + tail))
        )
    if not accepted:
        return text, []

    pieces: list[str] = []
    options: list[tuple[str, str]] = []
    last = 0
    for start, end, choice in accepted:
        pieces.append(text[last:start])
        pieces.append("x")
        last = end
        options.append(choice)
    pieces.append(text[last:])
    return "".join(pieces), options


def _num_maxflow(graph: list[list[list[int]]], source: int, sink: int) -> int:
    flow = 0
    n = len(graph)
    while True:
        level = [-1] * n
        level[source] = 0
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for v, cap, _rev in graph[u]:
                if cap > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    queue.append(v)
        if level[sink] < 0:
            return flow

        index = [0] * n

        def _dfs(u: int, pushed: int, index: list[int] = index, level: list[int] = level) -> int:
            if u == sink:
                return pushed
            while index[u] < len(graph[u]):
                edge = graph[u][index[u]]
                v, cap, rev = edge
                if cap > 0 and level[v] == level[u] + 1:
                    got = _dfs(v, min(pushed, cap))
                    if got:
                        edge[1] -= got
                        graph[v][rev][1] += got
                        return got
                index[u] += 1
            return 0

        while True:
            pushed = _dfs(source, 10**18)
            if not pushed:
                break
            flow += pushed


def num__assignments_feasible(
    fixed: Mapping[str, int] | Iterable[str],
    options: Sequence[Iterable[str | None]],
    low: Mapping[str, int],
    high: Mapping[str, int],
) -> bool:
    """Check fixed + per-token choice counts stay inside [low, high] per number."""
    fixed_counts = Counter(fixed)
    folded: list[tuple[str, ...]] = []
    for option in options:
        keys = tuple(dict.fromkeys(k for k in option if k is not None))
        if not keys:
            continue
        if len(keys) == 1:
            fixed_counts[keys[0]] += 1
        else:
            folded.append(keys)

    keyset = set(fixed_counts) | set(low) | set(high)
    for option in folded:
        keyset.update(option)

    low_need: dict[str, int] = {}
    high_cap: dict[str, int] = {}
    for key in keyset:
        base = fixed_counts.get(key, 0)
        lo = max(0, int(low.get(key, 0)) - base)
        hi = int(high.get(key, 0)) - base
        if hi < 0 or hi < lo:
            return False
        low_need[key] = lo
        high_cap[key] = hi

    item_count = len(folded)
    if item_count == 0:
        return all(need == 0 for need in low_need.values())

    keys = sorted(keyset)
    key_node = {key: 2 + item_count + i for i, key in enumerate(keys)}
    sink = 2 + item_count + len(keys)
    source = 0
    super_source, super_sink = sink + 1, sink + 2
    graph: list[list[list[int]]] = [[] for _ in range(super_sink + 1)]
    balance: Counter[int] = Counter()

    def _add_edge(u: int, v: int, cap: int) -> None:
        graph[u].append([v, cap, len(graph[v])])
        graph[v].append([u, 0, len(graph[u]) - 1])

    def _add_bounded(u: int, v: int, lo: int, hi: int) -> None:
        if hi > lo:
            _add_edge(u, v, hi - lo)
        balance[u] -= lo
        balance[v] += lo

    for i, option in enumerate(folded):
        node = 1 + i
        _add_bounded(source, node, 1, 1)
        for key in option:
            _add_bounded(node, key_node[key], 0, 1)
    for key in keys:
        _add_bounded(key_node[key], sink, low_need[key], high_cap[key])
    _add_bounded(sink, source, 0, item_count)

    total = 0
    for node in range(sink + 1):
        value = balance.get(node, 0)
        if value > 0:
            _add_edge(super_source, node, value)
            total += value
        elif value < 0:
            _add_edge(node, super_sink, -value)
    return _num_maxflow(graph, super_source, super_sink) == total


def numeric__counter(plain: Any) -> Counter[str]:
    """Counter of canonical numeric tokens in mixed EN/HU plain text."""
    source = unicodedata.normalize("NFKC", str(plain or ""))

    def _join_thousands(match: re.Match[str]) -> str:
        j = match.start()
        while j > 0 and source[j - 1].isdigit():
            j -= 1
        if j >= 2 and source[j - 1] in "-‐‑‒–—−" and source[j - 2].isalpha():
            return match.group(0)
        return ""

    source = re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", _join_thousands, source)
    counts: Counter[str] = Counter()
    for match in re.finditer(r"(?:(?<!\w)[+−\-])?\d+(?:[.,]\d+)*", source):
        counts[numeric__canonical(match.group(0), "auto")] += 1
    return counts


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


def numeric__translations_match(plain: str, out: str) -> bool:
    oc = numeric__counter(out)
    word_counts = numeric__number_words_count(out, HU_NUMBER_WORDS)
    fixed_text, km_options = num__km_split(plain)

    def _key_of(value: str) -> str | None:
        return next(iter(numeric__counter(value)), None)

    fixed = numeric__counter(fixed_text)
    options = [
        tuple(key for key in (_key_of(val) for val in choice) if key is not None)
        for choice in km_options
    ]
    en_words = numeric__number_words_count(plain, EN_NUMBER_WORDS, trailing=True)
    low = Counter({key: 1 for key in oc if not en_words.get(key, 0)})
    high = Counter(oc)
    high.update(word_counts)
    return num__assignments_feasible(fixed, options, low, high)


__all__ = [
    "EN_NUMBER_WORDS",
    "HU_NUMBER_WORDS",
    "NUMBER_CITATION",
    "NUMBER_EN",
    "NUMBER_HU",
    "_NUM_KM",
    "_NUM_KM_LIMIT",
    "_PROOFREAD_KM",
    "_TRANSLATE_KM",
    "_num_km_forms",
    "_num_maxflow",
    "md__numbers",
    "num__assignments_feasible",
    "num__km_expand",
    "num__km_split",
    "numeric__canonical",
    "numeric__compare",
    "numeric__counter",
    "numeric__counts",
    "numeric__equal",
    "numeric__number_words_count",
    "numeric__translations_match",
    "numeric__values",
    "reconcile_numeric_deltas",
]
