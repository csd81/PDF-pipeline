"""Deterministic pre-translation analysis: protected spans, NER/acronyms, glossary, and context."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from core.text_utils import MATH_SPAN_RE, fold_accents

# Protected token patterns (order matters: display math before inline math)
_PROTECTED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("math_display", re.compile(r"\$\$(?:\\.|[^\\])*?\$\$|\\\[(?:\\.|[^\\])*?\\\]")),
    ("math_inline", MATH_SPAN_RE),
    ("url", re.compile(r"https?://[^\s\)\]>\"']+")),
    ("reference", re.compile(r"\\(?:cite[a-zA-Z]*|ref|eqref|pageref|autoref|label)\*?(?:\[[^\]]*\])?\{[^{}]*\}")),
    ("footnote_anchor", re.compile(r"\[\^[^\]\n]+\]")),
    ("markdown_link", re.compile(r"!?\[[^\]\n]*\]\([^)\n]+\)")),
    ("inline_code", re.compile(r"`[^`\n]+`")),
    ("citation", re.compile(r"\[(?:\d+(?:\s*[-,]\s*\d+)*)\]|\([A-Z][A-Za-z-]+(?:\s+et\s+al\.)?,\s*\d{4}[a-z]?\)")),
)
_PROTECTED_COMBINED = re.compile(
    "|".join(f"(?:{pattern.pattern})" for _kind, pattern in _PROTECTED_PATTERNS), re.DOTALL
)

# Named entity & acronym patterns (deterministic, language-agnostic baseline)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:[/-][A-Z0-9]{2,})*\b")
_PROPER_NOUN_RE = re.compile(r"\b(?:[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+)\b")
_STANDARD_CODE_RE = re.compile(r"\b(?:ISO|IEC|IEEE|RFC)[\s/-]*\d+(?:[-:]\d+)*\b")
# All-caps words that are ordinary prose/title words rather than named entities.
_NON_ENTITY_CAPS = frozenset({
    "A", "AN", "AND", "AS", "AT", "BY", "FOR", "FROM", "IN", "INTO", "IS", "IT",
    "NO", "NOT", "OF", "ON", "OR", "THE", "THIS", "TO", "WITH", "VOL", "VOLUME",
    "LETTER", "LETTERS", "ARTICLE", "ARTICLES", "REVIEW", "RESEARCH", "NOTES",
    "RECEIVED", "ACCEPTED", "PUBLISHED", "FIGURE", "FIG", "TABLE", "ABSTRACT",
    "INTRODUCTION", "REFERENCES", "APPENDIX", "JANUARY", "FEBRUARY", "MARCH",
    "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER",
    "NOVEMBER", "DECEMBER", "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY",
    "FRIDAY", "SATURDAY", "SUNDAY",
})

# Multi-word Title Case phrases made only of these ordinary academic/domain
# words are section/topic names (e.g. "Language Models", "Deep Learning"),
# not named entities and must remain freely translatable.
_GENERIC_TITLE_WORDS = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "of", "for", "and",
    "deep", "learning", "language", "languages", "model", "models", "image",
    "images", "basics", "advanced", "neural", "network", "networks", "machine",
    "data", "science", "sciences", "computer", "vision", "natural", "processing",
    "reinforcement", "generative", "adversarial", "diffusion", "transformer",
    "transformers", "optimization", "probability", "statistics", "information",
    "theory", "calculus", "linear", "algebra", "mathematics", "tools", "preface",
    "installation", "notation", "introduction", "summary", "references", "appendix",
    "chapter", "chapters", "section", "sections", "part", "parts", "attention",
    "recurrent", "convolutional", "modern", "statistical", "foundations",
    "preliminaries", "guide", "performance", "computing", "programming", "dynamic",
    "systems", "recommender", "audio", "speech", "graph", "graphs", "predictive",
    "applied", "physics", "chemistry", "biology", "engineering", "analysis",
    "methods", "method", "applications", "application", "principles", "practice",
    "practices", "overview", "background", "conclusion", "discussion", "results",
    "experiments", "study", "modeling", "modelling", "artificial", "intelligence",
    "about", "one", "two", "three", "four", "five", "medium", "combining", "code",
    "target", "audience", "first", "second", "third", "edition", "contributors",
    "since", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "read", "later",
    "notebook", "notebooks", "disk", "space", "file", "explorer", "import",
    "imports", "standard", "specific", "framework", "frameworks", "use", "using",
    "how", "what", "why", "when", "where", "which", "who", "this", "that", "these",
    "those", "our", "your", "their", "its", "his", "her", "we", "you", "they",
    "is", "are", "be", "to", "from", "by", "with", "without", "as", "at", "or",
    "and", "but", "if", "then", "else", "in", "on", "into", "over", "under",
    "between", "among", "across", "through", "after", "before", "during", "while",
    "more", "most", "less", "least", "many", "much", "few", "several", "all",
    "any", "each", "every", "both", "other", "another", "such", "same", "different",
    "old", "good", "best", "better", "high", "low", "large", "small", "main", "key",
    "core", "basic", "simple", "general", "common", "practical", "hands-on",
    "content", "structure", "book", "books", "preface", "foundation", "foundations",
    "import", "imports", "framework", "frameworks", "explorer",
})

_HEADING_KINDS = frozenset({"title", "heading", "heading1", "heading2", "heading3", "heading4", "heading5", "heading6"})

_NON_TRANSLATABLE_KINDS = frozenset({
    "equation", "math", "formula", "inline_math", "display_math", "code",
    "reference", "references", "bibliography", "bibitem",
})
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)

# Leaked internal/retry instruction patterns that must never appear in output
_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("leaked_system_prompt", re.compile(r"\bSYSTEM\s+PROMPT\b", re.IGNORECASE)),
    ("leaked_ignore_instructions", re.compile(
        r"\b(?:ignore|disregard)\s+(?:all\s+)?(?:previous|prior)\s+instructions?\b", re.IGNORECASE)),
    ("leaked_assistant_prompt", re.compile(
        r"\bYou\s+are\s+(?:a|an)\s+(?:helpful\s+)?(?:assistant|translator|proofreader)\b", re.IGNORECASE)),
    ("leaked_json_instruction", re.compile(r"\breturn\s+(?:only\s+)?JSON\b", re.IGNORECASE)),
    ("leaked_chat_marker", re.compile(r"<<SYS>>|<\|system\|>|<\|assistant\|>|\[/?INST\]", re.IGNORECASE)),
)


def mask_protected(text: Any) -> str:
    """Same-length text with protected spans replaced by non-breaking-safe filler."""
    return _PROTECTED_COMBINED.sub(
        lambda m: re.sub(r"[^\n]", "x", m.group(0)), str(text or "")
    )


def extract_protected_tokens(text: str) -> list[dict[str, str]]:
    """Extract math, URLs, inline code, and citations that must survive translation verbatim."""
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    occupied: list[tuple[int, int]] = []
    for kind, pattern in _PROTECTED_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < seen_end and end > seen_start for seen_start, seen_end in occupied):
                continue
            token = match.group(0).strip()
            if token and token not in seen:
                seen.add(token)
                occupied.append((start, end))
                found.append({"kind": kind, "token": token})
    return found


def _is_heading_kind(kind: Any) -> bool:
    key = str(kind or "").strip().casefold()
    return key in _HEADING_KINDS or key.startswith("heading")


def extract_named_entities(text: str, *, kind: Any = "") -> list[str]:
    """Extract acronyms, standard codes, and multi-word capitalized proper nouns.

    Heading/title segments keep acronym/code detection but skip Title Case
    proper-noun matching, and generic academic/topic phrases are excluded so
    ordinary capitalized wording stays translatable.
    """
    entities: list[str] = []
    seen: set[str] = set()
    patterns = [_STANDARD_CODE_RE, _ACRONYM_RE]
    if not _is_heading_kind(kind):
        patterns.append(_PROPER_NOUN_RE)
    for pattern in patterns:
        for match in pattern.finditer(text):
            ent = match.group(0).strip()
            if pattern is _ACRONYM_RE and ent in _NON_ENTITY_CAPS:
                continue
            if pattern is _PROPER_NOUN_RE:
                words = ent.split()
                if words[-1] in {"Science", "Sciences"}:
                    continue
                if all(word.casefold() in _GENERIC_TITLE_WORDS for word in words):
                    continue
            if ent and ent not in seen:
                seen.add(ent)
                entities.append(ent)
    return entities


def has_translatable_letters(text: Any) -> bool:
    """Return True when text contains at least one letter outside protected tokens."""
    return bool(_LETTER_RE.search(mask_protected(text)))


def classify_segment(seg: Mapping[str, Any]) -> str:
    """Classify a segment as ``protected`` or ``translatable`` deterministically."""
    kind = str(seg.get("kind") or "").strip().casefold()
    if kind in _NON_TRANSLATABLE_KINDS:
        return "protected"
    return "translatable" if has_translatable_letters(seg.get("source_text") or "") else "protected"


def scan_leaked_instructions(text: Any) -> list[dict[str, Any]]:
    raw = str(text or "")
    return [
        {"code": code, "message": "Target text contains leaked internal instructions"}
        for code, pattern in _LEAK_PATTERNS if pattern.search(raw)
    ]


def analyze_segments(
    segments: Sequence[Mapping[str, Any]],
    *,
    glossary: Mapping[str, Any] | None = None,
    source_language: str = "en",
    target_language: str = "hu",
    style: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic pre-translation analysis across all segments.

    Returns a structured analysis artifact with per-segment classification,
    protected tokens, named entities, glossary hits, and adjacent-page context.
    """
    user_glossary = {str(k): v for k, v in (glossary or {}).items() if str(k).strip()}
    style_context = {"register": "academic", "domain": "general"}
    style_context.update({str(k): v for k, v in (style or {}).items() if v is not None})
    all_entities: dict[str, int] = {}
    glossary_occurrences: dict[str, int] = {term: 0 for term in user_glossary}
    segment_analyses: list[dict[str, Any]] = []

    for idx, seg in enumerate(segments):
        sid = str(seg.get("segment_id") or "")
        src = str(seg.get("source_text") or "")
        page = seg.get("page")

        protected = extract_protected_tokens(src)
        entities = extract_named_entities(src, kind=seg.get("kind"))
        for ent in entities:
            all_entities[ent] = all_entities.get(ent, 0) + 1

        src_lower = src.lower()
        glossary_hits = {}
        for term, target_term in user_glossary.items():
            if term.lower() in src_lower:
                glossary_hits[term] = target_term
                glossary_occurrences[term] += 1

        prev_seg = segments[idx - 1] if idx > 0 else None
        next_seg = segments[idx + 1] if idx + 1 < len(segments) else None
        adjacent_context = {
            "prev_segment_id": prev_seg.get("segment_id") if prev_seg else None,
            "prev_page": prev_seg.get("page") if prev_seg else None,
            "prev_snippet": str(prev_seg.get("source_text") or "")[-120:] if prev_seg else "",
            "next_segment_id": next_seg.get("segment_id") if next_seg else None,
            "next_page": next_seg.get("page") if next_seg else None,
            "next_snippet": str(next_seg.get("source_text") or "")[:120] if next_seg else "",
            "cross_page_continuation": bool(
                (prev_seg and prev_seg.get("page") != page)
                or (next_seg and next_seg.get("page") != page)
            ),
        }

        segment_analyses.append({
            "segment_id": sid,
            "page": page,
            "classification": classify_segment(seg),
            "protected_tokens": protected,
            "named_entities": entities,
            "glossary_hits": glossary_hits,
            "adjacent_context": adjacent_context,
        })

    glossary_entries = [
        {"source_term": term, "target_term": target_term,
         "occurrences": glossary_occurrences.get(term, 0)}
        for term, target_term in sorted(user_glossary.items())
    ]
    return {
        "schema_version": 1,
        "source_language": source_language,
        "target_language": target_language,
        "glossary": user_glossary,
        "glossary_entries": glossary_entries,
        "style": style_context,
        "named_entities": sorted(all_entities.keys()),
        "entity_frequencies": dict(sorted(all_entities.items())),
        "segments": segment_analyses,
    }


def _target_phrase_present(expected: str, target_text: str) -> bool:
    """Exact phrase match, accepting Hungarian suffixes on expected words."""
    expected = expected.strip().casefold()
    if not expected:
        return True
    lowered = target_text.casefold()
    if expected in lowered:
        return True
    expected_words = re.findall(r"[^\W_]+", expected)
    target_words = re.findall(r"[^\W_]+", lowered)
    if not expected_words or not target_words:
        return False
    span = len(expected_words)
    for start in range(0, len(target_words) - span + 1):
        window = target_words[start:start + span]
        if all(
            w == e
            or w.startswith(e)
            or fold_accents(w) == fold_accents(e)
            or fold_accents(w).startswith(fold_accents(e))
            for w, e in zip(window, expected_words)
        ):
            return True
    return False


def check_protected_and_glossary(
    segments: Sequence[Mapping[str, Any]],
    *,
    glossary: Mapping[str, Any] | None = None,
    decisions: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Validate protected tokens, glossary terms, and leaked instructions."""
    issues: list[dict[str, Any]] = []
    user_glossary = {str(k): v for k, v in (glossary or {}).items() if str(k).strip()}
    override_ids = set((decisions or {}).keys())

    for seg in segments:
        sid = str(seg.get("segment_id") or "")
        src = str(seg.get("source_text") or "")
        tgt = str(seg.get("target_text") or "")

        # 1. Protected tokens (math, URLs, inline code, citations) must survive verbatim
        for item in extract_protected_tokens(src):
            if item["token"] not in tgt:
                issues.append({
                    "code": "protected_token_missing",
                    "id": sid,
                    "kind": item["kind"],
                    "token": item["token"],
                })

        # 2. Named entities must survive (exact stems, target inflection allowed)
        for entity in extract_named_entities(src, kind=seg.get("kind")):
            if not _target_phrase_present(entity, tgt):
                issues.append({"code": "named_entity_missing", "id": sid, "entity": entity})

        # 3. Leaked instructions must never appear in output
        for leak in scan_leaked_instructions(tgt):
            issues.append({"code": leak["code"], "id": sid})

        # 4. Glossary adherence (human decisions take precedence over glossary)
        if sid not in override_ids:
            src_lower = src.lower()
            for term, expected_value in user_glossary.items():
                if term.lower() not in src_lower:
                    continue
                options = (
                    [str(v) for v in expected_value]
                    if isinstance(expected_value, (list, tuple)) else [str(expected_value)]
                )
                if not any(_target_phrase_present(option, tgt) for option in options):
                    issues.append({
                        "code": "glossary_term_missing",
                        "id": sid,
                        "source_term": term,
                        "expected_target_term": options,
                    })

    return issues
