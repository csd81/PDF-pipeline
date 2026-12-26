"""Deterministic quality checks returning flat pipeline issue dicts."""
# ruff: noqa: E501, E701, E702
from __future__ import annotations
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any
from core.execution import run_bounded
from core.numeric_validation import numeric__canonical, reconcile_numeric_deltas
from core.text_utils import fold_accents
from quality.terminology_kb import TerminologyKnowledgeBase
Severity = Enum("Severity", {"CRITICAL": "critical", "MAJOR": "major", "MINOR": "minor", "NEUTRAL": "neutral"}, type=str)
Category = Enum("Category", {"ACCURACY": "accuracy", "TERMINOLOGY": "terminology", "LINGUISTIC": "linguistic", "STYLE": "style", "MATHEMATICS": "mathematics", "STRUCTURE": "structure"}, type=str)
Detector = Enum("Detector", {"HUMAN_ADJUDICATION": "human_adjudication", "DETERMINISTIC_RULE": "deterministic_rule", "MORPHOLOGICAL_VALIDATOR": "morphological_validator", "STRONG_REASONING_JUDGE": "strong_reasoning_judge",
                             "ECONOMICAL_LLM_JUDGE": "economical_llm_judge", "EMBEDDING_ANOMALY": "embedding_anomaly"}, type=str)
Decision = Enum("Decision", {"PASS": "pass", "REPAIR": "repair", "REWORK": "rework", "REJECT": "reject", "MANUAL_REVIEW": "manual_review"}, type=str)
Register = Enum("Register", {"ACADEMIC_PLURAL": "academic_plural", "ACADEMIC_IMPERSONAL": "academic_impersonal", "INFORMAL_SINGULAR": "informal_singular", "FORMAL_SINGULAR": "formal_singular", "PRESERVE_SOURCE": "preserve_source"}, type=str)
@dataclass(frozen=True, slots=True)
class QualityIssue:
    segment_id: str; category: Category; subtype: str; severity: Severity; detector: Detector
    source_span: str; target_span: str; explanation: str
    source_char_span: tuple[int, int] | None = None; target_char_span: tuple[int, int] | None = None
    suggested_fix: str | None = None; confidence: float | None = None; rule_id: str | None = None
    document_revision: str | None = None; is_hard_gate: bool = False; is_repairable: bool = True
_SEVERITY_RANK = {Severity.CRITICAL: 0, Severity.MAJOR: 1, Severity.MINOR: 2, Severity.NEUTRAL: 3}
_DETECTOR_PRECEDENCE = {detector: index for index, detector in enumerate(Detector)}
_COMPATIBLE = frozenset({frozenset({Category.ACCURACY, Category.TERMINOLOGY}), frozenset({Category.LINGUISTIC, Category.STYLE})})
def _mk(seg: str, cat: Category, subtype: str, rule_id: str, explanation: str, **kw: Any) -> QualityIssue:
    return QualityIssue(seg, cat, subtype, kw.pop("sev", Severity.MINOR), kw.pop("det", Detector.DETERMINISTIC_RULE), kw.pop("source_span", ""), kw.pop("target_span", ""), explanation, kw.pop("source_char", None), kw.pop("target_char", None), kw.pop("fix", None), kw.pop("confidence", None), rule_id, kw.pop("revision", None), kw.pop("hard", False), kw.pop("repairable", True))
# --- Structural patterns ---
_PLACEHOLDER_RE = re.compile(r"\{\{[^{}]+\}\}|\{\d+\}|\[\[[A-Z0-9_:\-]+\]\]|__[A-Z0-9_]+__|<[A-Z][A-Z0-9_]*>")
_LATEX_CITE_RE = re.compile(r"\\cite[a-z*]*\{([^}]+)\}")
_BRACKET_CITE_RE = re.compile(r"\[(\d+(?:\s*[,–\-]\s*\d+)*)\]")
_LATEX_REF_RE = re.compile(r"\\(?:eq|auto|c|C|name|page)?ref\{([^}]+)\}")
_REF_ID = r"[A-Z]?\d+(?:\.\d+)*(?:\.?[a-z])?"
_REF_ITEM = rf"\(?{_REF_ID}\)?\.?(?:-[a-záéíóöőúüű]{{1,4}})?"
_REF_IDS = rf"{_REF_ITEM}(?:\s*(?:,|and|&|or|és|vagy|illetve|–|—|-)(?:\s+(?:a|az|the))?\s*{_REF_ITEM})*"
_EN_KIND = r"Figures?|Figs?\.?|Tables?|Tabs?\.?|Equations?|Eqs?\.?|Sections?|Secs?\.?|Chapters?|Chs?\.?|Appendix|Appendices|Algorithms?|Theorems?|Lemmas?"
_EN_REF_RE = re.compile(rf"\b(?P<kind>{_EN_KIND})\s*(?P<ids>{_REF_IDS})", re.IGNORECASE)
_EN_PRE_REF_RE = re.compile(rf"(?<!\w)(?P<ids>{_REF_IDS})[ \t]+(?P<kind>{_EN_KIND})\b", re.IGNORECASE)
_HU_KIND = r"(?:ábr\w*|táblázat\w*|egyenlet\w*|szakasz\w*|fejezet\w*|függelék\w*|algoritmus\w*|tétel\w*|lemma\w*)"
_HU_REF_RE = re.compile(rf"(?:(?P<ids_pre>{_REF_IDS})\s+(?P<kind_post>{_HU_KIND})\b" rf"|\b(?P<kind_pre>{_HU_KIND})\s*\(?(?P<id_post>{_REF_ID})\)?\.?(?:-[a-záéíóöőúüű]{{1,4}})?)", re.IGNORECASE)
_REF_PREFIXES = (("ábr", "figure"), ("táblázat", "table"), ("egyenlet", "equation"), ("szakasz", "section"), ("fejezet", "chapter"), ("függelék", "appendix"), ("algoritmus", "algorithm"), ("tétel", "theorem"), ("lemma", "lemma"), ("appendices", "appendix"), ("appendix", "appendix"), ("figure", "figure"), ("fig", "figure"), ("table", "table"), ("tab", "table"), ("equation", "equation"), ("eq", "equation"), ("section", "section"), ("sec", "section"), ("chapter", "chapter"), ("ch", "chapter"))
_SIGN_CHARS = r"+\-\u2212\uff0d\ufe63\uff0b"
_NUMBER_UNIT_RE = re.compile(rf"(?<![^\W_\\])(?P<num>[{_SIGN_CHARS}]?\d+(?:[.,\u00a0\u202f ]\d{{3}})*(?:[.,]\d+)?(?:[eE][{_SIGN_CHARS}]?\d+)?)(?:(?i:st|nd|rd|th))?(?:\s*(?P<unit>%|°C|°F|K|nm|µm|um|mm|cm|m|km|mg|g|kg|ms|s|Hz|kHz|MHz|GHz|KB|MB|GB|TB|FLOPs|bits?|bytes?))?(?![^\W_])")
def _mask(text: str) -> str:
    from quality.math_validation import mask_math_spans
    return mask_math_spans(text)
def _canonical_kind(raw: str) -> str:
    cleaned = raw.casefold().strip().rstrip(".")
    return next((canonical for prefix, canonical in _REF_PREFIXES if cleaned.startswith(prefix)), cleaned)
def _ref_parts(match: re.Match[str], loc: str) -> tuple[str, str]:
    if loc == "en": return _canonical_kind(match.group("kind")), match.group("ids")
    kind = _canonical_kind(match.group("kind_post") or match.group("kind_pre") or "")
    ids = match.group("ids_pre") if match.group("kind_post") else (match.group("id_post") or "")
    return kind, ids
def _extract_refs(text: str, loc: str) -> Counter[tuple[str, str]]:
    refs = Counter(("latex_ref", match.group(1).strip()) for match in _LATEX_REF_RE.finditer(text))
    masked = _mask(text)
    for pattern in ((_EN_REF_RE, _EN_PRE_REF_RE) if loc == "en" else (_HU_REF_RE,)):
        for match in pattern.finditer(masked):
            kind, ids = _ref_parts(match, loc)
            for rid in re.findall(_REF_ID, ids):
                refs[(kind, re.sub(r"\.([a-z])$", r"\1", rid))] += 1
    return refs
def _extract_numbers_units(text: str, loc: str) -> Counter[tuple[str, str]]:
    masked = _mask(text)
    for pattern in (_PLACEHOLDER_RE, _LATEX_CITE_RE, _LATEX_REF_RE, _BRACKET_CITE_RE, _EN_REF_RE, _EN_PRE_REF_RE, _HU_REF_RE):
        masked = pattern.sub(" ", masked)
    out: Counter[tuple[str, str]] = Counter()
    for match in _NUMBER_UNIT_RE.finditer(masked):
        num = numeric__canonical(match.group("num"), lang=loc)
        unit = (match.group("unit") or "").strip()
        out[(num, {"bits": "bit", "bytes": "byte", "µm": "um"}.get(unit, unit))] += 1
    return out
def _counter_issue(seg: str, cat: Category, subtype: str, rule_id: str, label: str, src: Counter[Any], tgt: Counter[Any], revision: str | None, sev: Severity = Severity.MAJOR) -> QualityIssue:  # noqa: PLR0913, PLR0917
    missing, extra = dict(src - tgt), dict(tgt - src)
    return _mk(seg, cat, subtype, rule_id, f"{label} mismatch (missing={missing}, extra={extra}).", sev=sev, source_span=str(missing) if missing else "", target_span=str(extra) if extra else "", hard=True, revision=revision)
def _citations(text: str) -> Counter[str]:
    counts: Counter[str] = Counter(f"latex:{key.strip()}" for m in _LATEX_CITE_RE.finditer(text) for key in m.group(1).split(",") if key.strip())
    for match in _BRACKET_CITE_RE.finditer(_mask(text)):
        counts[f"bracket:[{re.sub(r'[ ]+', '', match.group(1))}]"] += 1
    return counts
def _word_matches(w: str, e: str) -> bool:
    return w == e or w.startswith(e) or fold_accents(w) == fold_accents(e) or fold_accents(w).startswith(fold_accents(e))
def _target_phrase_present(expected: str, target_text: str) -> bool:  # noqa: PLR0911
    """Exact phrase match, accepting Hungarian suffixes on expected words."""
    expected = expected.strip().casefold()
    if not expected: return True
    lowered = target_text.casefold()
    if expected in lowered: return True
    expected_words, target_words = re.findall(r"[^\W_]+", expected), re.findall(r"[^\W_]+", lowered)
    if not expected_words or not target_words: return False
    span = len(expected_words)
    for start in range(0, len(target_words) - span + 1):
        if all(_word_matches(w, e) for w, e in zip(target_words[start:start + span], expected_words)): return True
    return False
def _fidelity_issues(segment_id: str, source_text: str, target_text: str, kind: Any, revision: str | None) -> list[QualityIssue]:
    from pipeline.pre_translation import extract_named_entities, extract_protected_tokens, scan_leaked_instructions
    issues: list[QualityIssue] = []
    for item in extract_protected_tokens(source_text):
        if item["token"] not in target_text: issues.append(_mk(segment_id, Category.STRUCTURE, "protected_token_missing", "protected_token_missing", f"Protected token missing: {item['token']}", sev=Severity.CRITICAL, source_span=item["token"], hard=True, revision=revision))
    for ent in extract_named_entities(source_text, kind=kind):
        if not _target_phrase_present(ent, target_text): issues.append(_mk(segment_id, Category.TERMINOLOGY, "named_entity_missing", "named_entity_missing", f"Named entity missing: {ent}", sev=Severity.MAJOR, source_span=ent, hard=True, revision=revision))
    for leak in scan_leaked_instructions(target_text):
        issues.append(_mk(segment_id, Category.STRUCTURE, leak["code"], leak["code"], leak["message"], sev=Severity.CRITICAL, hard=True, revision=revision))
    return issues
def _placeholder_issues(segment_id: str, source_text: str, target_text: str, revision: str | None) -> list[QualityIssue]:
    src_ph = Counter(m.group(0) for m in _PLACEHOLDER_RE.finditer(source_text))
    tgt_ph = Counter(m.group(0) for m in _PLACEHOLDER_RE.finditer(target_text))
    if src_ph == tgt_ph: return []
    return [_counter_issue(segment_id, Category.STRUCTURE, "placeholder_mismatch", "STRUCT_PLACEHOLDER_MISMATCH", "Protected placeholders", src_ph, tgt_ph, revision, Severity.CRITICAL)]
def _citation_issues(segment_id: str, source_text: str, target_text: str, revision: str | None) -> list[QualityIssue]:
    src_c, tgt_c = _citations(source_text), _citations(target_text)
    if src_c == tgt_c: return []
    return [_counter_issue(segment_id, Category.STRUCTURE, "citation_mismatch", "STRUCT_CITATION_MISMATCH", "Citations", src_c, tgt_c, revision)]
def _elided_reference(source_text: str, src_loc: str, tgt_loc: str, src_refs: Counter[tuple[str, str]], tgt_refs: Counter[tuple[str, str]]) -> str | None:
    if not (src_loc == "en" and tgt_loc == "hu" and not src_refs and sum(tgt_refs.values()) == 1): return None
    (rkind, rid), _ = next(iter(tgt_refs.items()))
    if rkind in {"table", "figure", "section", "equation"} and re.match(rf"^\s*{re.escape(rid)}(?=\s|$)", source_text): return rid
    return None
def _cross_reference_issues(segment_id: str, source_text: str, target_text: str, src_loc: str, tgt_loc: str, revision: str | None) -> tuple[list[QualityIssue], str | None]:  # noqa: PLR0913, PLR0917
    src_refs, tgt_refs = _extract_refs(source_text, src_loc), _extract_refs(target_text, tgt_loc)
    elided = _elided_reference(source_text, src_loc, tgt_loc, src_refs, tgt_refs)
    if elided is not None: tgt_refs = Counter()
    if src_refs == tgt_refs: return [], elided
    return [_counter_issue(segment_id, Category.STRUCTURE, "broken_cross_reference", "STRUCT_CROSS_REF_MISMATCH", "Cross-references", src_refs, tgt_refs, revision)], elided
def _number_issues(segment_id: str, source_text: str, target_text: str, locs: tuple[str, str], revision: str | None, elided: str | None) -> list[QualityIssue]:  # noqa: PLR0913, PLR0917
    src_loc, tgt_loc = locs
    number_source = re.sub(rf"^\s*{re.escape(elided)}(?=\s|$)", " ", source_text, count=1) if elided else source_text
    s_nums, t_nums = _extract_numbers_units(number_source, src_loc), _extract_numbers_units(target_text, tgt_loc)
    missing, extra = reconcile_numeric_deltas(s_nums, s_nums - t_nums, t_nums - s_nums, target_text, target_lang=tgt_loc, allow_number_words=(src_loc == "en" and tgt_loc == "hu"), number_of_key=lambda key: key[0] if key[1] == "" else None)
    if not (missing or extra): return []
    return [_counter_issue(segment_id, Category.ACCURACY, "number_or_unit_mismatch", "STRUCT_NUMBER_UNIT_MISMATCH", "Prose numbers or units", missing, extra, revision)]
def _structural_segment_issues(segment_id: str, source_text: str, target_text: str, *, source_locale: str = "en", target_locale: str = "hu", check_cross_references: bool = True, check_numbers_and_units: bool = True, check_placeholders: bool = True, check_citations: bool = True, document_revision: str | None = None, kind: Any = "",) -> list[QualityIssue]:  # noqa: PLR0913, PLR0917
    issues = _fidelity_issues(segment_id, source_text, target_text, kind, document_revision)
    src_loc, tgt_loc = str(source_locale or "en").lower(), str(target_locale or "hu").lower()
    if check_placeholders: issues.extend(_placeholder_issues(segment_id, source_text, target_text, document_revision))
    if check_citations: issues.extend(_citation_issues(segment_id, source_text, target_text, document_revision))
    elided: str | None = None
    if check_cross_references:
        ref_issues, elided = _cross_reference_issues(segment_id, source_text, target_text, src_loc, tgt_loc, document_revision); issues.extend(ref_issues)
    if check_numbers_and_units: issues.extend(_number_issues(segment_id, source_text, target_text, (src_loc, tgt_loc), document_revision, elided))
    return issues
def _structural_document_issues(source_map: dict[str, str], target_map: dict[str, str], revision: str | None) -> tuple[list[QualityIssue], bool]:
    issues: list[QualityIssue] = []
    source_empty = not any(text.strip() for text in source_map.values())
    if source_empty: issues.append(_mk("<document>", Category.STRUCTURE, "empty_source_document", "STRUCT_EMPTY_SOURCE_DOCUMENT", "Source document has no non-empty source segments; mandatory structural validation cannot complete.", sev=Severity.CRITICAL, hard=True, repairable=False, revision=revision))
    for sid in sorted(source_map):
        src = source_map[sid]
        if sid not in target_map: issues.append(_mk(sid, Category.STRUCTURE, "missing_segment", "STRUCT_MISSING_SEGMENT", f"Source segment '{sid}' is missing from target translation.", sev=Severity.CRITICAL, source_span=src, hard=True, revision=revision))
        elif src.strip() and not target_map[sid].strip(): issues.append(_mk(sid, Category.STRUCTURE, "empty_translation", "STRUCT_EMPTY_TRANSLATION", f"Non-empty source segment '{sid}' has an empty translation.", sev=Severity.CRITICAL, source_span=src, hard=True, revision=revision))
    for sid in sorted(set(target_map) - set(source_map)): issues.append(_mk(sid, Category.STRUCTURE, "unexpected_segment", "STRUCT_UNEXPECTED_SEGMENT", f"Target contains unexpected segment ID '{sid}' not present in source.", sev=Severity.MAJOR, target_span=target_map[sid], hard=True, revision=revision))
    return issues, not source_empty
# --- Hungarian linguistic & register patterns ---
_INFORMAL_RE = re.compile(r"\b(tekintsd|nézd\s+meg|vedd\s+észre|figyeld\s+meg|számítsd\s+ki|helyettesítsd|képzeld\s+el|tedd\s+fel|gondold\s+végig|ellenőrizd|használd|alkalmazd|válaszd|vizsgáld\s+meg|próbáld\s+ki|te\s+is|téged|neked|tiéd|számodra)\b", re.IGNORECASE)
_FORMAL_RE = re.compile(r"\b(tekintse|nézze\s+meg|vegye\s+észre|figyelje\s+meg|számítsa\s+ki|helyettesítse|képzelje\s+el|tegye\s+fel|gondolja\s+végig|ellenőrizze|ön|önt|önnek|önök|önöket|önöknek|számára\s+ön)\b", re.IGNORECASE)
_PLURAL_RE = re.compile(r"\b(tekintsük|látjuk|láthatjuk|vegyük\s+észre|figyeljük\s+meg|számítsuk\s+ki|helyettesítsük|képzeljük\s+el|tegyük\s+fel|definiáljuk|vizsgáljuk\s+meg|alkalmazzuk|használjuk|belátjuk|megmutatjuk)\b", re.IGNORECASE)
_IMPERSONAL_RE = re.compile(r"\b(látható|megállapítható|belátható|észrevehető|megfigyelhető|kimutatható|következik|adódik|kiszámítható)\b", re.IGNORECASE)
_REGISTER_PATTERNS = ((Register.INFORMAL_SINGULAR, _INFORMAL_RE), (Register.FORMAL_SINGULAR, _FORMAL_RE), (Register.ACADEMIC_PLURAL, _PLURAL_RE), (Register.ACADEMIC_IMPERSONAL, _IMPERSONAL_RE))
_LING_RULES: tuple[tuple[str, re.Pattern[str], Category, str, Severity, re.Pattern[str] | None, str], ...] = (
    ("LING_CALQUE_PASSIVE_KERUL", re.compile(r"\bkerül(?:nek|t|tek)?\s+[a-záéíóöőúüű]+(?:ásra|ésre|ázásra|ezésre)\b", re.I), Category.LINGUISTIC, "english_calque", Severity.MINOR, None, "Overused passive calque ('kerül + -ásra/-ésre')."),
    ("LING_CALQUE_FACT_THAT", re.compile(r"\b(?:annak\s+a\s+ténynek|azt\s+a\s+tényt|az\s+a\s+tény)\s*,?\s*hogy\b", re.I), Category.LINGUISTIC, "english_calque", Severity.MINOR, re.compile(r"\bthe\s+fact\s+that\b", re.I), "Wordy calque of 'the fact that'."),
    ("LING_CALQUE_PLAYS_A_ROLE", re.compile(r"\b(?:egy\s+)?(?:fontos|kulcsfontosságú|jelentős|nagy)\s+szerepet\s+játszik\b", re.I), Category.LINGUISTIC, "english_calque", Severity.MINOR, None, "Indefinite article calque ('egy fontos szerepet játszik')."),
    ("LING_CALQUE_MAKES_SENSE", re.compile(r"\bértelmet\s+(?:ad|csinál)\b", re.I), Category.LINGUISTIC, "english_calque", Severity.MAJOR, re.compile(r"\bmakes?\s+sense\b", re.I), "Calque of 'makes sense'; use 'van értelme'."),
    ("LING_CALQUE_IN_ORDER_TO", re.compile(r"\bannak\s+érdekében\s*,?\s*hogy\b", re.I), Category.LINGUISTIC, "english_calque", Severity.MINOR, re.compile(r"\bin\s+order\s+to\b", re.I), "Bureaucratic calque of 'in order to'; prefer 'ahhoz, hogy'."),
    ("LING_CALQUE_BASED_ON", re.compile(r"\balapozva\s+a(?:z)?\b", re.I), Category.LINGUISTIC, "english_calque", Severity.MINOR, re.compile(r"\bbased\s+on\b", re.I), "Calque of 'based on'; use 'alapján'."),
    ("LING_CALQUE_AT_THE_END_OF_DAY", re.compile(r"\ba\s+nap\s+végén\b", re.I), Category.LINGUISTIC, "english_calque", Severity.MINOR, None, "Colloquial calque ('at the end of the day')."),
    ("LING_WORD_ORDER_VAN_PARTICIPLE", re.compile(r"\b(?:van|vannak|volt|voltak)\s+[a-záéíóöőúüű]+(?:va|ve)\b", re.I), Category.LINGUISTIC, "unnatural_word_order", Severity.MINOR, None, "English-style progressive/passive calque ('van + -va/-ve')."),
    ("LING_WORD_ORDER_NEM_VAN", re.compile(r"\bnem\s+(?:van|vannak)\b", re.I), Category.LINGUISTIC, "unnatural_word_order", Severity.MINOR, None, "Negation calque ('nem van'); use 'nincs'/'nincsenek'."),
    ("LING_STYLE_COLLOQUIAL", re.compile(r"\b(?:igazából|tényleg|elég\s+(?:sok|jó|nagy)|tök|suli|cucc|haver|okké|oké|persze)\b", re.I), Category.STYLE, "non_academic_register", Severity.MINOR, None, "Colloquial expression is inappropriate in academic textbook prose."),
)
_EN_CONTRACTIONS = re.compile(r"\b(?:can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|shouldn't|couldn't|wouldn't|it's|we're|they're|i'm|you're)\b", re.IGNORECASE)
_EXCESS_PUNCT = re.compile(r"[!?]{3,}")
_VOWELS = frozenset("aáeéiíoóöőuúüű")
_BACK_VOWELS = frozenset("aáoóuú")
_STRICT_FRONT_VOWELS = frozenset("öőüű")
_HARMONY_SUFFIXES = (("ban", "ben", "LING_SUFFIX_HARMONY_BAN", "-ban/-ben"), ("nak", "nek", "LING_SUFFIX_HARMONY_NAK", "-nak/-nek"), ("ból", "ből", "LING_SUFFIX_HARMONY_BOL", "-ból/-ből"), ("ról", "ről", "LING_SUFFIX_HARMONY_ROL", "-ról/-ről"),
                     ("tól", "től", "LING_SUFFIX_HARMONY_TOL", "-tól/-től"))
_WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÖŐÚÜŰáéíóöőúüű]+")
_NON_INSTRUMENTAL_NYEL_RE = re.compile(r"(?:^|el|le|be|ki|meg|át|vissza)nyel$", re.IGNORECASE)
_MIN_WORD = 4
def _expected_harmony(stem: str, back: str, front: str) -> str | None:  # noqa: PLR0911
    for ch in reversed(stem):
        if ch in _BACK_VOWELS: return back
        if ch in _STRICT_FRONT_VOWELS: return front
        if ch in _VOWELS: return None
    return None
def _register_profile(config: Mapping[str, Any]) -> tuple[Register, set[Register]]:  # noqa: PLR0911
    style = config.get("style") if isinstance(config.get("style"), Mapping) else {}
    name = str(config.get("register") or style.get("register") or "academic").strip().casefold()
    plural, impersonal = Register.ACADEMIC_PLURAL, Register.ACADEMIC_IMPERSONAL
    preserve = (Register.PRESERVE_SOURCE, {register for register, _ in _REGISTER_PATTERNS})
    informal, formal = {Register.INFORMAL_SINGULAR, impersonal}, {Register.FORMAL_SINGULAR, impersonal}
    mapping = {"informal_singular": (Register.INFORMAL_SINGULAR, informal), "tegezes": (Register.INFORMAL_SINGULAR, informal), "udl": (Register.INFORMAL_SINGULAR, informal), "preserve_source": preserve, "source": preserve, "academic_impersonal": (impersonal, {impersonal}), "impersonal": (impersonal, {impersonal}), "formal_singular": (Register.FORMAL_SINGULAR, formal), "magazas": (Register.FORMAL_SINGULAR, formal)}
    return mapping.get(name, (plural, {plural, impersonal}))
def _markers(text: str) -> list[tuple[Register, str, tuple[int, int]]]:
    masked = _mask(text)
    found = [(register, match.group(0), (match.start(), match.end())) for register, pattern in _REGISTER_PATTERNS for match in pattern.finditer(masked)]
    return sorted(found, key=lambda item: (item[2][0], item[2][1], item[0].value))
def _instrumental_issue(seg: str, token: str, span: tuple[int, int], revision: str | None) -> tuple[bool, QualityIssue | None]:  # noqa: PLR0911
    if not token.endswith(("val", "vel")): return False, None
    if _NON_INSTRUMENTAL_NYEL_RE.search(token): return True, None
    suffix, stem = token[-3:], token[:-3]
    if len(stem) < 2 or not any(ch in _VOWELS for ch in stem): return True, None  # noqa: PLR2004
    if stem[-1] in _VOWELS:
        expected = _expected_harmony(stem, "val", "vel")
        if expected is not None and suffix != expected: return True, _mk(seg, Category.LINGUISTIC, "incorrect_hungarian_suffix", "LING_SUFFIX_HARMONY_VAL", "Hungarian vowel harmony violation for the -val/-vel instrumental suffix.", target_span=token, target_char=span, fix=stem + expected, confidence=0.70, revision=revision)
        return True, None
    if stem[-1] != "v": return True, _mk(seg, Category.LINGUISTIC, "incorrect_hungarian_suffix", "LING_SUFFIX_ASSIMILATION", "Instrumental -val/-vel suffix is not assimilated to the preceding consonant.", target_span=token, target_char=span, confidence=0.72, revision=revision)
    return True, None
def _harmony_suffix_issue(seg: str, token: str, span: tuple[int, int], revision: str | None) -> QualityIssue | None:
    for back, front, rule_id, label in _HARMONY_SUFFIXES:
        if not token.endswith((back, front)): continue
        suffix, stem = token[-3:], token[:-3]
        if len(stem) >= 2:  # noqa: PLR2004
            expected = _expected_harmony(stem, back, front)
            if expected is not None and suffix != expected: return _mk(seg, Category.LINGUISTIC, "incorrect_hungarian_suffix", rule_id, f"Hungarian vowel harmony violation for the {label} suffix.", target_span=token, target_char=span, fix=stem + expected, confidence=0.70, revision=revision)
        return None
    return None
def _suffix_issues(seg: str, masked: str, revision: str | None) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    for match in _WORD_RE.finditer(masked):
        token = match.group(0)
        if not token.islower() or len(token) < _MIN_WORD: continue
        span = (match.start(), match.end())
        handled, issue = _instrumental_issue(seg, token, span, revision)
        if handled:
            if issue is not None: issues.append(issue)
            continue
        issue = _harmony_suffix_issue(seg, token, span, revision)
        if issue is not None: issues.append(issue)
    return issues
def _register_issues(seg: str, markers: list[tuple[Register, str, tuple[int, int]]], policy: Register, allowed: set[Register], revision: str | None) -> list[QualityIssue]:  # noqa: PLR0913, PLR0917
    if policy is Register.PRESERVE_SOURCE:
        informal = [m for m in markers if m[0] is Register.INFORMAL_SINGULAR]
        formal = [m for m in markers if m[0] is Register.FORMAL_SINGULAR]
        if not (informal and formal): return []
        _, text, span = formal[0]
        return [_mk(seg, Category.STYLE, "register_inconsistency", "LING_REGISTER_MIXED", "Segment mixes informal singular (tegezés) and formal singular (magázás).", target_span=text, target_char=span, revision=revision)]
    return [_mk(seg, Category.STYLE, "register_inconsistency", f"LING_REGISTER_{register.value.upper()}", f"Disallowed Hungarian register '{register.value}' ('{text}'); configured profile is '{policy.value}'.", target_span=text, target_char=span, revision=revision)
            for register, text, span in markers if register not in allowed]
def _ling_rule_issues(seg: str, source_text: str, masked: str, revision: str | None) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    for rule_id, pattern, category, subtype, severity, hint, explanation in _LING_RULES:
        if hint is not None and not hint.search(source_text): continue
        for match in pattern.finditer(masked):
            issues.append(_mk(seg, category, subtype, rule_id, explanation, sev=severity, target_span=match.group(0), target_char=(match.start(), match.end()), confidence=0.90 if subtype == "english_calque" else 0.70, revision=revision))
    return issues
def _linguistic_segment_issues(seg: str, source_text: str, target_text: str, config: Mapping[str, Any], revision: str | None) -> list[QualityIssue]:  # noqa: PLR0913, PLR0917
    masked, markers = _mask(target_text), _markers(target_text)
    policy, allowed = _register_profile(config)
    issues = _register_issues(seg, markers, policy, allowed, revision)
    issues.extend(_ling_rule_issues(seg, source_text, masked, revision))
    issues.extend(_suffix_issues(seg, masked, revision))
    return issues
def _register_occurrences(segments: Mapping[str, tuple[str, str]]) -> tuple[dict[str, tuple[str, tuple[int, int]]], dict[str, tuple[str, tuple[int, int]]]]:
    informal: dict[str, tuple[str, tuple[int, int]]] = {}; formal: dict[str, tuple[str, tuple[int, int]]] = {}
    for sid, (_src, tgt) in segments.items():
        for reg, text, span in _markers(tgt):
            if reg is Register.INFORMAL_SINGULAR: informal.setdefault(sid, (text, span))
            elif reg is Register.FORMAL_SINGULAR: formal.setdefault(sid, (text, span))
    return informal, formal
def _document_register_issues(segments: Mapping[str, tuple[str, str]], revision: str | None) -> list[QualityIssue]:
    informal, formal = _register_occurrences(segments)
    if not (informal and formal): return []
    minority, label = (formal, "magázás") if len(formal) >= len(informal) else (informal, "tegezés")
    return [_mk(sid, Category.STYLE, "register_inconsistency", "LING_REGISTER_DOC_MIXED", f"Document mixes informal singular (tegezés) and formal singular (magázás) across segments; inconsistent {label} convention.",
                target_span=text, target_char=span, revision=revision) for sid, (text, span) in minority.items()]
def _translatable_text(text: str) -> str:
    from pipeline.pre_translation import extract_named_entities, extract_protected_tokens
    masked = str(text or "")
    for token in sorted((item["token"] for item in extract_protected_tokens(masked)), key=len, reverse=True):
        masked = masked.replace(token, " ")
    for entity in sorted(extract_named_entities(masked), key=len, reverse=True):
        masked = masked.replace(entity, " ")
    return " ".join(word for word in re.findall(r"[^\W\d_]+", masked) if word[:1].islower())
def _generic_linguistic_issues(seg: str, source_text: str, target_text: str, config: Mapping[str, Any], tgt_loc: str, revision: str | None) -> list[QualityIssue]:  # noqa: PLR0913, PLR0917
    issues: list[QualityIssue] = []
    src, tgt = " ".join(str(source_text or "").split()), " ".join(str(target_text or "").split())
    src_cmp, tgt_cmp = _translatable_text(src), _translatable_text(tgt)
    if len(src_cmp) >= 20 and src_cmp.casefold() == tgt_cmp.casefold() and len(re.findall(r"[^\W\d_]{3,}", src_cmp)) >= 3:  # noqa: PLR2004
        issues.append(_mk(seg, Category.LINGUISTIC, "untranslated_copy", "LING_UNTRANSLATED_COPY", "Target segment is an unchanged copy of the source text.", sev=Severity.MAJOR, source_span=src[:120], target_span=tgt[:120], hard=True, revision=revision))
    if _EXCESS_PUNCT.search(tgt): issues.append(_mk(seg, Category.STYLE, "excessive_punctuation", "LING_EXCESSIVE_PUNCTUATION", "Target segment contains excessive punctuation.", sev=Severity.MAJOR, target_span=tgt[:120], hard=True, revision=revision))
    policy, _ = _register_profile(config)
    if tgt_loc == "en" and policy in {Register.ACADEMIC_PLURAL, Register.ACADEMIC_IMPERSONAL, Register.FORMAL_SINGULAR}:
        match = _EN_CONTRACTIONS.search(tgt)
        if match: issues.append(_mk(seg, Category.LINGUISTIC, "informal_register", "LING_INFORMAL_REGISTER", f"Informal contraction '{match.group(0)}' is not allowed in academic register.", sev=Severity.MAJOR, target_span=tgt[max(0, match.start() - 30):match.end() + 30], hard=True, revision=revision))
    return issues
def _span_overlaps(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    return a is not None and b is not None and a[0] < b[1] and b[0] < a[1]
def _normalized_text(value: str) -> str: return " ".join(value.lower().split())
def _same_occurrence(a: QualityIssue, b: QualityIssue) -> bool:
    if _span_overlaps(a.target_char_span, b.target_char_span) or _span_overlaps(a.source_char_span, b.source_char_span): return True
    a_tgt, b_tgt = _normalized_text(a.target_span), _normalized_text(b.target_span)
    if a_tgt and b_tgt and (a_tgt == b_tgt or a_tgt in b_tgt or b_tgt in a_tgt): return True
    a_src, b_src = _normalized_text(a.source_span), _normalized_text(b.source_span)
    return bool(a_src and b_src and a_src == b_src)
def _find_cluster(clusters: list[list[QualityIssue]], candidate: QualityIssue) -> list[QualityIssue] | None:
    for cluster in clusters:
        primary = cluster[0]
        compatible = primary.category is candidate.category or frozenset({primary.category, candidate.category}) in _COMPATIBLE
        if compatible and _same_occurrence(primary, candidate): return cluster
    return None
def _deduplicate(issues: Sequence[QualityIssue]) -> list[QualityIssue]:
    by_seg: dict[str, list[QualityIssue]] = defaultdict(list)
    for issue in issues: by_seg[issue.segment_id].append(issue)
    merged: list[QualityIssue] = []
    for sid in sorted(by_seg):
        ordered = sorted(by_seg[sid], key=lambda i: (_DETECTOR_PRECEDENCE[i.detector], _SEVERITY_RANK[i.severity], -(i.confidence or 0.0)))
        clusters: list[list[QualityIssue]] = []
        for candidate in ordered:
            cluster = _find_cluster(clusters, candidate)
            if cluster is None: clusters.append([candidate])
            else: cluster.append(candidate)
        merged.extend(cluster[0] for cluster in clusters)
    return merged
def _context_skip(kb: TerminologyKnowledgeBase, term: str, src_lower: str, src_span: Any, domain: str) -> bool:
    from quality.terminology import _context_matches
    return any(
        rule.domain in {"general", domain} and rule.source_term.lower() == term
        and rule.context_keywords and _context_matches(src_lower, rule.context_keywords, term_span=src_span)
        for rule in kb.domain_rules
    )
def _match_forms(forms: Sequence[str], target_text: str, tokens: Sequence[Any], analyzer: Any) -> tuple[str, tuple[int, int]] | None:
    from quality.terminology import _find_exact_phrase_span, _find_lemma_sequence_span
    for form in sorted(forms, key=len, reverse=True):
        span = _find_exact_phrase_span(target_text, form)
        if span is None and analyzer.available: span = _find_lemma_sequence_span(tokens, tuple(t.lemma for t in analyzer.analyze(form)))
        if span is not None: return form, span
    return None
def _match_keep(term: str, entry: Any, target_text: str, tokens: Sequence[Any]) -> tuple[str, tuple[int, int]] | None:
    from quality.terminology import _find_exact_phrase_span, _is_keep_english_inflection
    exact = _find_exact_phrase_span(target_text, entry.term)
    if exact is not None: return entry.term, exact
    if not entry.allow_hungarian_inflection: return None
    return next(((entry.term, (token.start, token.end)) for token in tokens if token.lemma == term or _is_keep_english_inflection(token.text.lower(), term)), None)
def _match_term(kb: TerminologyKnowledgeBase, term: str, glossary: Mapping[str, str], variants: Mapping[str, Sequence[str]], keep: Mapping[str, Any], target_text: str, tokens: Sequence[Any], analyzer: Any, domain: str, src_lower: str, src_span: Any) -> tuple[str, tuple[int, int]] | None:  # noqa: PLR0913, PLR0917
    if _context_skip(kb, term, src_lower, src_span, domain): return None
    forms = ([glossary[term]] if term in glossary else []) + [v for v in variants.get(term, ()) if v != glossary.get(term)]
    matched = _match_forms(forms, target_text, tokens, analyzer)
    if matched is None and term in keep: matched = _match_keep(term, keep[term], target_text, tokens)
    return matched
def _collect_occurrences(kb: TerminologyKnowledgeBase, analyzer: Any, domain: str, segments: Mapping[str, tuple[str, str]], glossary: Mapping[str, str], variants: Mapping[str, Sequence[str]], keep: Mapping[str, Any], tracked: Sequence[str]) -> dict[str, list[tuple[str, str, str]]]:  # noqa: PLR0913, PLR0917
    from quality.terminology import _find_english_term_span
    occurrences: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for sid in sorted(segments):
        source_text, target_text = segments[sid]; src_lower, tokens = source_text.lower(), analyzer.analyze(target_text)
        for term in tracked:
            src_span = _find_english_term_span(source_text, term)
            if src_span is None: continue
            matched = _match_term(kb, term, glossary, variants, keep, target_text, tokens, analyzer, domain, src_lower, src_span)
            if matched is not None: occurrences[term].append((sid, matched[0], target_text[matched[1][0]:matched[1][1]]))
    return occurrences
def _canonical_form(term: str, glossary: Mapping[str, str], counts: Counter[str]) -> str:
    preferred = glossary.get(term)
    if preferred in counts: return preferred
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]
def _consistency_tables(kb: TerminologyKnowledgeBase, domain: str) -> tuple[dict[str, str], dict[str, list[str]], dict[str, Any], list[str]]:
    glossary = {e.source_term.lower(): e.canonical_hu for e in kb.glossary if e.domain in {"general", domain}}
    variants: dict[str, list[str]] = defaultdict(list)
    for variant in kb.accepted_variants:
        if variant.domain in {"general", domain}: variants[variant.source_term.lower()].append(variant.variant_hu)
    keep = {e.term.lower(): e for e in kb.keep_english if e.domain in {"general", domain}}
    return glossary, variants, keep, sorted(set(glossary) | set(keep))
def _inconsistent_term_issues(term: str, entries: list[tuple[str, str, str]], glossary: Mapping[str, str], analyzer: Any, revision: str | None) -> list[QualityIssue]:
    counts = Counter(form for _sid, form, _surface in entries)
    if len(counts) <= 1: return []
    canonical = _canonical_form(term, glossary, counts)
    return [_mk(sid, Category.TERMINOLOGY, "inconsistent_translation", "TERM_CHAPTER_INCONSISTENCY", f"Inconsistent translation of '{term}': used '{form}', but chapter canonical term is '{canonical}'.", det=Detector.MORPHOLOGICAL_VALIDATOR, source_span=term, target_span=surface, fix=canonical, confidence=0.95 if analyzer.available else 0.80, revision=revision)
            for sid, form, surface in entries if form != canonical]
def _consistency_issues(kb: TerminologyKnowledgeBase, analyzer: Any, domain: str, segments: Mapping[str, tuple[str, str]], revision: str | None) -> list[QualityIssue]:
    glossary, variants, keep, tracked = _consistency_tables(kb, domain)
    occurrences = _collect_occurrences(kb, analyzer, domain, segments, glossary, variants, keep, tracked)
    issues: list[QualityIssue] = []
    for term in sorted(occurrences): issues.extend(_inconsistent_term_issues(term, occurrences[term], glossary, analyzer, revision))
    return issues
def _segment_maps(segments: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    source_map = {str(s.get("segment_id")): str(s.get("source_text") or "") for s in segments if s.get("segment_id")}
    target_map = {str(s.get("segment_id")): str(s.get("target_text") or "") for s in segments if s.get("segment_id")}
    kind_map = {str(s.get("segment_id")): s.get("kind", "") for s in segments if s.get("segment_id")}
    return source_map, target_map, kind_map
def _terminology_runtime(config: Mapping[str, Any], include_terminology: bool, tgt_loc: str) -> tuple[Any, Any, str, Any]:
    if not (include_terminology and tgt_loc == "hu"): return None, None, "general", None
    from pipeline.kb import _resolve_domain, load_knowledge_base
    from quality.morphology import DeterministicHungarianAnalyzer
    from quality.terminology import TerminologyValidator
    analyzer = DeterministicHungarianAnalyzer()
    kb, domain = load_knowledge_base(config), _resolve_domain(config)
    return TerminologyValidator(kb, analyzer=analyzer, domain=domain), kb, domain, analyzer
def _segment_issues(sid: str, state: Mapping[str, Any]) -> list[QualityIssue]:
    src, tgt = state["source_map"][sid], state["target_map"][sid]
    found = _structural_segment_issues(sid, src, tgt, source_locale=state["src_loc"], target_locale=state["tgt_loc"], check_cross_references=state["check_locale"], check_numbers_and_units=state["check_locale"], document_revision=state["revision"], kind=state["kind_map"].get(sid, ""))
    found.extend(state["math_val"].validate_segment(sid, src, tgt, document_revision=state["revision"]))
    if state["term_val"] is not None: found.extend(state["term_val"].validate_segment(sid, src, tgt, document_revision=state["revision"]))
    if state["include_linguistic"]: found.extend(_linguistic_segment_issues(sid, src, tgt, state["config"], state["revision"]) if state["tgt_loc"] == "hu" else _generic_linguistic_issues(sid, src, tgt, state["config"], state["tgt_loc"], state["revision"]))
    return found
def _run_paired(paired: list[str], check_one: Any, config: Mapping[str, Any]) -> list[list[QualityIssue]]:
    if len(paired) < 8:  # noqa: PLR2004
        return [check_one(sid) for sid in paired]
    from pipeline.state import resolve_resource_limits
    workers = resolve_resource_limits(config)["cpu"]
    if workers > 1: return run_bounded(check_one, paired, workers)
    return [check_one(sid) for sid in paired]
def _paired_ids(source_map: Mapping[str, str], target_map: Mapping[str, str]) -> list[str]:
    return sorted(sid for sid in source_map if source_map[sid].strip() and target_map[sid].strip())
def _check_locale(src_loc: str, tgt_loc: str) -> bool:
    return (src_loc, tgt_loc) in {("en", "hu"), ("hu", "en")}
def _consistency_map(paired: Sequence[str], source_map: Mapping[str, str], target_map: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    return {sid: (source_map[sid], target_map[sid]) for sid in paired}
def _run_checks(segments: Sequence[Mapping[str, Any]], config: Mapping[str, Any], *, source_language: str, target_language: str, include_linguistic: bool, include_terminology: bool, ) -> tuple[list[QualityIssue], bool]:  # noqa: PLR0913
    src_loc, tgt_loc = str(source_language or "en").strip().lower(), str(target_language or "hu").strip().lower()
    source_map, target_map, kind_map = _segment_maps(segments)
    if not source_map: return [], True
    revision = str(config.get("run_id") or "live")
    raw, complete = _structural_document_issues(source_map, target_map, revision)
    from quality.math_validation import MathValidator
    term_val, kb, domain, analyzer = _terminology_runtime(config, include_terminology, tgt_loc)
    paired = _paired_ids(source_map, target_map)
    state = {"source_map": source_map, "target_map": target_map, "kind_map": kind_map, "config": config, "src_loc": src_loc, "tgt_loc": tgt_loc, "revision": revision, "math_val": MathValidator(), "term_val": term_val, "include_linguistic": include_linguistic, "check_locale": _check_locale(src_loc, tgt_loc)}
    for group in _run_paired(paired, lambda sid: _segment_issues(sid, state), config): raw.extend(group)
    if kb is not None: raw.extend(_consistency_issues(kb, analyzer, domain, _consistency_map(paired, source_map, target_map), revision))
    return _deduplicate(raw), complete
def _issue_dict(issue: QualityIssue, segment_ids: set[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {"code": issue.rule_id or issue.subtype, "source": "quality", "category": issue.category.value, "subtype": issue.subtype, "severity": issue.severity.value, "hard_gate": bool(issue.is_hard_gate), "message": issue.explanation}
    if str(issue.segment_id or "") in segment_ids: payload["id"] = str(issue.segment_id)
    return payload
def _is_hard_issue(issue: QualityIssue, overrides: set[str]) -> bool:
    if issue.category is Category.TERMINOLOGY and issue.segment_id in overrides: return False
    return issue.is_hard_gate or issue.category in {Category.MATHEMATICS, Category.TERMINOLOGY}
def quality_hard_issues(segments: list[dict[str, Any]], config: dict[str, Any] | None = None, *, source_language: str = "en", target_language: str = "hu", decisions: dict[str, str] | None = None) -> list[dict[str, Any]]:  # noqa: PLR0913
    """Run deterministic structural, math, and terminology hard gates."""
    issues, complete = _run_checks(segments, dict(config or {}), source_language=source_language, target_language=target_language, include_linguistic=False, include_terminology=True)
    segment_ids = {str(s.get("segment_id")) for s in segments if s.get("segment_id")}
    overrides = set((decisions or {}).keys())
    out, _seen = _collect_issue_dicts(issues, segment_ids, lambda issue: _is_hard_issue(issue, overrides), lambda payload, issue: (payload["code"], payload.get("id"), issue.subtype, issue.target_span[:60]))
    if issues and not complete: out.append({"code": "QUALITY_VALIDATION_INCOMPLETE", "source": "quality"})
    return out
def include_linguistic_register_validation(target_language: str) -> bool:
    return str(target_language or "").strip().lower() == "hu"
def _collect_issue_dicts(issues: Sequence[QualityIssue], segment_ids: set[str], predicate: Any, key_fn: Any) -> tuple[list[dict[str, Any]], set[tuple[Any, ...]]]:
    out, seen = [], set()
    for issue in issues:
        if predicate(issue):
            payload = _issue_dict(issue, segment_ids); key = key_fn(payload, issue)
            if key not in seen:
                seen.add(key); out.append(payload)
    return out, seen
def _register_texts(seg: Mapping[str, Any]) -> tuple[str, str]:
    return str(seg.get("source_text") or ""), str(seg.get("target_text") or "")
def _register_pairs(segments: Sequence[Mapping[str, Any]]) -> dict[str, tuple[str, str]]:
    return {str(seg["segment_id"]): _register_texts(seg) for seg in segments if seg.get("segment_id")}
def _append_doc_register_issues(out: list[dict[str, Any]], seen: set[tuple[Any, ...]], segments: list[dict[str, Any]], config: dict[str, Any] | None, segment_ids: set[str], target_language: str) -> None:  # noqa: PLR0913, PLR0917
    if not include_linguistic_register_validation(target_language): return
    pairs = _register_pairs(segments)
    if not pairs: return
    revision = str((config or {}).get("run_id") or "live")
    for issue in _document_register_issues(pairs, revision):
        payload = _issue_dict(issue, segment_ids); key = (payload["code"], payload.get("id"), issue.target_span[:60])
        if key not in seen:
            seen.add(key); out.append(payload)
def quality_qa_issues(segments: list[dict[str, Any]], config: dict[str, Any] | None = None, *, source_language: str = "en", target_language: str = "hu") -> list[dict[str, Any]]:  # noqa: PLR0913
    """Run Hungarian register/calque/harmony checks or generic baseline checks."""
    issues, _ = _run_checks(segments, dict(config or {}), source_language=source_language, target_language=target_language, include_linguistic=True, include_terminology=False)
    segment_ids = {str(s.get("segment_id")) for s in segments if s.get("segment_id")}
    out, seen = _collect_issue_dicts(issues, segment_ids, lambda i: i.category in {Category.LINGUISTIC, Category.STYLE} and i.severity is not Severity.NEUTRAL, lambda payload, issue: (payload["code"], payload.get("id"), issue.target_span[:60]))
    _append_doc_register_issues(out, seen, segments, config, segment_ids, target_language)
    return out
