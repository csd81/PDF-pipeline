"""Independent semantic QA and targeted reverse-translation checks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from core.config import SemanticConfig
from core.errors import BudgetExceededError
from pipeline.gates import evaluator_verdict_failure
from core.numeric_validation import numeric__equal
from pipeline.pre_translation import extract_protected_tokens
from core.text_utils import NEG_EN_RE, NEG_HU_RE, word_tokens
from core.execution import invoke_tracked_callable, invoke_tracked_mapping, run_bounded


def _token_similarity(a: str, b: str) -> float:
    ta = set(word_tokens(a))
    tb = set(word_tokens(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _strip_protected(text: str) -> str:
    cleaned = text
    for item in extract_protected_tokens(text):
        cleaned = cleaned.replace(item["token"], " ")
    return " ".join(cleaned.split())


_NEGATION_RES = {"en": NEG_EN_RE, "hu": NEG_HU_RE}


_UNTIL_EN_RE = re.compile(r"\buntil\b", re.IGNORECASE)
_UNTIL_HU_RE = re.compile(r"\b(?:amíg|míg)\b.{0,120}\bnem\b", re.IGNORECASE | re.DOTALL)


def negation_mismatch(source: Any, target: Any, source_language: str = "en",
                      target_language: str = "hu") -> bool:
    """Return True when one side has a negation cue and the other does not."""
    src_lang = str(source_language or "").strip().lower()
    tgt_lang = str(target_language or "").strip().lower()
    src_re = _NEGATION_RES.get(src_lang)
    tgt_re = _NEGATION_RES.get(tgt_lang)
    if src_re is None or tgt_re is None:
        return False
    source_text = _strip_protected(str(source or ""))
    target_text = _strip_protected(str(target or ""))
    src_has = bool(src_re.search(source_text))
    tgt_has = bool(tgt_re.search(target_text))
    if src_has != tgt_has and src_lang == "en" and tgt_lang == "hu":
        if _UNTIL_EN_RE.search(source_text) and _UNTIL_HU_RE.search(target_text):
            return False
    return src_has != tgt_has


_RISK_EN = frozenset({
    "increase", "increases", "increased", "increasing", "decrease", "decreases", "decreased",
    "decreasing", "greater", "smaller", "larger", "higher", "lower", "maximum", "minimum",
    "before", "after", "necessary", "sufficient", "least", "most", "positive", "negative",
    "independent", "dependent", "converge", "converges", "diverge", "diverges",
    "proportional", "inversely", "rise", "rises", "grow", "grows", "double", "doubles",
    "halve", "halves", "only", "never", "always", "must", "cannot",
    "contains", "contain", "contained", "consists", "comprises", "composed",
    "made", "called", "named", "defined", "means", "denotes", "represents",
    "refers", "measured", "occurs", "exists", "uses", "produces", "causes",
    "depends", "requires", "includes",
})
_RISK_HU = frozenset({
    "növekszik", "nő", "növeli", "növel", "csökken", "csökkenti", "csökkent",
    "nagyobb", "kisebb", "magasabb", "alacsonyabb", "maximum", "minimum",
    "előtt", "után", "szükséges", "elégséges", "legalább", "legfeljebb",
    "pozitív", "negatív", "független", "függő", "konvergál", "divergál",
    "arányos", "fordítottan", "megduplázza", "duplázza", "felezi", "csak",
    "soha", "mindig", "kell", "nem", "nincs",
    "tartalmaz", "tartalmazza", "áll", "készül", "nevezik", "jelöl",
    "jelent", "reprezentál", "utal", "mér", "előfordul", "létezik",
    "használ", "termel", "okoz", "függ", "igényel",
})


def _risk_flags(source: str, target: str) -> list[str]:
    flags: list[str] = []
    src_tokens = {str(token).casefold() for token in word_tokens(source, min_length=2)}
    tgt_tokens = {str(token).casefold() for token in word_tokens(target, min_length=2)}
    if src_tokens & _RISK_EN or tgt_tokens & _RISK_HU:
        flags.append("polarity_or_relation_risk")
    return flags


def _screen_segments(
    segments: Sequence[Mapping[str, Any]],
    *,
    settings: SemanticConfig,
    source_language: str,
    target_language: str,
    override_ids: set[str],
) -> tuple[list[dict[str, Any]], set[str], set[str], dict[str, list[str]]]:
    issues: list[dict[str, Any]] = []
    flagged_ids: set[str] = set()
    high_risk_ids: set[str] = set()
    risk_flags_by_id: dict[str, list[str]] = {}

    for seg in segments:
        sid = str(seg.get("segment_id") or "")
        src = str(seg.get("source_text") or "").strip()
        tgt = str(seg.get("target_text") or "").strip()
        if not src or not tgt:
            continue

        src_prose = _strip_protected(src)
        tgt_prose = _strip_protected(tgt)
        if any(item["token"] not in tgt for item in extract_protected_tokens(src)):
            high_risk_ids.add(sid)
        same_text = " ".join(src.split()) == " ".join(tgt.split())
        if sid not in override_ids and not same_text and negation_mismatch(
            src, tgt, source_language=source_language, target_language=target_language,
        ):
            flagged_ids.add(sid)
            issues.append({"code": "semantic_negation_mismatch", "id": sid})
        if not numeric__equal(src, tgt, source_lang=source_language, target_lang=target_language):
            high_risk_ids.add(sid)
        flags = _risk_flags(src, tgt)
        if flags:
            risk_flags_by_id[sid] = flags
            high_risk_ids.add(sid)

        if len(src_prose) >= 50 and sid not in override_ids and not same_text:
            ratio = len(tgt_prose) / max(len(src_prose), 1)
            if ratio < settings.min_length_ratio:
                flagged_ids.add(sid)
                issues.append({"code": "semantic_length_truncation", "id": sid, "ratio": round(ratio, 3)})
            elif ratio > settings.max_length_ratio:
                flagged_ids.add(sid)
                issues.append({"code": "semantic_length_expansion", "id": sid, "ratio": round(ratio, 3)})

        if (
            settings.flag_untranslated_copy
            and source_language.lower() != target_language.lower()
            and src_prose.lower() == tgt_prose.lower()
        ):
            flagged_ids.add(sid)
            issues.append({"code": "untranslated_source_copy", "id": sid})

    high_risk_ids |= flagged_ids
    return issues, flagged_ids, high_risk_ids, risk_flags_by_id


def _select_evaluator_targets(
    segments: Sequence[Mapping[str, Any]],
    high_risk_ids: set[str],
    settings: SemanticConfig,
    override_ids: set[str] | None = None,
) -> list[Mapping[str, Any]]:
    excluded = override_ids or set()
    targets: list[Mapping[str, Any]] = []
    for seg in segments:
        sid = str(seg.get("segment_id") or "")
        if sid in excluded:
            continue
        if settings.evaluate_all or sid in high_risk_ids:
            targets.append(seg)
        elif settings.sample_rate > 0:
            bucket = int(hashlib.sha256(sid.encode("utf-8")).hexdigest()[:8], 16) % 10000
            if bucket < int(settings.sample_rate * 10000):
                targets.append(seg)
    return targets


def _evaluate_candidate(
    semantic_evaluator: Any,
    seg: Mapping[str, Any],
    *,
    project: Path | str | None,
    phase: str,
    config: Mapping[str, Any],
) -> Any:
    def _call(seg_data: Mapping[str, Any]) -> Mapping[str, Any]:
        result = semantic_evaluator(dict(seg_data))
        if isinstance(result, Mapping):
            return result
        return {"score": result, "usage": {}}
    if project is not None and config.get("llm_model") and not config.get("mock_mode"):
        return invoke_tracked_mapping(
            _call, dict(seg), project=project, phase=phase,
            config=config, default_provider="semantic_evaluator",
            default_model="semantic_evaluator",
        )
    return _call(dict(seg))


def _evaluator_issues(
    raw: Any,
    sid: str,
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    issues: list[dict[str, Any]] = []
    if isinstance(raw, Mapping):
        raw_issues = raw.get("issues")
        if isinstance(raw_issues, list):
            for raw_issue in raw_issues:
                if not isinstance(raw_issue, Mapping):
                    continue
                severity = str(raw_issue.get("severity") or "").casefold()
                if severity in {"minor", "neutral"}:
                    continue
                issues.append({
                    "code": "semantic_evaluator_issue",
                    "id": sid,
                    "category": str(raw_issue.get("category") or ""),
                    "severity": severity or "major",
                    "message": str(raw_issue.get("message") or raw_issue.get("suggestion") or ""),
                })
        verdict_failure = evaluator_verdict_failure(raw)
        if verdict_failure == "invalid":
            issues.append({"code": "semantic_evaluator_invalid", "id": sid})
            return issues, None
        if verdict_failure == "failed":
            issues.append({"code": "semantic_evaluator_failed", "id": sid})
            return issues, None

        def _valid_score(value: Any) -> float | None:
            if value is None or isinstance(value, bool):
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                return None
            return number

        supplied: dict[str, float] = {}
        for field_name in ("score", "similarity", "adequacy", "completeness", "terminology", "fluency"):
            if field_name in raw and raw.get(field_name) is not None:
                parsed_score = _valid_score(raw.get(field_name))
                if parsed_score is None:
                    issues.append({"code": "semantic_evaluator_invalid", "id": sid})
                    return issues, None
                supplied[field_name] = parsed_score
        score_f = supplied.get("score", supplied.get("similarity"))
        if score_f is None:
            core_scores = [
                supplied[k]
                for k in ("adequacy", "completeness", "terminology", "fluency")
                if k in supplied
            ]
            if core_scores:
                score_f = min(core_scores)
    else:
        if isinstance(raw, bool) or raw is None:
            issues.append({"code": "semantic_evaluator_invalid", "id": sid})
            return issues, None
        try:
            score_f = float(raw)
        except (TypeError, ValueError):
            issues.append({"code": "semantic_evaluator_invalid", "id": sid})
            return issues, None
        if not math.isfinite(score_f) or not 0.0 <= score_f <= 1.0:
            issues.append({"code": "semantic_evaluator_invalid", "id": sid})
            return issues, None
    if score_f is None:
        issues.append({"code": "semantic_evaluator_invalid", "id": sid})
        return issues, None
    checked = {"id": sid, "score": round(score_f, 4)}
    if score_f < threshold:
        issues.append({
            "code": "semantic_evaluator_mismatch", "id": sid,
            "score": round(score_f, 4), "threshold": threshold,
        })
    return issues, checked


def _evaluate_candidates(
    segments: Sequence[Mapping[str, Any]],
    high_risk_ids: set[str],
    *,
    settings: SemanticConfig,
    semantic_evaluator: Any,
    config: Mapping[str, Any],
    project: Path | str | None,
    phase: str,
    override_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    targets = _select_evaluator_targets(segments, high_risk_ids, settings, override_ids)
    if not targets:
        return [], []
    sim_threshold = settings.similarity_threshold
    evaluator_threshold = float(config.get("semantic_evaluator_threshold", sim_threshold))

    def _eval_one(seg: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        sid = str(seg.get("segment_id") or "")
        try:
            raw = _evaluate_candidate(
                semantic_evaluator, seg, project=project, phase=phase, config=config,
            )
        except BudgetExceededError:
            raise
        except Exception:  # noqa: BLE001 - evaluator boundary fails closed
            return [{"code": "semantic_evaluator_failed", "id": sid}], None
        return _evaluator_issues(raw, sid, evaluator_threshold)

    workers = config.get("provider_max_workers") if project is not None else 1
    results = run_bounded(_eval_one, list(targets), workers)
    issues: list[dict[str, Any]] = []
    checked: list[dict[str, Any]] = []
    for seg_issues, entry in results:
        issues.extend(seg_issues)
        if entry is not None:
            checked.append(entry)
    return issues, checked


def _check_backtranslations(
    segments: Sequence[Mapping[str, Any]],
    high_risk_ids: set[str],
    *,
    settings: SemanticConfig,
    reverse_fn: Any,
    source_language: str,
    target_language: str,
    config: Mapping[str, Any],
    project: Path | str | None,
    phase: str,
    override_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    excluded = override_ids or set()
    candidates: list[tuple[str, str, str]] = []
    for seg in segments:
        sid = str(seg.get("segment_id") or "")
        if sid in excluded:
            continue
        if not settings.reverse_translate_all and sid not in high_risk_ids:
            continue
        src = str(seg.get("source_text") or "").strip()
        tgt = str(seg.get("target_text") or "").strip()
        if not src or not tgt:
            continue
        candidates.append((sid, src, tgt))
    if not candidates:
        return [], []

    def _reverse_one(item: tuple[str, str, str]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        sid, src, tgt = item
        if project is not None:
            back = invoke_tracked_callable(
                reverse_fn, tgt, source_language, target_language,
                project=project, phase=phase, config=config,
                default_provider="reverse_translator", default_model="reverse",
            )
        else:
            back = str(reverse_fn(tgt, source_language, target_language))
        sim = round(_token_similarity(src, back), 4)
        checked_entry = {"id": sid, "similarity": sim}
        issue = (
            {
                "code": "reverse_translation_mismatch",
                "id": sid,
                "similarity": sim,
                "threshold": settings.similarity_threshold,
            }
            if sim < settings.similarity_threshold
            else None
        )
        return issue, checked_entry

    workers = config.get("provider_max_workers") if project is not None else 1
    results = run_bounded(_reverse_one, candidates, workers)
    issues: list[dict[str, Any]] = []
    reverse_checked: list[dict[str, Any]] = []
    for issue, entry in results:
        reverse_checked.append(entry)
        if issue is not None:
            issues.append(issue)
    return issues, reverse_checked

def evaluate_semantic_qa(
    segments: Sequence[Mapping[str, Any]],
    *,
    source_language: str,
    target_language: str,
    config: Mapping[str, Any],
    project: Path | str | None = None,
    phase: str = "translate",
    decisions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run deterministic semantic heuristics + concurrent judge & back-translation."""
    settings = SemanticConfig.from_mapping(config)
    override_ids = set((decisions or {}).keys())
    issues, _flagged_ids, high_risk_ids, risk_flags_by_id = _screen_segments(
        segments, settings=settings, source_language=source_language,
        target_language=target_language, override_ids=override_ids,
    )

    semantic_evaluator = config.get("semantic_evaluator") or config.get("embedding_semantic_screener")
    reverse_fn = config.get("reverse_translator")
    has_judge = callable(semantic_evaluator)
    has_reverse = callable(reverse_fn)

    if (
        not has_judge
        and settings.require_independent_semantic_qa
        and not bool(config.get("mock_mode"))
        and high_risk_ids
        and not has_reverse
    ):
        issues.append({"code": "semantic_evaluator_missing", "ids": sorted(high_risk_ids)})

    semantic_checked: list[dict[str, Any]] = []
    reverse_checked: list[dict[str, Any]] = []

    if has_judge and has_reverse:
        with ThreadPoolExecutor(max_workers=2) as pool:
            judge_future = pool.submit(
                _evaluate_candidates,
                segments,
                high_risk_ids,
                settings=settings,
                semantic_evaluator=semantic_evaluator,
                config=config,
                project=project,
                phase=phase,
                override_ids=override_ids,
            )
            reverse_future = pool.submit(
                _check_backtranslations,
                segments,
                high_risk_ids,
                settings=settings,
                reverse_fn=reverse_fn,
                source_language=source_language,
                target_language=target_language,
                config=config,
                project=project,
                phase=phase,
                override_ids=override_ids,
            )
            try:
                eval_issues, semantic_checked = judge_future.result()
                reverse_issues, reverse_checked = reverse_future.result()
            except BaseException:
                judge_future.cancel()
                reverse_future.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        issues.extend(eval_issues)
        issues.extend(reverse_issues)
    elif has_judge:
        eval_issues, semantic_checked = _evaluate_candidates(
            segments, high_risk_ids, settings=settings, semantic_evaluator=semantic_evaluator,
            config=config, project=project, phase=phase, override_ids=override_ids,
        )
        issues.extend(eval_issues)
    elif has_reverse:
        reverse_issues, reverse_checked = _check_backtranslations(
            segments, high_risk_ids, settings=settings, reverse_fn=reverse_fn,
            source_language=source_language, target_language=target_language,
            config=config, project=project, phase=phase, override_ids=override_ids,
        )
        issues.extend(reverse_issues)

    return {
        "status": "passed" if not issues else "failed",
        "passed": not issues,
        "issues": issues,
        "reverse_checked": reverse_checked,
        "semantic_checked": semantic_checked,
        "high_risk_ids": sorted(high_risk_ids),
        "risk_flags": risk_flags_by_id,
    }
