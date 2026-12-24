"""Pipeline provider adapters and prompt definitions backed by p0_core.llm_transport."""
from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from p0_core.llm_transport import (
    DEFAULT_MODEL_PRICING,
    DEFAULT_PROMPT_VERSION as PROMPT_VERSION,
    PROVIDER_PROFILES,
    ProviderHTTPError,
    build_chat_completions_payload,
    build_responses_payload,
    chat,
    compute_cost_usd,
    parse_chat_completions_output,
    parse_responses_output,
    post_json,
    provider_profile,
    resolve_settings,
    send_request,
)
from p0_core.protocols import (
    ProofreadingProvider,
    ReverseTranslationProvider,
    TranslationProvider,
    VisionProvider,
)

TRANSLATE_SYSTEM = (
    "You are a professional academic translator. Translate the given source text into "
    "the target language. Preserve every protected token, number, unit, citation, math "
    "expression, placeholder and the values in named_entities exactly. Every string listed "
    "in named_entities must appear verbatim in the output; do not translate, inflect or reorder "
    "its words. Follow "
    "glossary_hits and context. Use the target language's conventional number and "
    "cross-reference formatting without changing values or precision (for Hungarian: "
    "'1. ábra', '1. táblázat', decimal comma such as 0,1, and space thousands separators "
    "such as 1 425; never write 1,425 for one thousand four hundred twenty-five). "
    "Return only the translation text."
)
VISION_SYSTEM = (
    "You are an OCR and page-layout analyzer. Inspect the page image and return a JSON "
    "object {\"regions\": [{\"id\": str, \"kind\": str, \"bbox\": [x0,y0,x1,y1], "
    "\"text\": str}]} with one region per detected text or visual element in reading order. "
    "bbox coordinates are PDF points. Use region ids unique across the whole document "
    "(for example \"p1_r1\" on page 1). Transcribe every line of text verbatim and "
    "completely; never abbreviate, summarize, or replace words with ellipses. Return JSON only."
)
GLOSSARY_SYSTEM = (
    "You are a terminology researcher for academic translation. From the supplied document "
    "excerpts, identify recurring domain-specific terms that need consistent translation and "
    "map each source term to its conventional target-language equivalent. Return JSON only: "
    "{\"glossary\": {\"source term\": \"target term\"}}. Do not include names, citation labels, "
    "ordinary function words, explanations or entries already present in existing_glossary. "
    "Only return terms that appear in the supplied text."
)
SEMANTIC_JUDGE_SYSTEM = (
    "You are an independent bilingual translation evaluator. Compare source_text and "
    "target_text faithfully, including omissions, added claims, polarity, quantifiers, "
    "causal and numerical relationships, terminology, and protected math. Return JSON only: "
    "{\"adequacy\": 0..1, \"completeness\": 0..1, \"terminology\": 0..1, \"fluency\": 0..1, "
    "\"issues\": [{\"category\": str, \"severity\": critical|major|minor, \"source_span\": str, "
    "\"target_span\": str, \"suggestion\": str}]}. Use empty issues only for faithful translations."
)
PROOFREAD_SYSTEM = (
    "You are an academic proofreader. Improve grammar, terminology, register and "
    "natural flow of target_text in the requested target_language without changing facts, "
    "claims, numbers, protected tokens, math, citations, glossary_hits terms, or the "
    "strings listed in named_entities (preserve those strings verbatim), and without "
    "changing target-language number and cross-reference formatting. "
    "Return only the revised target text."
)


def _json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        if "\n" in cleaned:
            cleaned = cleaned.split("\n", 1)[1]
            if cleaned.rstrip().endswith("```"):
                cleaned = cleaned.rstrip()[:-3].rstrip()
        else:
            cleaned = cleaned.strip("`").strip()
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise RuntimeError("llm_json_response_invalid")
    return data


def _user_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def llm_translate_callable(config: Mapping[str, Any], project: Path | None = None) -> TranslationProvider:
    source_lang = str(config.get("source_language") or "en")
    target_lang = str(config.get("target_language") or "hu")

    def translate(
        segment: Mapping[str, Any],
        glossary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        request_payload = {
            "source_language": source_lang,
            "target_language": target_lang,
            "source_text": str(segment.get("source_text") or ""),
            "glossary_hits": segment.get("glossary_hits") or dict(glossary or {}),
            "protected_tokens": segment.get("protected_tokens") or [],
            "named_entities": segment.get("named_entities") or [],
            "validation_issues": segment.get("validation_issues") or [],
            "repair_attempt": segment.get("repair_attempt") or 0,
            "adjacent_context": segment.get("adjacent_context") or {},
            "section": segment.get("section") or "",
        }
        response = chat([
            {"role": "system", "content": TRANSLATE_SYSTEM},
            {"role": "user", "content": _user_json(request_payload)},
        ], config=config)
        return {"text": response["text"].strip(), "usage": response["usage"]}

    return translate


def llm_vision_callable(config: Mapping[str, Any], project: Path | None = None) -> VisionProvider:
    def vision(page: Mapping[str, Any]) -> dict[str, Any]:
        snapshot = page.get("snapshot_path")
        if not snapshot or not Path(str(snapshot)).is_file():
            raise RuntimeError("vision_snapshot_missing")
        encoded = base64.b64encode(Path(str(snapshot)).read_bytes()).decode("ascii")
        width = page.get("width")
        height = page.get("height")
        prompt = (f"PDF page {page.get('page')} size {width}x{height}."
                  if width is not None and height is not None
                  else f"Image page {page.get('page')}.")
        response = chat([
            {"role": "system", "content": VISION_SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            ]},
        ], config=config)
        parsed = _json_object(response["text"])
        regions = parsed.get("regions")
        if not isinstance(regions, list):
            raise RuntimeError("vision_response_invalid")
        return {"regions": regions, "usage": response["usage"]}

    return vision


def llm_proofread_callable(config: Mapping[str, Any], project: Path | None = None) -> ProofreadingProvider:
    source_lang = str(config.get("source_language") or "en")
    target_lang = str(config.get("target_language") or "hu")

    def proofread(segment: Mapping[str, Any]) -> dict[str, Any]:
        payload = {
            "source_language": source_lang,
            "target_language": target_lang,
            "source_text": str(segment.get("source_text") or ""),
            "target_text": str(segment.get("target_text") or ""),
            "glossary_hits": segment.get("glossary_hits") or {},
            "protected_tokens": segment.get("protected_tokens") or [],
            "named_entities": segment.get("named_entities") or [],
        }
        response = chat([
            {"role": "system", "content": PROOFREAD_SYSTEM},
            {"role": "user", "content": _user_json(payload)},
        ], config=config)
        return {"text": response["text"].strip(), "usage": response["usage"]}

    return proofread


def llm_reverse_callable(config: Mapping[str, Any], project: Path | None = None) -> ReverseTranslationProvider:
    def reverse(
        target_text: str,
        source_language: str,
        target_language: str,
    ) -> dict[str, Any]:
        response = chat([
            {"role": "system", "content": TRANSLATE_SYSTEM},
            {"role": "user", "content": _user_json({
                "source_language": target_language,
                "target_language": source_language,
                "source_text": target_text,
            })},
        ], config=config)
        return {"text": response["text"].strip(), "usage": response["usage"]}

    return reverse


def llm_glossary_callable(config: Mapping[str, Any], project: Path | None = None) -> Callable[..., Any]:
    source_lang = str(config.get("source_language") or "en")
    target_lang = str(config.get("target_language") or "hu")
    max_terms = int(config.get("glossary_mining_max_terms") or 30)

    def mine(payload: Mapping[str, Any]) -> dict[str, Any]:
        request_payload = {
            "source_language": source_lang,
            "target_language": target_lang,
            "text": str(payload.get("text") or ""),
            "existing_glossary": payload.get("existing_glossary") or {},
            "max_terms": max_terms,
        }
        response = chat([
            {"role": "system", "content": GLOSSARY_SYSTEM},
            {"role": "user", "content": _user_json(request_payload)},
        ], config=config)
        parsed = _json_object(response["text"])
        glossary = parsed.get("glossary")
        if not isinstance(glossary, dict):
            raise RuntimeError("glossary_response_invalid")
        return {"glossary": glossary, "usage": response["usage"]}

    return mine


def llm_semantic_evaluator_callable(config: Mapping[str, Any], project: Path | None = None) -> Callable[..., Any]:
    source_lang = str(config.get("source_language") or "en")
    target_lang = str(config.get("target_language") or "hu")

    def evaluate(segment: Mapping[str, Any]) -> dict[str, Any]:
        request_payload = {
            "source_language": source_lang,
            "target_language": target_lang,
            "source_text": str(segment.get("source_text") or ""),
            "target_text": str(segment.get("target_text") or ""),
            "section": str(segment.get("section") or ""),
            "adjacent_context": segment.get("adjacent_context") or {},
            "glossary_hits": segment.get("glossary_hits") or {},
            "protected_tokens": segment.get("protected_tokens") or [],
        }
        response = chat([
            {"role": "system", "content": SEMANTIC_JUDGE_SYSTEM},
            {"role": "user", "content": _user_json(request_payload)},
        ], config=config)
        parsed = _json_object(response["text"])
        issues = parsed.get("issues")
        if not isinstance(issues, list):
            issues = []
        return {
            "passed": parsed.get("passed"),
            "status": parsed.get("status"),
            "score": parsed.get("score"),
            "adequacy": parsed.get("adequacy"),
            "completeness": parsed.get("completeness"),
            "terminology": parsed.get("terminology"),
            "fluency": parsed.get("fluency"),
            "issues": issues,
            "usage": response["usage"],
        }

    return evaluate


def build_provider_callables(config: Mapping[str, Any], project: Path | None = None) -> dict[str, Callable[..., Any]]:
    """Return phase provider callables when an LLM model is configured."""
    if config.get("mock_mode"):
        return {}
    if not resolve_settings(config)["model"]:
        return {}
    provider = str(config.get("llm_provider") or "").strip().lower()
    text_config: Mapping[str, Any] = config
    if provider in {"openrouter", "openai"} and str(config.get("llm_effort") or "").strip().lower() not in {"", "none"}:
        # Text tasks do not need chain-of-thought; keep configured effort
        # (e.g. low) for vision/layout calls only.
        text_config = {**dict(config), "llm_effort": "none"}
    strong_model = str(config.get("llm_strong_model") or "").strip()
    strong_config: dict[str, Any] | None = None
    if strong_model:
        strong_config = {**dict(text_config), "llm_model": strong_model}
        for strong_key, config_key in (
            ("llm_strong_provider", "llm_provider"),
            ("llm_strong_base_url", "llm_base_url"),
            ("llm_strong_api_key_env", "llm_api_key_env"),
            ("llm_strong_api", "llm_api"),
        ):
            if config.get(strong_key):
                strong_config[config_key] = str(config[strong_key])
    judge_config: Mapping[str, Any] = strong_config or text_config
    providers: dict[str, Callable[..., Any]] = {
        "translator": llm_translate_callable(text_config, project),
        "vision_caller": llm_vision_callable(config, project),
        "verification_vision_caller": llm_vision_callable(
            {**dict(config), "llm_prompt_version": str(config.get("llm_verification_prompt_version") or "verify-v1")},
            project,
        ),
        "figure_verification_caller": llm_vision_callable(
            {**dict(config), "llm_prompt_version": str(config.get("llm_figure_verification_prompt_version") or "figure-verify-v1")},
            project,
        ),
        "proofreader": llm_proofread_callable(text_config, project),
    }
    if strong_config is not None:
        providers["escalation_translator"] = llm_translate_callable(strong_config, project)
    if config.get("enable_reverse_translation"):
        providers["reverse_translator"] = llm_reverse_callable(judge_config, project)
    if config.get("enable_glossary_mining", True):
        providers["glossary_miner"] = llm_glossary_callable(text_config, project)
    if config.get("enable_semantic_evaluation", True) and not callable(config.get("semantic_evaluator")):
        providers["semantic_evaluator"] = llm_semantic_evaluator_callable(judge_config, project)
    return providers


# Backwards-compatible private aliases used by tests and legacy callers.
_settings = resolve_settings
_post_json = post_json
_responses_payload = build_responses_payload
_parse_responses = parse_responses_output
_chat_completions_payload = build_chat_completions_payload
_parse_chat_completions = parse_chat_completions_output
_send_request = send_request
_cost_usd = compute_cost_usd
_DEFAULT_MODEL_PRICING = DEFAULT_MODEL_PRICING


__all__ = [
    "GLOSSARY_SYSTEM",
    "PROOFREAD_SYSTEM",
    "PROMPT_VERSION",
    "PROVIDER_PROFILES",
    "ProviderHTTPError",
    "SEMANTIC_JUDGE_SYSTEM",
    "TRANSLATE_SYSTEM",
    "VISION_SYSTEM",
    "_cost_usd",
    "build_provider_callables",
    "chat",
    "llm_glossary_callable",
    "llm_proofread_callable",
    "llm_reverse_callable",
    "llm_semantic_evaluator_callable",
    "llm_translate_callable",
    "llm_vision_callable",
    "provider_profile",
]
