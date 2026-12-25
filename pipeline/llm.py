"""Pipeline provider adapters and prompt definitions backed by core.llm_transport."""
from __future__ import annotations

import argparse
import base64
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from core.llm_transport import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    PROVIDER_PROFILES,
    ProviderHTTPError,
    chat,
    compute_cost_usd,
    provider_profile,
    resolve_settings,
)
from core.llm_transport import DEFAULT_PROMPT_VERSION as PROMPT_VERSION
from pipeline.rule_distiller import DISTILLER_SYSTEM_PROMPT
from core.settings import load_settings
from core.protocols import (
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
    "glossary_hits and context. Apply kb_rules when present: keep dnt terms untranslated and "
    "respect their hyphenate_suffix and article fields; use domain_rules and false_friends "
    "preferred/use terms instead of avoid terms; accepted_variants are allowed translations; "
    "and follow style_rules (avoid the bad pattern and use the preferred pattern; regex "
    "patterns are regular expressions). Use the target "
    "language's conventional number and "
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
        raise TypeError("llm_json_response_invalid")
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
            "kb_rules": segment.get("kb_rules") or {},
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
            raise TypeError("vision_response_invalid")
        return {"regions": regions, "usage": response["usage"]}

    return vision


def llm_rule_distiller_callable(
    config: Mapping[str, Any], project: Path | None = None,
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    def distill(payload: Mapping[str, Any]) -> dict[str, Any]:
        request_payload = {k: v for k, v in payload.items() if k != "system"}
        response = chat([
            {"role": "system", "content": DISTILLER_SYSTEM_PROMPT},
            {"role": "user", "content": _user_json(request_payload)},
        ], config=config)
        return {"text": response["text"].strip(), "usage": response["usage"]}

    return distill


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
            raise TypeError("glossary_response_invalid")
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


def add_provider_args(parser: argparse.ArgumentParser) -> None:
    """Register shared LLM provider, strong-model, and token-limit CLI flags."""
    settings = load_settings()
    default_model = str(settings.get("llm_model") or DEFAULT_MODEL)
    default_provider = str(settings.get("llm_provider") or DEFAULT_PROVIDER)
    default_tier = str(settings.get("llm_service_tier") or "flex")
    default_effort = str(settings.get("llm_effort") or "low")
    parser.add_argument(
        "--model", default=default_model,
        help=f"LLM model name for provider-backed translation/vision/proofreading (default: {default_model})",
    )
    parser.add_argument(
        "--strong-model", default=settings.get("llm_strong_model"),
        help="Optional stronger model for selectively escalating ambiguous/flagged translation blocks",
    )
    parser.add_argument(
        "--strong-provider", choices=["openai", "openrouter"], default=None,
        help="Provider backend for the strong escalation model (default: same as main provider)",
    )
    parser.add_argument("--strong-base-url", default=None, help="Base URL for the strong escalation model")
    parser.add_argument(
        "--strong-api-key-env", default=None,
        help="Environment variable holding the strong model API key",
    )
    parser.add_argument(
        "--strong-api", choices=["responses", "chat"], default=None,
        help="API surface for the strong escalation model",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument(
        "--provider", choices=["openai", "openrouter"], default=None,
        help=f"LLM provider backend (default: {default_provider} unless --base-url is set)",
    )
    parser.add_argument("--api-key-env", default=None, help="Environment variable holding the API key")
    parser.add_argument(
        "--api", choices=["responses", "chat"], default=None,
        help="API surface (default: responses for openai, chat for openrouter)",
    )
    parser.add_argument(
        "--service-tier", default=None,
        help=f"Provider service tier (default: {default_tier} for openai; unused for openrouter)",
    )
    parser.add_argument(
        "--effort", default=None,
        help=f"Reasoning effort (default: {default_effort} for openai; optional for openrouter)",
    )
    parser.add_argument(
        "--max-output-tokens", "--llm-max-output-tokens", dest="llm_max_output_tokens",
        type=int, default=None, help="Maximum output tokens per LLM call",
    )


def build_provider_config(args: argparse.Namespace) -> dict[str, Any]:
    """Build normalized LLM provider configuration keys from parsed CLI args."""
    if getattr(args, "mock_mode", False):
        return {}
    settings = load_settings()
    config: dict[str, Any] = {}
    raw_base_url = getattr(args, "base_url", None)
    raw_provider = getattr(args, "provider", None)
    settings_provider = str(settings.get("llm_provider") or DEFAULT_PROVIDER)
    if raw_provider:
        provider = raw_provider
    elif raw_base_url:
        provider = "openai-compatible"
    else:
        provider = settings_provider
    same_as_settings_provider = provider == settings_provider
    profile = provider_profile(provider)
    settings_base_url = (
        str(settings.get("llm_base_url") or "") if same_as_settings_provider else ""
    )
    base_url = raw_base_url if raw_base_url is not None else settings_base_url
    if base_url:
        config["llm_base_url"] = base_url
    main_api_key_env = (
        getattr(args, "api_key_env", None)
        or (str(settings.get("llm_api_key_env") or "") if same_as_settings_provider else "")
        or profile.get("api_key_env") or ""
    )
    main_api = (
        getattr(args, "api", None)
        or (str(settings.get("llm_api") or "") if same_as_settings_provider else "")
        or profile.get("api") or "chat"
    )
    main_base_url = base_url or profile.get("base_url") or ""

    model = getattr(args, "model", None)
    if model is None:
        model = settings.get("llm_model") or DEFAULT_MODEL
    if model:
        config["llm_model"] = model

    strong_model = getattr(args, "strong_model", None)
    if strong_model is None:
        strong_model = settings.get("llm_strong_model") or ""
    if strong_model:
        config["llm_strong_model"] = strong_model
        strong_provider_arg = (
            getattr(args, "strong_provider", None) or settings.get("llm_strong_provider")
        )
        strong_base_url = (
            getattr(args, "strong_base_url", None) or settings.get("llm_strong_base_url")
        )
        strong_key_env = (
            getattr(args, "strong_api_key_env", None) or settings.get("llm_strong_api_key_env")
        )
        strong_api = getattr(args, "strong_api", None) or settings.get("llm_strong_api")
        if strong_provider_arg or strong_base_url or strong_key_env or strong_api:
            strong_provider = strong_provider_arg or provider
            strong_profile = provider_profile(strong_provider)
            same_provider = strong_provider == provider
            config["llm_strong_provider"] = strong_provider
            if strong_base_url:
                config["llm_strong_base_url"] = strong_base_url
            elif same_provider:
                if main_base_url:
                    config["llm_strong_base_url"] = main_base_url
            elif strong_profile.get("base_url"):
                config["llm_strong_base_url"] = strong_profile["base_url"]
            if strong_key_env:
                config["llm_strong_api_key_env"] = strong_key_env
            elif same_provider:
                if main_api_key_env:
                    config["llm_strong_api_key_env"] = main_api_key_env
            elif strong_profile.get("api_key_env"):
                config["llm_strong_api_key_env"] = strong_profile["api_key_env"]
            config["llm_strong_api"] = (
                strong_api
                or (main_api if same_provider else strong_profile.get("api"))
                or "chat"
            )

    service_tier_arg = getattr(args, "service_tier", None)
    effort_arg = getattr(args, "effort", None)
    if model or strong_model:
        config["llm_provider"] = provider
        if main_base_url:
            config["llm_base_url"] = main_base_url
        if main_api_key_env:
            config["llm_api_key_env"] = main_api_key_env
        api = main_api
        config["llm_api"] = api
        settings_tier = (
            str(settings.get("llm_service_tier") or "") if same_as_settings_provider else ""
        )
        settings_effort = (
            str(settings.get("llm_effort") or "") if same_as_settings_provider else ""
        )
        if service_tier_arg is not None:
            service_tier = service_tier_arg
        elif api == "responses":
            service_tier = settings_tier or profile.get("service_tier")
        else:
            service_tier = ""
        if service_tier:
            config["llm_service_tier"] = service_tier
        effort = effort_arg if effort_arg is not None else (settings_effort or profile.get("effort"))
        if effort:
            config["llm_effort"] = effort
    else:
        if service_tier_arg is not None:
            config["llm_service_tier"] = service_tier_arg
        if effort_arg is not None:
            config["llm_effort"] = effort_arg

    max_tokens = getattr(args, "llm_max_output_tokens", None)
    if max_tokens is None:
        max_tokens = settings.get("llm_max_output_tokens")
    if max_tokens is not None:
        config["llm_max_output_tokens"] = max_tokens
    return config


def normalize_provider_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Promote llm_strong_* settings to primary llm_* keys when llm_model is omitted."""
    normalized = dict(config)
    if not normalized.get("llm_model") and normalized.get("llm_strong_model"):
        normalized["llm_model"] = normalized["llm_strong_model"]
        for strong_key, target_key in (
            ("llm_strong_provider", "llm_provider"),
            ("llm_strong_base_url", "llm_base_url"),
            ("llm_strong_api_key_env", "llm_api_key_env"),
            ("llm_strong_api", "llm_api"),
        ):
            if normalized.get(strong_key):
                normalized[target_key] = normalized[strong_key]
    return normalized


def build_provider_callables(config: Mapping[str, Any], project: Path | None = None) -> dict[str, Callable[..., Any]]:
    """Return phase provider callables when an LLM model is configured."""
    if config.get("mock_mode"):
        return {}
    effective = normalize_provider_config(config)
    if not resolve_settings(effective)["model"]:
        return {}
    config = effective
    provider = str(config.get("llm_provider") or "").strip().lower()
    api_surface = str(config.get("llm_api") or "").strip().lower()
    text_config: Mapping[str, Any] = config
    if (
        (provider == "openrouter" or (provider == "openai" and api_surface == "chat"))
        and str(config.get("llm_effort") or "").strip().lower() not in {"", "none"}
    ):
        # Text tasks do not need chain-of-thought on chat endpoints; keep configured effort
        # (e.g. low) for vision/layout calls and OpenAI Responses reasoning models.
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
        "rule_distiller": llm_rule_distiller_callable(text_config, project),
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


# Retained for existing regression tests importing _cost_usd directly.
_cost_usd = compute_cost_usd


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_PROVIDER",
    "GLOSSARY_SYSTEM",
    "PROMPT_VERSION",
    "PROOFREAD_SYSTEM",
    "PROVIDER_PROFILES",
    "SEMANTIC_JUDGE_SYSTEM",
    "TRANSLATE_SYSTEM",
    "VISION_SYSTEM",
    "ProviderHTTPError",
    "_cost_usd",
    "add_provider_args",
    "build_provider_callables",
    "build_provider_config",
    "chat",
    "llm_glossary_callable",
    "llm_proofread_callable",
    "llm_rule_distiller_callable",
    "llm_reverse_callable",
    "llm_semantic_evaluator_callable",
    "llm_translate_callable",
    "llm_vision_callable",
    "normalize_provider_config",
    "provider_profile",
]
