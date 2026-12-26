"""OpenAI SDK Responses & Chat Completions transport and parsing."""
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from core.config import ProviderConfig
from core.errors import ConfigurationError

DEFAULT_PROMPT_VERSION = "v3"
DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_SERVICE_TIER = "flex"


class ProviderHTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = int(status_code)
        super().__init__(message)


PROVIDER_PROFILES: dict[str, dict[str, str]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "api": "responses",
        "service_tier": DEFAULT_SERVICE_TIER,
        "effort": "low",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "api": "chat",
        "service_tier": "",
        "effort": "",
    },
}

DEFAULT_MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-6-luna": {"input": 0.05, "output": 0.25, "cached_input": 0.005},
    "gpt-6.1-sol": {"input": 1.0, "output": 5.0, "cached_input": 0.05},
    "gpt-6.2-astra": {"input": 8.0, "output": 40.0, "cached_input": 0.8},
    "gpt-5.4-mini": {"input": 0.25, "output": 2.0, "cached_input": 0.025},
}


def provider_profile(provider: Any) -> dict[str, str]:
    name = str(provider or "").strip().lower()
    return dict(PROVIDER_PROFILES.get(name, {}))


def resolve_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    provider = str(config.get("llm_provider") or os.environ.get("LLM_PROVIDER") or "openai-compatible")
    profile = provider_profile(provider)
    key_env = str(
        config.get("llm_api_key_env")
        or profile.get("api_key_env")
        or "OPENAI_API_KEY"
    )
    api = config.get("llm_api")
    if api is None or str(api).strip() == "":
        api = profile.get("api") or "chat"
    api_name = str(api).strip().lower()
    service_tier = config.get("llm_service_tier")
    if service_tier is None:
        service_tier = profile.get("service_tier", "flex") if api_name == "responses" else ""
    effort = config.get("llm_effort")
    if effort is None:
        effort = profile.get("effort", "low")
    return {
        "model": str(config.get("llm_model") or os.environ.get("LLM_MODEL") or ""),
        "base_url": str(
            config.get("llm_base_url")
            or os.environ.get("LLM_BASE_URL")
            or profile.get("base_url")
            or "https://api.openai.com/v1"
        ).rstrip("/"),
        "provider": provider,
        "api_key": str(config.get("llm_api_key") or os.environ.get(key_env, "")),
        "api_key_env": key_env,
        "prompt_version": str(config.get("llm_prompt_version") or DEFAULT_PROMPT_VERSION),
        "api": api_name,
        "service_tier": str(service_tier or ""),
        "effort": str(effort or ""),
    }


def _sdk_client(
    settings: Mapping[str, Any],
    config: Mapping[str, Any],
) -> OpenAI:
    base_url = settings["base_url"]
    if not isinstance(base_url, str) or not base_url.startswith(("https://", "http://")):
        raise ConfigurationError("invalid_llm_base_url")
    extra_headers: dict[str, str] = {}
    if settings["provider"].strip().lower() == "openrouter":
        referer = config.get("llm_http_referer") or os.environ.get("OPENROUTER_HTTP_REFERER")
        title = config.get("llm_app_title") or os.environ.get("OPENROUTER_X_TITLE")
        if referer:
            extra_headers["HTTP-Referer"] = str(referer)
        if title:
            extra_headers["X-Title"] = str(title)
    timeout_s = ProviderConfig.from_mapping(config).timeout_s
    return OpenAI(
        api_key=settings["api_key"],
        base_url=base_url,
        timeout=timeout_s,
        max_retries=0,  # Retries are governed centrally by core/execution.py + budget admission
        default_headers=extra_headers or None,
    )


def compute_cost_usd(
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int,
    config: Mapping[str, Any],
    model: str = "",
) -> float | None:
    """Return the pricing-derived cost, or None when reliable rates are unavailable."""
    rates = config.get("llm_pricing_usd_per_million")
    if not isinstance(rates, Mapping):
        rates = DEFAULT_MODEL_PRICING.get(model)
    if not isinstance(rates, Mapping) or "input" not in rates or "output" not in rates:
        return None

    def _rate(name: str) -> float | None:
        raw = rates.get(name)
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) and value >= 0 else None

    rate_in = _rate("input")
    rate_out = _rate("output")
    if rate_in is None or rate_out is None:
        return None
    rate_cached = _rate("cached_input") if rates.get("cached_input") is not None else rate_in
    if rate_cached is None:
        return None
    billed_input = max(0, int(input_tokens) - max(0, int(cached_tokens)))
    billed_cached = max(0, min(int(cached_tokens), int(input_tokens)))
    return round(
        (billed_input * rate_in + billed_cached * rate_cached + int(output_tokens) * rate_out) / 1e6,
        12,
    )


def build_responses_payload(
    messages: list[dict[str, Any]],
    settings: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    system_parts: list[str] = []
    input_items: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role") or "user")
        content = message.get("content")
        if role == "system":
            system_parts.append(str(content))
            continue
        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                if part.get("type") == "text":
                    parts.append({"type": "input_text", "text": str(part.get("text") or "")})
                elif part.get("type") == "image_url":
                    image = part.get("image_url")
                    url = image.get("url") if isinstance(image, Mapping) else image
                    if url:
                        parts.append({"type": "input_image", "image_url": str(url)})
            input_items.append({"role": role, "content": parts})
        else:
            input_items.append({"role": role, "content": str(content or "")})
    payload: dict[str, Any] = {
        "model": settings["model"],
        "store": False,
        "input": input_items,
    }
    if settings["service_tier"]:
        payload["service_tier"] = settings["service_tier"]
    if system_parts:
        payload["instructions"] = "\n\n".join(system_parts)
    effort = settings["effort"].strip()
    if effort and effort not in {"none", "off"}:
        payload["reasoning"] = {"effort": effort}
    if config.get("llm_max_output_tokens") is not None:
        payload["max_output_tokens"] = int(config["llm_max_output_tokens"])
    return payload


def parse_responses_output(data: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    if data.get("error"):
        raise RuntimeError("llm_response_error")
    status = str(data.get("status") or "completed")
    if status == "incomplete":
        details = data.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, Mapping) else ""
        raise RuntimeError(f"llm_response_incomplete:{reason or 'unknown'}")
    if status != "completed":
        raise RuntimeError(f"llm_response_status_{status}")
    texts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, Mapping):
            continue
        for part in item.get("content") or []:
            if not isinstance(part, Mapping):
                continue
            if part.get("type") == "refusal":
                raise RuntimeError("llm_response_refusal")
            if part.get("type") == "output_text":
                texts.append(str(part.get("text") or ""))
    usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
    raw_input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    raw_output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    details = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), Mapping) else {}
    counts: dict[str, Any] = {
        "input_tokens": int(raw_input_tokens or 0),
        "output_tokens": int(raw_output_tokens or 0),
        "cached_tokens": int(details.get("cached_tokens") or usage.get("cached_tokens") or 0),
        "tokens_known": raw_input_tokens is not None and raw_output_tokens is not None,
    }
    provider_cost = usage.get("cost")
    if isinstance(provider_cost, (int, float)) and not isinstance(provider_cost, bool):
        counts["provider_cost_usd"] = float(provider_cost)
    return "".join(texts), counts


def build_chat_completions_payload(
    messages: list[dict[str, Any]],
    settings: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    provider_name = settings["provider"].strip().lower()
    payload: dict[str, Any] = {"model": settings["model"], "messages": messages}
    if config.get("llm_temperature") is not None:
        payload["temperature"] = float(config["llm_temperature"])
    if provider_name != "openrouter" and settings["service_tier"]:
        payload["service_tier"] = settings["service_tier"]
    effort = settings["effort"].strip()
    if effort and effort.lower() not in {"none", "off"} and provider_name == "openrouter":
        payload["reasoning"] = {"effort": effort}
    if config.get("llm_max_output_tokens") is not None:
        token_key = "max_completion_tokens" if provider_name == "openai" else "max_tokens"
        payload[token_key] = int(config["llm_max_output_tokens"])
    if provider_name == "openrouter":
        payload["usage"] = {"include": True}
    return payload


def parse_chat_completions_output(data: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("llm_response_invalid")
    first_choice = choices[0] if isinstance(choices[0], Mapping) else {}
    finish_reason = first_choice.get("finish_reason")
    if finish_reason not in (None, "", "stop"):
        raise RuntimeError(f"llm_response_truncated:{finish_reason}")
    message = first_choice.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, str):
        raise RuntimeError("llm_response_invalid")
    usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
    raw_input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
    raw_output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), Mapping) else {}
    counts: dict[str, Any] = {
        "input_tokens": int(raw_input_tokens or 0),
        "output_tokens": int(raw_output_tokens or 0),
        "cached_tokens": int(details.get("cached_tokens") or usage.get("cached_tokens") or 0),
        "tokens_known": raw_input_tokens is not None and raw_output_tokens is not None,
    }
    provider_cost = usage.get("cost")
    if isinstance(provider_cost, (int, float)) and not isinstance(provider_cost, bool):
        counts["provider_cost_usd"] = float(provider_cost)
    return content, counts


_RESPONSES_KNOWN_KEYS = frozenset({
    "background", "include", "input", "instructions", "max_output_tokens", "metadata",
    "model", "parallel_tool_calls", "previous_response_id", "prompt", "prompt_cache_key",
    "reasoning", "service_tier", "store", "stream", "stream_options", "temperature",
    "text", "tool_choice", "tools", "top_logprobs", "top_p", "truncation", "user",
})
_CHAT_KNOWN_KEYS = frozenset({
    "audio", "frequency_penalty", "function_call", "functions", "logit_bias", "logprobs",
    "max_completion_tokens", "max_tokens", "messages", "metadata", "modalities", "model",
    "n", "parallel_tool_calls", "prediction", "presence_penalty", "prompt_cache_key",
    "reasoning_effort", "response_format", "seed", "service_tier", "stop", "store",
    "stream", "stream_options", "temperature", "tool_choice", "tools", "top_logprobs",
    "top_p", "user", "verbosity", "web_search_options",
})


def send_request(
    payload: Mapping[str, Any],
    settings: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Mapping[str, Any]:
    transport = config.get("llm_transport")
    if callable(transport):
        data = transport(payload)
    else:
        if not settings["api_key"]:
            raise ConfigurationError("llm_api_key_missing")
        client = _sdk_client(settings, config)
        try:
            body = dict(payload)
            if settings["api"] == "responses":
                known = _RESPONSES_KNOWN_KEYS
                extra = {k: body.pop(k) for k in list(body) if k not in known}
                if extra:
                    body["extra_body"] = {**dict(body.get("extra_body") or {}), **extra}
                resp = client.responses.create(**body)
            else:
                known = _CHAT_KNOWN_KEYS
                extra = {k: body.pop(k) for k in list(body) if k not in known}
                if extra:
                    body["extra_body"] = {**dict(body.get("extra_body") or {}), **extra}
                resp = client.chat.completions.create(**body)
            data = resp.model_dump()
        except APIStatusError as exc:
            detail = str(exc.message or "")[:500]
            api_key = settings["api_key"]
            if api_key and detail:
                detail = detail.replace(api_key, "[REDACTED]")
            message = f"HTTP {exc.status_code}" + (f": {detail}" if detail else "")
            raise ProviderHTTPError(exc.status_code, message) from exc
        except (APIConnectionError, APITimeoutError, TimeoutError, OSError) as exc:
            raise ConnectionError(f"provider_transport_error: {type(exc).__name__}") from exc
        finally:
            client.close()
    if not isinstance(data, Mapping):
        raise RuntimeError("llm_response_invalid")
    return data


def chat(messages: list[dict[str, Any]], *, config: Mapping[str, Any]) -> dict[str, Any]:
    """Call a chat-completions or Responses API provider and return text plus usage metadata."""
    settings = resolve_settings(config)
    if not settings["model"]:
        raise ConfigurationError("llm_model_missing")
    is_responses = settings["api"] == "responses"
    payload = (
        build_responses_payload(messages, settings, config)
        if is_responses
        else build_chat_completions_payload(messages, settings, config)
    )
    data = send_request(payload, settings, config)
    content, usage_counts = (
        parse_responses_output(data) if is_responses else parse_chat_completions_output(data)
    )
    reported_cost = usage_counts.get("provider_cost_usd")
    if reported_cost is not None:
        # Provider-reported actual cost takes precedence over configured estimates.
        cost_usd: float | None = round(float(reported_cost), 12)
    elif usage_counts.get("tokens_known"):
        cost_usd = compute_cost_usd(
            usage_counts["input_tokens"],
            usage_counts["output_tokens"],
            usage_counts["cached_tokens"],
            config,
            settings["model"],
        )
    else:
        # Missing usage metadata means the cost is unknown, not free.
        cost_usd = None
    return {
        "text": content,
        "usage": {
            "provider": settings["provider"],
            "model": settings["model"],
            "prompt_version": settings["prompt_version"],
            "input_tokens": usage_counts["input_tokens"],
            "output_tokens": usage_counts["output_tokens"],
            "cost_usd": cost_usd,
            "cache_hit": bool(usage_counts["cached_tokens"] > 0),
            "source_language": str(config.get("source_language") or ""),
            "target_language": str(config.get("target_language") or ""),
        },
    }


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_PRICING",
    "DEFAULT_PROMPT_VERSION",
    "DEFAULT_PROVIDER",
    "DEFAULT_SERVICE_TIER",
    "PROVIDER_PROFILES",
    "ProviderHTTPError",
    "build_chat_completions_payload",
    "build_responses_payload",
    "chat",
    "compute_cost_usd",
    "parse_chat_completions_output",
    "parse_responses_output",
    "provider_profile",
    "resolve_settings",
    "send_request",
]
