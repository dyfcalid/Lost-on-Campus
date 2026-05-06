"""Shared provider-aware helpers for the eval_subtask_*_vlm.py scripts.

Provides a unified way to:
  * detect the provider (``vllm`` / ``openai`` / ``gemini``) from the model name,
  * construct an ``OpenAI`` client with provider-aware ``api_key`` / ``base_url`` defaults,
  * sanitize multimodal messages so non-vLLM providers do not reject custom fields,
  * build provider-aware structured-output kwargs (vLLM: regex, OpenAI/Gemini: JSON schema).

This mirrors the implementation pattern already used in ``navigation/vlm.py``.
"""

from __future__ import annotations

import copy
import os
import re
from typing import Any, Dict, List, Optional, Sequence

from openai import OpenAI


_DEFAULT_BASE_URLS: Dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


def detect_provider(model_name: Optional[str]) -> str:
    """Heuristically infer the provider from a model name."""
    name = (model_name or "").lower()
    if (
        name.startswith("gpt-")
        or name.startswith("gpt5")
        or name.startswith("chatgpt")
        or re.match(r"^o[134]\b", name)
        or re.match(r"^o[134]-", name)
    ):
        return "openai"
    if "gemini" in name:
        return "gemini"
    return "vllm"


def resolve_provider_settings(
    model_name: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict[str, str]:
    """Resolve ``provider`` / ``api_key`` / ``base_url`` with sensible defaults."""
    p = (provider or detect_provider(model_name) or "vllm").lower()
    if p not in ("vllm", "openai", "gemini"):
        raise ValueError(f"Unsupported provider: {p!r} (expected vllm | openai | gemini)")

    key = api_key
    if not key or key == "xxxx":
        if p == "openai":
            key = os.getenv("OPENAI_API_KEY", key or "xxxx")
        elif p == "gemini":
            key = (
                os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
                or (key or "xxxx")
            )
        else:
            key = key or "xxxx"

    url = base_url
    if not url:
        url = _DEFAULT_BASE_URLS.get(p, "http://localhost:8010/v1")

    return {"provider": p, "api_key": key, "base_url": url}


def make_client(
    model_name: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
):
    """Create an ``OpenAI`` client and return ``(client, provider)``."""
    settings = resolve_provider_settings(model_name, provider, api_key, base_url)
    client = OpenAI(api_key=settings["api_key"], base_url=settings["base_url"])
    return client, settings["provider"], settings["base_url"]


def sanitize_messages(messages: List[dict], provider: str) -> List[dict]:
    """Strip vLLM-specific extension fields (e.g. ``image_url.name``) for non-vLLM providers."""
    if provider == "vllm":
        return messages

    sanitized: List[dict] = []
    for msg in messages:
        new_msg = {"role": msg.get("role")}
        content = msg.get("content")
        if isinstance(content, list):
            new_content: List[Any] = []
            for item in content:
                if not isinstance(item, dict):
                    new_content.append(item)
                    continue
                if item.get("type") == "image_url":
                    iu = item.get("image_url", {}) or {}
                    new_iu: Dict[str, Any] = {"url": iu.get("url")}
                    if "detail" in iu:
                        new_iu["detail"] = iu["detail"]
                    new_content.append({"type": "image_url", "image_url": new_iu})
                else:
                    new_content.append(item)
            new_msg["content"] = new_content
        else:
            new_msg["content"] = content
        sanitized.append(new_msg)
    return sanitized


def apply_structured_output(
    request_kwargs: Dict[str, Any],
    provider: str,
    *,
    use_guided_decoding: bool = True,
    regex: Optional[str] = None,
    schema: Optional[Dict[str, Any]] = None,
    schema_name: str = "response",
) -> Dict[str, Any]:
    """Mutate ``request_kwargs`` in place to apply provider-aware structured output.

    For vLLM: ``extra_body.structured_outputs.regex``.
    For OpenAI / Gemini OpenAI-compat: ``response_format`` with a JSON schema.
    """
    if provider == "vllm":
        extra_body = request_kwargs.setdefault("extra_body", {})
        if use_guided_decoding and regex is not None:
            extra_body["structured_outputs"] = {"regex": regex}
        extra_body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    else:
        if use_guided_decoding and schema is not None:
            request_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": copy.deepcopy(schema),
                    "strict": True,
                },
            }
        request_kwargs.setdefault("reasoning_effort", "low")
    return request_kwargs


# ---------------------------------------------------------------------------
# JSON schema factories matching the regex patterns used in the eval scripts
# ---------------------------------------------------------------------------

def answer_schema(letters: Sequence[str], use_cot: bool = True) -> Dict[str, Any]:
    """Schema for ``{"Thought": str, "Answer": <letter>}`` style responses."""
    props: Dict[str, Any] = {
        "Answer": {"type": "string", "enum": list(letters)},
    }
    required = ["Answer"]
    if use_cot:
        props = {"Thought": {"type": "string"}, **props}
        required = ["Thought", "Answer"]
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def actions_schema(
    letters: Sequence[str] = ("W", "A", "S", "D", "Q", "E"),
    use_cot: bool = True,
) -> Dict[str, Any]:
    """Schema for ``{"Thought": str, "Actions": [<letter>, ...]}`` responses."""
    props: Dict[str, Any] = {
        "Actions": {
            "type": "array",
            "items": {"type": "string", "enum": list(letters)},
        },
    }
    required = ["Actions"]
    if use_cot:
        props = {"Thought": {"type": "string"}, **props}
        required = ["Thought", "Actions"]
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }
