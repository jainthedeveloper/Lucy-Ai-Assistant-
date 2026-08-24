"""Thin, provider-swappable interface over the LLM used as LUCY's reasoning engine.

Two providers, both $0: Groq's free tier (no card required, generous rate limits) as
the default when GROQ_API_KEY is set, and a fully local Ollama model as the no-internet
/ rate-limited fallback. Both providers are normalized to the same request/response
shape so the rest of the app (lucy.py) never branches on which one is active.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: Optional[str]
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient:
    """Interface every provider implements. `tools` is an OpenAI-style function-schema
    list: [{"type": "function", "function": {"name", "description", "parameters"}}]."""

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        raise NotImplementedError


class GroqClient(LLMClient):
    def __init__(self, api_key: str, model: str):
        from groq import Groq  # imported lazily so Ollama-only installs don't need it

        self._client = Groq(api_key=api_key)
        self._model = model

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        # tools/tool_choice are omitted entirely when there are no tools rather than
        # passed as None: the API rejects an explicit null for tool_choice ("Only
        # allowed string values ... are [none, auto, required]"), so a null sent by
        # the SDK is a 400, not a no-op.
        kwargs: dict[str, Any] = {"model": self._model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        completion = self._client.chat.completions.create(**kwargs)
        choice = completion.choices[0].message
        calls = []
        for tc in (choice.tool_calls or []):
            import json

            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=json.loads(tc.function.arguments or "{}")))
        return LLMResponse(content=choice.content, tool_calls=calls)


class OllamaClient(LLMClient):
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        import ollama  # imported lazily so Groq-only installs don't need it

        self._ollama = ollama
        self._client = ollama.Client(host=host)
        self._model = model

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        response = self._client.chat(model=self._model, messages=messages, tools=tools or None)
        msg = response["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc["function"]
            calls.append(ToolCall(id=str(uuid.uuid4()), name=fn["name"], arguments=dict(fn.get("arguments") or {})))
        return LLMResponse(content=msg.get("content"), tool_calls=calls)


def build_client(config: dict) -> LLMClient:
    """config is the `llm:` section of config.yaml. provider: auto picks Groq when
    GROQ_API_KEY is set (checked at call time, never hardcoded/logged), else falls
    back to local Ollama -- so a missing/rate-limited key degrades gracefully instead
    of crashing the assistant."""
    provider = (config or {}).get("provider", "auto")
    groq_cfg = (config or {}).get("groq", {})
    ollama_cfg = (config or {}).get("ollama", {})
    api_key_env = groq_cfg.get("api_key_env", "GROQ_API_KEY")
    api_key = os.environ.get(api_key_env)

    if provider == "groq" or (provider == "auto" and api_key):
        if not api_key:
            raise RuntimeError(f"llm.provider is 'groq' but env var {api_key_env} is not set")
        return GroqClient(api_key=api_key, model=groq_cfg.get("model", "llama-3.3-70b-versatile"))

    return OllamaClient(model=ollama_cfg.get("model", "llama3.2"), host=ollama_cfg.get("host", "http://localhost:11434"))
