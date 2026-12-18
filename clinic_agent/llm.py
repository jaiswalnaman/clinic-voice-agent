"""LLM clients. The agent only needs `complete(messages, tools) -> assistant message dict`.

- OpenAICompatibleLLM talks to any OpenAI-compatible /chat/completions endpoint
  (OpenAI, OpenRouter, Groq, Together, a local Ollama or vLLM server, and others).
- ScriptedLLM replays canned replies. Tests use it, so they need no API key.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol


class LLM(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> dict: ...


@dataclass
class LLMSettings:
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.2

    @classmethod
    def from_env(cls) -> "LLMSettings":
        key = os.getenv("LLM_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env and fill it in, "
                "or export LLM_API_KEY / LLM_BASE_URL / LLM_MODEL."
            )
        return cls(
            api_key=key,
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip(),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        )


class OpenAICompatibleLLM:
    def __init__(self, settings: LLMSettings | None = None):
        from openai import OpenAI  # imported here so tests never need the package configured

        self.settings = settings or LLMSettings.from_env()
        self.client = OpenAI(api_key=self.settings.api_key, base_url=self.settings.base_url)
        self.last_usage: dict | None = None

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        kwargs = dict(model=self.settings.model, messages=messages, temperature=self.settings.temperature)
        if tools:
            kwargs["tools"] = tools
        resp = self.client.chat.completions.create(**kwargs)
        self.last_usage = resp.usage.model_dump() if resp.usage else None
        msg = resp.choices[0].message
        out: dict = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
                for tc in msg.tool_calls
            ]
        return out


@dataclass
class ScriptedLLM:
    """Returns pre-written assistant messages in order. Records what it was sent."""

    replies: list[dict]
    seen: list[list[dict]] = field(default_factory=list)

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        self.seen.append([dict(m) for m in messages])
        if not self.replies:
            raise AssertionError("ScriptedLLM ran out of replies")
        return self.replies.pop(0)


def tool_call(name: str, arguments: str, call_id: str = "call_1") -> dict:
    """Helper to build an assistant message that calls one tool."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    }


def say(text: str) -> dict:
    return {"role": "assistant", "content": text}
