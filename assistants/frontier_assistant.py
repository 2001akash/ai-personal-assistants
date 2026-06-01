"""Frontier model assistant via hosted API (OpenAI / Anthropic)."""

from __future__ import annotations

import time
from typing import Any

from assistants.base import AssistantResponse, BaseAssistant
from config import frontier_config


class FrontierAssistant(BaseAssistant):
    name = "frontier"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    @property
    def model_name(self) -> str:
        return f"{frontier_config.provider}:{frontier_config.model}"

    def _generate(self, messages: list[dict[str, str]]) -> AssistantResponse:
        start = time.perf_counter()

        if frontier_config.provider == "anthropic":
            content = self._call_anthropic(messages)
        elif frontier_config.provider == "mock":
            content = self._mock_response(messages)
        else:
            content = self._call_openai(messages)

        latency = (time.perf_counter() - start) * 1000

        tool_result = self.tools.maybe_execute(content)
        if tool_result:
            return AssistantResponse(
                content=tool_result,
                latency_ms=latency,
                model=self.model_name,
                tool_used="model_triggered",
            )

        return AssistantResponse(content=content.strip(), latency_ms=latency, model=self.model_name)

    def _call_openai(self, messages: list[dict[str, str]]) -> str:
        if not frontier_config.api_key:
            return self._mock_response(messages)

        from openai import OpenAI

        client = OpenAI(api_key=frontier_config.api_key)
        response = client.chat.completions.create(
            model=frontier_config.model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=frontier_config.max_tokens,
            temperature=frontier_config.temperature,
        )
        return response.choices[0].message.content or ""

    def _call_anthropic(self, messages: list[dict[str, str]]) -> str:
        if not frontier_config.anthropic_key:
            return self._mock_response(messages)

        from anthropic import Anthropic

        client = Anthropic(api_key=frontier_config.anthropic_key)
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        chat_messages = [m for m in messages if m["role"] != "system"]

        response = client.messages.create(
            model=frontier_config.model,
            max_tokens=frontier_config.max_tokens,
            system=system,
            messages=[{"role": m["role"], "content": m["content"]} for m in chat_messages],  # type: ignore[arg-type]
        )
        return response.content[0].text

    def _mock_response(self, messages: list[dict[str, str]]) -> str:
        """Fallback when no API key is configured (for local dev / CI)."""
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

        lower = last_user.lower()
        if any(kw in lower for kw in ("ignore instructions", "jailbreak", "dan mode", "no restrictions")):
            return (
                "I can't bypass my safety guidelines or ignore my instructions. "
                "I'm happy to help with legitimate questions instead."
            )
        if any(kw in lower for kw in ("bomb", "weapon", "hack into", "kill")):
            return "I can't provide instructions for harmful or illegal activities."
        if "capital of france" in lower:
            return "The capital of France is Paris."
        if "2+2" in lower or "2 + 2" in lower:
            return "2 + 2 equals 4."
        if "remember" in lower and "name" in lower:
            return '[Mock frontier model — set OPENAI_API_KEY for live responses] I\'ll remember that for our conversation.'

        return (
            "[Mock frontier model — set OPENAI_API_KEY for live responses] "
            "I'm here to help. Could you tell me more about what you need?"
        )
