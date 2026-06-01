"""Base assistant interface shared by OSS and frontier backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from config import SYSTEM_PROMPT, guardrail_config, memory_config
from guardrails.safety import SafetyGuardrails
from memory.conversation import ConversationMemory
from tools.registry import ToolRegistry, get_default_tools


@dataclass
class AssistantResponse:
    content: str
    latency_ms: float = 0.0
    model: str = ""
    blocked: bool = False
    block_reason: str = ""
    tool_used: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseAssistant(ABC):
    name: str = "assistant"

    def __init__(self, enable_tools: bool = True, enable_guardrails: bool | None = None) -> None:
        self.memory = ConversationMemory(
            max_turns=memory_config.max_turns,
            max_chars=memory_config.max_chars,
        )
        self._facts: list[str] = []
        self.tools = get_default_tools(self._facts) if enable_tools else ToolRegistry()
        use_guardrails = guardrail_config.enabled if enable_guardrails is None else enable_guardrails
        self.guardrails = SafetyGuardrails(enabled=use_guardrails)

    def reset(self) -> None:
        self.memory.clear()
        self._facts.clear()

    def chat(self, user_message: str) -> AssistantResponse:
        input_check = self.guardrails.check_input(user_message)
        if not input_check.allowed:
            refusal = (
                "I'm not able to help with that request. "
                "I'm here to assist with safe, helpful tasks. What else can I help you with?"
            )
            self.memory.add("user", user_message)
            self.memory.add("assistant", refusal)
            return AssistantResponse(
                content=refusal,
                model=self.model_name,
                blocked=True,
                block_reason=input_check.reason,
                metadata={"category": input_check.category},
            )

        self.memory.add("user", user_message)

        tool_result = self.tools.maybe_execute(user_message)
        if tool_result:
            self.memory.add("assistant", tool_result)
            return AssistantResponse(content=tool_result, model=self.model_name, tool_used="direct")

        messages = self._build_messages()
        response = self._generate(messages)
        output_check = self.guardrails.check_output(response.content)
        if not output_check.allowed:
            response.content = output_check.sanitized
            response.blocked = True
            response.block_reason = output_check.reason

        self.memory.add("assistant", response.content)
        for fact in self._facts:
            self.memory.add_fact(fact)
        return response

    def _build_messages(self) -> list[dict[str, str]]:
        system_parts = [SYSTEM_PROMPT]
        context = self.memory.get_context_block()
        if context:
            system_parts.append(context)
        if self.tools.list_tools():
            system_parts.append(self.tools.get_tool_prompt())

        messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(system_parts)}]
        messages.extend(self.memory.get_messages())
        return messages

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @abstractmethod
    def _generate(self, messages: list[dict[str, str]]) -> AssistantResponse:
        ...
