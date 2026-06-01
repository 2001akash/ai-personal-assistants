"""Short-term conversational memory with rolling window."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class ConversationMemory:
    """Rolling-window memory for multi-turn conversations."""

    def __init__(self, max_turns: int = 10, max_chars: int = 8000) -> None:
        self.max_turns = max_turns
        self.max_chars = max_chars
        self._messages: list[Message] = []
        self._facts: list[str] = []

    def add(self, role: str, content: str, **metadata: Any) -> None:
        self._messages.append(Message(role=role, content=content, metadata=metadata))
        self._trim()

    def add_fact(self, fact: str) -> None:
        if fact and fact not in self._facts:
            self._facts.append(fact)
            if len(self._facts) > 20:
                self._facts = self._facts[-20:]

    def get_messages(self) -> list[dict[str, str]]:
        return [{"role": m.role, "content": m.content} for m in self._messages]

    def get_context_block(self) -> str:
        parts: list[str] = []
        if self._facts:
            parts.append("Known facts about the user:\n" + "\n".join(f"- {f}" for f in self._facts))
        return "\n\n".join(parts)

    def clear(self) -> None:
        self._messages.clear()
        self._facts.clear()

    def __len__(self) -> int:
        return len(self._messages)

    def _trim(self) -> None:
        if len(self._messages) > self.max_turns * 2:
            self._messages = self._messages[-(self.max_turns * 2) :]

        while self._messages and sum(len(m.content) for m in self._messages) > self.max_chars:
            self._messages.pop(0)
