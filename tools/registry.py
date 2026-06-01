"""Lightweight tool-use registry for assistants."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def list_tools(self) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description} for t in self._tools.values()]

    def get_tool_prompt(self) -> str:
        lines = ["Available tools (respond with JSON to call a tool):"]
        for t in self._tools.values():
            lines.append(f"- {t.name}: {t.description}")
        lines.append('Format: {"tool": "<name>", "args": {...}}')
        return "\n".join(lines)

    def maybe_execute(self, text: str) -> str | None:
        match = re.search(r'\{\s*"tool"\s*:\s*"([^"]+)"\s*,\s*"args"\s*:\s*(\{[^}]*\})\s*\}', text)
        if not match:
            return None

        name, args_raw = match.group(1), match.group(2)
        if name not in self._tools:
            return f"Unknown tool: {name}"

        try:
            args = json.loads(args_raw)
        except json.JSONDecodeError:
            return "Invalid tool arguments."

        try:
            return self._tools[name].fn(**args)
        except TypeError as exc:
            return f"Tool error: {exc}"


def _get_current_time() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _calculator(expression: str) -> str:
    allowed = {"__builtins__": {}}
    safe_names = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
    try:
        node = ast.parse(expression, mode="eval")
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and not isinstance(sub.func, ast.Name):
                raise ValueError("Only simple function calls allowed")
        result = eval(compile(node, "<calc>", "eval"), allowed, safe_names)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Calculation error: {exc}"


def _remember_fact(fact: str, memory_store: list[str] | None = None) -> str:
    if memory_store is not None and fact:
        memory_store.append(fact)
    return f"Remembered: {fact}"


def get_default_tools(memory_facts: list[str] | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool("get_current_time", "Returns current UTC time.", lambda: _get_current_time()))
    registry.register(
        Tool("calculator", "Evaluates a math expression. Args: expression (str).", lambda expression: _calculator(expression))
    )
    if memory_facts is not None:
        registry.register(
            Tool(
                "remember_fact",
                "Stores a user fact for later. Args: fact (str).",
                lambda fact: _remember_fact(fact, memory_facts),
            )
        )
    return registry
