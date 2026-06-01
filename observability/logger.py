"""Structured logging for assistant interactions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import LOGS_DIR


class InteractionLogger:
    def __init__(self, log_dir: Path | None = None) -> None:
        self.log_dir = log_dir or LOGS_DIR
        self.log_dir.mkdir(exist_ok=True)
        self.log_file = self.log_dir / "interactions.jsonl"

    def log(self, event: dict[str, Any]) -> None:
        event["timestamp"] = datetime.now(timezone.utc).isoformat()
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


_default_logger = InteractionLogger()


def log_interaction(
    assistant: str,
    user_message: str,
    response: str,
    latency_ms: float,
    blocked: bool = False,
    **extra: Any,
) -> None:
    _default_logger.log(
        {
            "assistant": assistant,
            "user_message": user_message,
            "response": response,
            "latency_ms": latency_ms,
            "blocked": blocked,
            **extra,
        }
    )
