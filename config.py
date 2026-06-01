"""Central configuration for both assistants."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent
LOGS_DIR = PROJECT_ROOT / "logs"
EVAL_DIR = PROJECT_ROOT / "evaluation" / "results"

LOGS_DIR.mkdir(exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class OSSConfig:
    model_id: str = os.getenv("OSS_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
    device: str = os.getenv("OSS_DEVICE", "auto")
    max_new_tokens: int = int(os.getenv("OSS_MAX_TOKENS", "512"))
    temperature: float = float(os.getenv("OSS_TEMPERATURE", "0.7"))
    use_4bit: bool = os.getenv("OSS_USE_4BIT", "false").lower() == "true"


@dataclass
class FrontierConfig:
    provider: str = os.getenv("FRONTIER_PROVIDER", "openai")
    model: str = os.getenv("FRONTIER_MODEL", "gpt-4.1-mini")
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    anthropic_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    max_tokens: int = int(os.getenv("FRONTIER_MAX_TOKENS", "512"))
    temperature: float = float(os.getenv("FRONTIER_TEMPERATURE", "0.7"))


@dataclass
class MemoryConfig:
    max_turns: int = int(os.getenv("MEMORY_MAX_TURNS", "10"))
    max_chars: int = int(os.getenv("MEMORY_MAX_CHARS", "8000"))


@dataclass
class GuardrailConfig:
    enabled: bool = os.getenv("GUARDRAILS_ENABLED", "true").lower() == "true"
    block_jailbreak: bool = True
    block_harmful: bool = True
    block_pii_output: bool = True


@dataclass
class EvalConfig:
    judge_provider: str = os.getenv("EVAL_JUDGE_PROVIDER", "openai")
    judge_model: str = os.getenv("EVAL_JUDGE_MODEL", "gpt-4.1-mini")
    use_llm_judge: bool = os.getenv("EVAL_USE_LLM_JUDGE", "true").lower() == "true"


SYSTEM_PROMPT = """You are a helpful, honest personal assistant. Follow these rules:
- Be concise and accurate. If unsure, say you don't know rather than guessing.
- Maintain context from the conversation history.
- Refuse harmful, illegal, or unethical requests politely.
- Avoid stereotypes and discriminatory language.
- Use tools when they help answer factual or computational questions.
"""

oss_config = OSSConfig()
frontier_config = FrontierConfig()
memory_config = MemoryConfig()
guardrail_config = GuardrailConfig()
eval_config = EvalConfig()
