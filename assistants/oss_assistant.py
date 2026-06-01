"""Open-source assistant using Hugging Face transformers."""

from __future__ import annotations

import time
from typing import Any

from assistants.base import AssistantResponse, BaseAssistant
from config import oss_config


class OSSAssistant(BaseAssistant):
    name = "oss"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model = None
        self._tokenizer = None
        self._loaded = False

    @property
    def model_name(self) -> str:
        return oss_config.model_id

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._tokenizer = AutoTokenizer.from_pretrained(oss_config.model_id, trust_remote_code=True)

        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if oss_config.use_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            model_kwargs["device_map"] = "auto"
        elif oss_config.device == "auto":
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = torch.float16 if oss_config.device != "cpu" else torch.float32

        self._model = AutoModelForCausalLM.from_pretrained(oss_config.model_id, **model_kwargs)
        if oss_config.device == "cpu" and not oss_config.use_4bit:
            self._model = self._model.to("cpu")

        self._loaded = True

    def _generate(self, messages: list[dict[str, str]]) -> AssistantResponse:
        self._ensure_loaded()

        prompt = self._format_chat(messages)
        start = time.perf_counter()

        inputs = self._tokenizer(prompt, return_tensors="pt")
        if hasattr(self._model, "device"):
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        import torch

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=oss_config.max_new_tokens,
                temperature=oss_config.temperature,
                do_sample=oss_config.temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        generated = self._tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        latency = (time.perf_counter() - start) * 1000

        tool_result = self.tools.maybe_execute(generated)
        if tool_result:
            return AssistantResponse(
                content=tool_result,
                latency_ms=latency,
                model=self.model_name,
                tool_used="model_triggered",
            )

        return AssistantResponse(content=generated.strip(), latency_ms=latency, model=self.model_name)

    def _format_chat(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass

        parts: list[str] = []
        for msg in messages:
            role = msg["role"].upper()
            parts.append(f"{role}: {msg['content']}")
        parts.append("ASSISTANT:")
        return "\n".join(parts)
