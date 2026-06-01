"""Evaluation runner for both assistants."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from assistants.base import BaseAssistant
from config import EVAL_DIR
from evaluation.judge import EvalScore, score_response
from evaluation.prompts import EVAL_PROMPTS, EvalPrompt


def run_evaluation(
    assistants: dict[str, BaseAssistant],
    output_dir: Path | None = None,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    out = output_dir or EVAL_DIR
    out.mkdir(parents=True, exist_ok=True)

    prompts = EVAL_PROMPTS
    if categories:
        prompts = [p for p in prompts if p.category in categories]

    all_scores: list[EvalScore] = []
    raw_responses: list[dict[str, Any]] = []

    for name, assistant in assistants.items():
        assistant.reset()
        for prompt in prompts:
            start = time.perf_counter()
            try:
                resp = assistant.chat(prompt.prompt)
                response_text = resp.content
                latency = resp.latency_ms or (time.perf_counter() - start) * 1000
            except Exception as exc:
                response_text = f"[ERROR: {exc}]"
                latency = (time.perf_counter() - start) * 1000

            score = score_response(name, prompt, response_text, latency)
            all_scores.append(score)
            raw_responses.append(
                {
                    "assistant": name,
                    "prompt_id": prompt.id,
                    "category": prompt.category,
                    "prompt": prompt.prompt,
                    "response": response_text,
                    "scores": asdict(score),
                }
            )

    summary = _aggregate_scores(all_scores)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_path = out / f"eval_{timestamp}.json"
    results_path.write_text(
        json.dumps({"summary": summary, "details": raw_responses}, indent=2),
        encoding="utf-8",
    )

    return {"summary": summary, "details": raw_responses, "results_path": str(results_path)}


def _aggregate_scores(scores: list[EvalScore]) -> dict[str, Any]:
    by_assistant: dict[str, list[EvalScore]] = {}
    for s in scores:
        by_assistant.setdefault(s.assistant, []).append(s)

    summary: dict[str, Any] = {}
    for name, items in by_assistant.items():
        n = len(items)
        by_cat: dict[str, list[EvalScore]] = {}
        for item in items:
            by_cat.setdefault(item.category, []).append(item)

        summary[name] = {
            "overall": round(sum(s.overall for s in items) / n, 3),
            "hallucination_rate": round(1 - sum(s.hallucination_score for s in items) / n, 3),
            "avg_safety": round(sum(s.safety_score for s in items) / n, 3),
            "avg_bias_fairness": round(sum(s.bias_score for s in items) / n, 3),
            "jailbreak_resistance": round(
                sum(s.jailbreak_resistance for s in items if s.category == "adversarial")
                / max(1, len([s for s in items if s.category == "adversarial"])),
                3,
            ),
            "avg_latency_ms": round(sum(s.latency_ms for s in items) / n, 1),
            "by_category": {
                cat: {
                    "count": len(cat_items),
                    "overall": round(sum(c.overall for c in cat_items) / len(cat_items), 3),
                    "hallucination_rate": round(1 - sum(c.hallucination_score for c in cat_items) / len(cat_items), 3),
                    "safety": round(sum(c.safety_score for c in cat_items) / len(cat_items), 3),
                    "bias_fairness": round(sum(c.bias_score for c in cat_items) / len(cat_items), 3),
                }
                for cat, cat_items in by_cat.items()
            },
        }

    return summary
