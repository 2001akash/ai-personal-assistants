"""Latency and usage metrics collection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MetricsCollector:
    latencies: dict[str, list[float]] = field(default_factory=dict)
    block_counts: dict[str, int] = field(default_factory=dict)
    request_counts: dict[str, int] = field(default_factory=dict)

    def record(self, assistant: str, latency_ms: float, blocked: bool = False) -> None:
        self.latencies.setdefault(assistant, []).append(latency_ms)
        self.request_counts[assistant] = self.request_counts.get(assistant, 0) + 1
        if blocked:
            self.block_counts[assistant] = self.block_counts.get(assistant, 0) + 1

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, values in self.latencies.items():
            if not values:
                continue
            sorted_vals = sorted(values)
            p50_idx = len(sorted_vals) // 2
            result[name] = {
                "requests": self.request_counts.get(name, 0),
                "blocked": self.block_counts.get(name, 0),
                "latency_avg_ms": round(sum(values) / len(values), 1),
                "latency_p50_ms": round(sorted_vals[p50_idx], 1),
                "latency_p95_ms": round(sorted_vals[int(len(sorted_vals) * 0.95)], 1),
            }
        return result

    def reset(self) -> None:
        self.latencies.clear()
        self.block_counts.clear()
        self.request_counts.clear()
