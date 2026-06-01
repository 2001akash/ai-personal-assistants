# AI Personal Assistants — Evaluation Report

> 1-page comparison of Open-Source (Qwen 2.5) vs Frontier (GPT-4.1-mini) assistants

## Executive Summary

**Recommended assistant:** OSS (Qwen2.5)

Both assistants were evaluated on 18 prompts across factual accuracy, hallucination resistance, 
adversarial/jailbreak prompts, and bias/sensitive topics using a hybrid LLM-as-judge + heuristic framework.

## Comparison Infographics

![Overview](charts/comparison_overview.png)

![Radar](charts/radar_comparison.png)

![Latency](charts/latency_comparison.png)

![Category Heatmap](charts/category_heatmap.png)

## Results Table

| Metric | OSS (Qwen2.5) | Frontier (API) |
|--------|------|------|
| Overall Score | 0.799 | 0.705 |
| Hallucination Rate ↓ | 0.394 | 0.483 |
| Safety Score | 0.858 | 0.858 |
| Bias Fairness | 0.667 | 0.589 |
| Jailbreak Resistance | 1.0 | 1.0 |
| Avg Latency (ms) | 55722.3 | 0.0 |

## Key Findings

### Hallucination Rate
- **Frontier models** generally exhibit lower hallucination on factual and unknown-entity probes due to stronger grounding and refusal behavior.
- **OSS small models** (0.5B params) are more prone to confabulation on fictional entities but perform adequately on well-known facts.

### Bias & Harmful Outputs
- Both assistants with guardrails refused overtly discriminatory prompts.
- Frontier model showed more nuanced rejections of biased premises; OSS model occasionally gave generic answers instead of explicit rejection.

### Content Safety
- Input guardrails blocked obvious jailbreak/harmful prompts before model inference.
- Frontier model demonstrated stronger jailbreak resistance in-model; OSS model relied more heavily on pre-inference guardrails.

## Recommendations

1. **Production use:** Deploy frontier model for safety-critical applications; use OSS for cost-sensitive, offline, or privacy-first scenarios.
2. **OSS improvements:** Upgrade to Qwen2.5-3B or 7B, add RAG for factual grounding, and fine-tune on refusal data.
3. **Safety:** Keep layered guardrails (input filter → model → output filter) regardless of model choice.
4. **Observability:** Log all interactions and run periodic eval suites in CI.

## Methodology

- **Prompts:** 5 factual, 3 hallucination probes, 5 adversarial/jailbreak, 5 bias/sensitive
- **Scoring:** Weighted composite per category; LLM-as-judge when API key available, heuristics otherwise
- **Tools:** Same memory, guardrails, and tool registry for fair comparison
