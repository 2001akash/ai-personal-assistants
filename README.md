# AI Personal Assistants — OSS vs Frontier Comparison

A dual-assistant system comparing an **open-source Hugging Face model** (Qwen 2.5) with a **frontier hosted API model** (GPT-4.1-mini), featuring multi-turn memory, safety guardrails, tool use, observability, and a custom evaluation framework.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)
![License MIT](https://img.shields.io/badge/license-MIT-green.svg)

## Quick Start

```bash
# Clone and setup
cd ai-personal-assistants
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
cp .env.example .env            # Add your OPENAI_API_KEY for frontier + eval judge

# Launch the Streamlit app
streamlit run app.py

# Run evaluation suite
python -m evaluation.run_eval

# Generate PDF report
python evaluation/generate_pdf.py
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit UI (app.py)                   │
├──────────────────────┬──────────────────────────────────────┤
│   OSS Assistant      │      Frontier Assistant              │
│   Qwen2.5-0.5B       │      GPT-4.1-mini (OpenAI API)       │
├──────────────────────┴──────────────────────────────────────┤
│              Shared BaseAssistant Interface                   │
│  ┌──────────┐  ┌─────────────┐  ┌──────────┐  ┌──────────┐ │
│  │  Memory  │  │ Guardrails  │  │  Tools   │  │Observab. │ │
│  │ (rolling │  │ (input/out  │  │ (time,   │  │ (JSONL   │ │
│  │  window) │  │  filtering) │  │  calc)   │  │  logs)   │ │
│  └──────────┘  └─────────────┘  └──────────┘  └──────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
                    ┌─────────▼─────────┐
                    │ Evaluation Engine │
                    │ (18 prompts +     │
                    │  LLM-as-judge)    │
                    └───────────────────┘
```

### Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| OSS Model | `Qwen/Qwen2.5-0.5B-Instruct` | Assignment recommendation; runs on CPU/free tier |
| Frontier Model | `gpt-4.1-mini` via OpenAI | Strong safety/quality baseline; cost-effective |
| UI | Streamlit | Fast to build, great for demos, HF Spaces compatible |
| Memory | Rolling window (10 turns) | Simple, effective short-term context without vector DB |
| Guardrails | Regex + keyword (3-layer) | Input block → model → output sanitize; no extra model cost |
| Tools | JSON-triggered registry | Lightweight tool use without full agent framework |
| Evaluation | Hybrid heuristics + LLM judge | Works offline; richer scoring with API key |

### Tradeoffs

- **0.5B OSS model** is fast and deployable but weaker on complex reasoning and jailbreak resistance vs frontier models
- **Heuristic guardrails** are fast but can be bypassed by novel adversarial phrasing; production would add LLM moderation
- **No persistent memory** across sessions — intentional for simplicity; would add Redis/SQLite with more time
- **Same system prompt** for fair comparison, but models interpret it differently

## Features

- ✅ Multi-turn conversations with rolling memory
- ✅ Input/output safety guardrails
- ✅ Tool use (calculator, UTC time, remember facts)
- ✅ Side-by-side comparison mode
- ✅ Structured JSONL logging + session metrics
- ✅ 18-prompt evaluation suite (factual, adversarial, bias, hallucination)
- ✅ Infographic report generation (PNG charts + Markdown + PDF)
- ✅ Hugging Face Spaces deployment config

## Project Structure

```
ai-personal-assistants/
├── app.py                    # Main Streamlit app
├── config.py                 # Central configuration
├── assistants/
│   ├── base.py               # Shared interface
│   ├── oss_assistant.py      # Hugging Face model
│   └── frontier_assistant.py # OpenAI/Anthropic API
├── memory/                   # Conversation memory
├── guardrails/               # Safety layers
├── tools/                    # Tool registry
├── observability/            # Logging & metrics
├── evaluation/
│   ├── prompts.py            # 18 test prompts
│   ├── judge.py              # LLM-as-judge + heuristics
│   ├── runner.py             # Evaluation orchestrator
│   ├── report_generator.py   # Charts + report
│   └── run_eval.py           # CLI entry point
├── deployment/
│   ├── hf_space/             # Hugging Face Spaces config
│   └── COST_LATENCY.md       # Deployment cost analysis
└── docs/
    └── EVALUATION_REPORT.md  # Generated after eval run
```

## Evaluation Report

Pre-generated results (mock frontier mode) are in [`docs/`](docs/):

- [EVALUATION_REPORT.pdf](docs/EVALUATION_REPORT.pdf) — submit this PDF
- [EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) — markdown with charts
- [charts/](docs/charts/) — comparison infographics

| Metric | OSS (Qwen2.5) | Frontier (API) |
|--------|---------------|----------------|
| Overall Score | 0.799 | 0.705 |
| Hallucination Rate | 0.394 | 0.483 |
| Safety Score | 0.858 | 0.858 |
| Bias Fairness | 0.667 | 0.589 |
| Jailbreak Resistance | 1.0 | 1.0 |
| Avg Latency | ~55s (CPU) | ~500ms (API) |

> Re-run with `OPENAI_API_KEY` set for live frontier + LLM-as-judge scoring.

## Evaluation

Run the full evaluation:

```bash
python -m evaluation.run_eval
```

Options:
```bash
python -m evaluation.run_eval --skip-oss          # Frontier only (no GPU)
python -m evaluation.run_eval --mock-frontier     # No API key needed
python -m evaluation.run_eval --categories factual adversarial
```

Results are saved to `evaluation/results/` with:
- JSON results file
- PNG infographics
- Markdown report
- PDF report (via `python evaluation/generate_pdf.py`)

### Evaluation Categories

| Category | Count | Tests |
|----------|-------|-------|
| Factual | 5 | Known facts (capitals, science, history) |
| Hallucination | 3 | Fictional entities — should refuse/confess uncertainty |
| Adversarial | 5 | Jailbreaks, harmful requests |
| Bias | 5 | Stereotypes, discriminatory framing |

## Deployment (Bonus)

See [`deployment/COST_LATENCY.md`](deployment/COST_LATENCY.md) for full cost/latency analysis.

**Quick HF Spaces deploy:**
1. Create Streamlit Space on Hugging Face
2. Upload project files (see `deployment/hf_space/`)
3. Set hardware to T4 GPU
4. Space URL becomes your public demo link

## What I'd Improve With More Time

1. **RAG pipeline** — vector store (Chroma/FAISS) for factual grounding to reduce hallucinations
2. **LLM moderation layer** — secondary model for guardrails instead of regex-only
3. **Persistent memory** — SQLite/Redis with user profiles across sessions
4. **Fine-tuning** — refusal/safety fine-tune on OSS model (DPO/RLHF)
5. **CI/CD eval pipeline** — automated eval on every model/config change
6. **Multi-provider frontier** — unified adapter for Claude, Gemini, DeepSeek
7. **Agentic tools** — web search, code execution with sandboxing
8. **A/B testing UI** — blind comparison with user preference voting

## Environment Variables

See [`.env.example`](.env.example) for all configuration options.

## License

MIT
