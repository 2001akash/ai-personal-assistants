# Submission Checklist — Ollive AI Assignment

## Deliverables

| Item | Location |
|------|----------|
| **Source code** | This repository (`C:\Users\hp\ai-personal-assistants`) |
| **README** | [README.md](README.md) |
| **Evaluation report (PDF)** | [docs/EVALUATION_REPORT.pdf](docs/EVALUATION_REPORT.pdf) |
| **Evaluation report (Markdown)** | [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) |
| **Cost + latency table** | [deployment/COST_LATENCY.md](deployment/COST_LATENCY.md) |
| **HF Spaces deploy** | [deployment/hf_space/](deployment/hf_space/) |

## Email Submission

Send to: **work@ollive.ai**

- GitHub repo URL (after you push)
- `docs/EVALUATION_REPORT.pdf`
- Demo link (optional — Hugging Face Space URL after deploy)

## Quick Commands

```bash
cd ai-personal-assistants
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # add OPENAI_API_KEY

streamlit run app.py
python -m evaluation.run_eval
python evaluation/generate_pdf.py
```

## Push to GitHub

```bash
cd C:\Users\hp\ai-personal-assistants
git init
git add .
git commit -m "Add dual AI personal assistants with evaluation framework"
git remote add origin https://github.com/YOUR_USERNAME/ai-personal-assistants.git
git push -u origin main
```

## Deploy OSS to Hugging Face Spaces

1. Create Space → Streamlit → upload `deployment/hf_space/` + shared modules
2. Set GPU: T4 small
3. Copy `assistants/`, `config.py`, `memory/`, `guardrails/`, `tools/`, `observability/`

## Bonus Features Included

- [x] Public deployment config (HF Spaces)
- [x] Cost + latency table
- [x] Observability (JSONL logs + metrics)
- [x] Evals (18 prompts, LLM-as-judge, infographics)
- [x] Guardrails (input/output safety)
- [x] Memory (rolling window) + tool use
