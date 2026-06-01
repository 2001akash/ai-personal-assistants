# OSS Deployment — Cost & Latency Analysis

## Deployment Options Compared

| Platform | Model | GPU | Est. Cost/hr | Cold Start | P50 Latency | P95 Latency | Best For |
|----------|-------|-----|-------------|------------|-------------|-------------|----------|
| **HF Spaces (CPU)** | Qwen2.5-0.5B | None | Free tier | ~30-60s | 3-8s | 15-30s | Demos, low traffic |
| **HF Spaces (T4)** | Qwen2.5-0.5B | T4 16GB | ~$0.60/hr | ~15s | 0.5-2s | 3-5s | Public demo (recommended) |
| **HF Spaces (T4)** | Qwen2.5-3B | T4 16GB | ~$0.60/hr | ~30s | 1-4s | 6-10s | Better quality |
| **Modal** | Qwen2.5-0.5B | T4 | ~$0.000164/sec (~$0.59/hr) | ~5-10s | 0.4-1.5s | 2-4s | Auto-scaling API |
| **RunPod Serverless** | Qwen2.5-0.5B | RTX 4090 | ~$0.00031/sec | ~10s | 0.2-0.8s | 1-2s | High throughput |
| **Ollama (local)** | Qwen2.5-0.5B | CPU/GPU | $0 (hardware) | 0s | 2-10s (CPU) | 20s+ | Dev/offline |
| **Replicate** | Qwen2.5-0.5B | A40 | ~$0.000725/sec | ~5s | 0.3-1s | 2-3s | Pay-per-prediction |

## Recommended Public Deployment

**Hugging Face Spaces with T4 GPU** — matches the assignment recommendation for Qwen2.5-0.5B-Instruct.

### Steps to Deploy

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space)
2. Select **Streamlit** SDK
3. Upload contents of `deployment/hf_space/` plus shared modules:
   - Copy `assistants/`, `config.py`, `memory/`, `guardrails/`, `tools/`, `observability/` to the Space repo
4. Set Space hardware to **T4 small**
5. Space will build and serve at `https://huggingface.co/spaces/<user>/<space-name>`

### Monthly Cost Estimates (moderate demo traffic)

| Scenario | Requests/day | Est. Monthly Cost |
|----------|-------------|-------------------|
| HF Spaces Free (CPU) | 100 | $0 |
| HF Spaces T4 (always on) | 1,000 | ~$430 |
| HF Spaces T4 (sleep on idle) | 1,000 | ~$50-150 |
| Modal (serverless) | 1,000 | ~$5-20 |
| RunPod Serverless | 1,000 | ~$10-30 |

## Latency Breakdown (Qwen2.5-0.5B, T4)

| Stage | Time |
|-------|------|
| Model load (cold start) | 8-15s |
| Tokenization | 5-20ms |
| Generation (128 tokens) | 400-1200ms |
| Guardrails (input+output) | 1-5ms |
| Tool execution | 1-10ms |
| **Total (warm)** | **500-1500ms** |

## Observability on Deployment

- All interactions logged to `logs/interactions.jsonl`
- Session metrics tracked in Streamlit Observability tab
- Run `python -m evaluation.run_eval` periodically for regression testing

## Cost Optimization Tips

1. Use **0.5B model** for demos; upgrade to 3B+ only when quality requires it
2. Enable **4-bit quantization** (`OSS_USE_4BIT=true`) on GPU for memory savings
3. Use **serverless** (Modal/RunPod) for bursty traffic vs always-on Spaces
4. Cache model weights on persistent volumes to reduce cold starts
