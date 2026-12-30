# dream-mem Benchmarks

All benchmark runners are self-contained and reproducible using any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, LiteLLM, etc.).

## 1. Zero-Cost Offline Suites (No API Key Required)

```bash
# Multi-user prefix-cache audit + 40-probe security/governance + 1k-episode SQLite scale bench
uv run python benchmarks/unfair_advantage.py --offline

# Pipeline smoke checks
uv run python benchmarks/locomo.py --smoke
uv run python benchmarks/longmemeval.py --smoke
```

## 2. Live LLM Benchmarks

Set your OpenAI-compatible endpoint credentials (or pass `--base-url` / `--api-key`):

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"   # or http://localhost:11434/v1 for Ollama
export OPENAI_API_KEY="sk-..."

# Procedural Lazy-Pull vs Vector-Push vs Heavy-JSON shootout (12 workflows + 12 traps)
uv run python benchmarks/unfair_advantage.py --live \
  --model gpt-4o-mini --embed-model text-embedding-3-small \
  --output benchmarks/results/unfair_advantage_live.json

# LoCoMo (auto-downloads locomo10.json to .cache/benchmarks/)
uv run python benchmarks/locomo.py --limit 25 \
  --model gpt-4o-mini --judge-model gpt-4o-mini --embed-model text-embedding-3-small \
  --output benchmarks/results/locomo_live.json

# LongMemEval (auto-downloads longmemeval_oracle.json to .cache/benchmarks/)
uv run python benchmarks/longmemeval.py --limit 18 \
  --model gpt-4o-mini --judge-model gpt-4o-mini --embed-model text-embedding-3-small \
  --output benchmarks/results/longmemeval_live.json

# Render Markdown tables from all saved JSON results
uv run python benchmarks/report.py
```

Add `--disable-thinking` for reasoning models or `--pace 2.1` for rate-limited servers.
