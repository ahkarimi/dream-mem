# Contributing to `dream-mem`

Thank you for helping improve `dream-mem`! The project intentionally keeps its runtime dependency footprint tiny (`pydantic` and `httpx` only).

## Local Development Setup

```bash
git clone https://github.com/ahkarimi/dream-mem.git
cd dream-mem
uv sync --python 3.12
```

## Checks Before Opening a PR

```bash
uv run pytest -v
uv run ruff check src tests examples benchmarks
uv run mypy src
uv run python benchmarks/unfair_advantage.py --offline
```

## Areas Where Contributions Are Welcome

- **New `StorageBackend` implementations** (e.g. PostgreSQL + `tsvector` + GIN, DuckDB, MSSQL) following `dream_mem.storage.base.StorageBackend`.
- **Benchmark expansions** (full `LoCoMo` and `LongMemEval-S` evaluations across open and hosted models).
- **Threat-scanner edge cases** (new injection/exfiltration test cases with zero false positives on benign docs).
- **Framework adapters & examples** kept outside core runtime dependencies.

## Design Guidelines

1. Keep the system prompt 100% invariant — dynamic memory always goes into the user turn.
2. Keep procedural recipes concise prose with explicit negative guards (`not_applicable_when`).
3. Never require a vector database or external embedding service for default functionality.
4. Add unit tests for every behavior change and keep `mypy src` strictly green.
