# Changelog

All notable changes to `dream-mem` are documented in this file.

## [0.3.0] - 2026-12-29

### Added
- **Retrieval & Tools (`R1` + soft `P1`):** Upgraded SQLite FTS5 tables to `tokenize='porter unicode61'` (with automatic in-place rebuild for pre-v0.3 databases), added per-layer rank normalization with derived-file quota in `search(layer="all")` (fixes small-N BM25 burial), FTS5 `snippet()` body excerpts on derived hits, rich search hit metadata (`created_at`, `updated_at`, `episode_id`, `session_id`, `matched_seq`, `match_mode`, `matched_terms`, `missing_terms`), new `read_episode` tool, and soft partial-index guidance in `MEMORY INDEX`.
- **Opt-In Hybrid Search (`H1`):** Sliding overlapping 3-event timestamped episodic chunk embeddings, automatic embedding indexing of dreamed derived files and `approve()` updates, and weighted FTS-priority RRF (`fts_rrf_weight=1.0`, `semantic_rrf_weight=0.55`, `min_semantic_score=0.45`).
- **Role-Budgeted Dreaming (`D4`):** Preserves 100% of `user` turns verbatim while capping verbose `assistant` replies (`dream_max_assistant_chars=400`), splits long transcripts along event boundaries (`dream_chunk_chars=7500`), drains batches across pages, tracks per-episode Stage 1 failures so failed episodes stay undreamed for retry, and serializes `dream()` via an in-process mutex (0 duplicate extractions).
- **Security & Multi-Tenant Hardening (`S1` + `T1`):** NFKC + zero-width + Cyrillic/Greek confusables normalization in `ThreatScanner`, archived files hidden from `fetch()` unless `include_archived=True`, org-scoped Stage 2 recipe inference (no org→global leaks), `/tenants/<org>/users/<user>/` paths with `Scope.user_path()` and `SecurityConfig.strict_org_user_isolation`, context-scope threat redaction on episodic `search_memory`/`read_episode` outputs, and `menu_max_chars` bounding on `MEMORY INDEX`.
- **Memory Bounds (`M1`) & SQLite Concurrency (`C1`):** Bounded `OrderedDict` LRU caches (`cache_max_size=2048`, `frozen_sessions_max_size=512`, `-81.1%` retained memory on 10k-session churn) and thread-local read-only WAL connections (`4.8×` concurrent read throughput, `10.8×` lower p95 latency).
- **Expanded Benchmarks:** Security & governance audit expanded from 40 to **60 probes (60/60 passing)**.

### Fixed
- Stage 0 `maintenance.py` now preserves `updated_at` (`preserve_updated_at=True`) when marking files `stale`/`archived` so inactivity aging is no longer reset in wall-clock time, and invalidates index/recipe caches immediately.

### Changed (Security)
- `DreamMem.fetch()` / `VirtualFS.read()` now raises `FileNotFoundError` for `status="archived"` files by default; pass `include_archived=True` for audit reads.

## [0.2.0] - 2026-12-26

### Added
- **Upgraded FTS5 Retrieval:** Stopword filtering, `AND`-first with automatic `OR` fallback, `{title summary content}` scoping on `derived_fts` to eliminate path-prefix pollution, fixed-width UTC timestamps, `parse_time_bound()` (`after`/`before` ISO dates and relative durations like `30m`, `24h`, `7d`, `2w`), ±`context_window` episodic hydration, and ACL-checked `read_episode_window()`.
- **Opt-In Hybrid Recall:** `Embedder` protocol, pure-Python `cosine_similarity`, `OpenAICompatEmbedder`, SQLite `embeddings` table, and strictly tenant-filtered Reciprocal Rank Fusion (`k=60`) over `derived` and `episodic` memory (disabled for procedural recipe routing).
- **Diff-Safe, Time-Anchored Dreaming:** Episode UTC timestamps in prompts, full active file visibility (removed 800-char truncation), `append` and `patch` dreaming ops, and shrink guard staging `PendingMutation(action="update_file")` when an `upsert` shrinks a file by `>50%`.
- **Clustered & Live-Safe Recipes:** Stage 2 clusters verified episodes by tool signature and verifies refinements to already-`active` recipes in memory (`verify_candidate()` / `apply_and_activate()`), keeping the live recipe active until approved.
- **Resilient OpenAI-Compatible Clients:** Automatic one-time fallback when an endpoint rejects `response_format={"type": "json_object"}` (HTTP 400/422), plus `extra_body` and `min_request_interval_seconds` pacing on `LLMConfig` and `EmbeddingConfig`.
- **3-Line Developer Experience:** `DreamMem.from_env()`, `AsyncDreamMem.from_env()`, `MemorySession` / `AsyncMemorySession`, and serialized background `AutoDreamer`.
- **Benchmarks & OSS Launch Kit:** `benchmarks/` (`unfair_advantage.py`, `locomo.py`, `longmemeval.py`, `report.py`, `sandbox.py`), `examples/05_dream_diff_showcase.py`, `docs/why-dream-mem.md`, GitHub Actions CI & PyPI release workflows, `CONTRIBUTING.md`.

## [0.1.0] - 2026-12-19

### Added
- Initial Core Python SDK (`DreamMem`, `AsyncDreamMem`) with SQLite + FTS5 persistence behind `StorageBackend` protocol.
- Virtual filesystem with strict multi-tenant ACLs, tolerant typography-normalized `patch()`, immutable revisions/rollback, and deterministic `memory.md` index generation.
- Concise procedural recipes with static contract checks, Jaccard overlap gate, custom `RecipeVerifier` hooks, and Turn-1 lazy-pull menus.
- Six-stage offline `DreamEngine` with deterministic Stage 0 maintenance, prompt-injection `ThreatScanner`, `SecretRedactor`, `<memory-context>` fencing, and `StreamingContextScrubber`.
- OpenAI-compatible function-calling schemas and JSON `ToolDispatcher`.
