# dream-mem Architecture

This document details the internal design of `dream-mem`: virtual-filesystem namespaces, SQLite + FTS5 schema, the 6-stage offline dreaming pipeline, security boundaries, and how to plug in a custom `StorageBackend`.

## 1. Two-Tier Storage Model

`dream-mem` separates durable knowledge into two complementary layers plus a governed procedural recipe store:

1. **Episodic Memory (`episodes` + `episode_events`):**
   - Append-only event log inspired by event-sourced agent harnesses.
   - Each `EpisodeEvent` carries a monotonic `seq`, `role`, `event_type`, and `surface` flag separating model-visible messages from log-only tool telemetry.
   - Tracks `source` (`interactive`, `cron`, `subagent`, `api`), `parent_session_id` lineage, `status`, and explicit `trust_level` (`unverified`, `verified`, `rejected`).
   - FTS5 search (`episodes_fts`) enforces strict tenant isolation, deduplicates hits across `parent_session_id` lineages, and demotes `cron`/`subagent` scores (`0.25x`) so repetitive background jobs do not drown out interactive sessions.

2. **Derived Virtual Filesystem (`derived_files` + `file_revisions`):**
   - Hierarchical markdown documents addressed by canonical Unix-style paths:
     - `/global/<...>` — readable by all scopes; writable only with `elevated=True` or via approval.
     - `/orgs/<org_id>/<...>` — readable by matching `org_id`; writable only with `elevated=True` or via approval.
     - `/tenants/<org_id>/users/<user_id>/<...>` — org-scoped private user namespace (generated via `Scope.user_path()`; enforced exclusively when `SecurityConfig.strict_org_user_isolation=True`).
     - `/users/<user_id>/<...>` — private to `user_id` (single-org / personal mode).
     - `/agents/<agent_id>/<...>` — scoped to `agent_id`.
   - Every write atomically increments `version` and appends an immutable `FileRevision`, supporting `revisions()` and `rollback()`.
   - `patch()` supports exact single-span matching plus a typography- and whitespace-normalized fallback, rejecting ambiguous multi-occurrence edits.
   - Auto-generated `memory.md` maps omit volatile timestamps so Turn-1 context remains byte-stable across turns until memory actually changes.

3. **Procedural Recipes (`recipes`):**
   - Concise, parameterized workflows distilled offline from `verified` episodes.
   - Enforced contract (`RecipeManager.validate_static`):
     - Lowercase kebab-case `slug`.
     - `scope_line <= 180` chars (shown in the Turn-1 menu).
     - `prose_body <= 1400` chars (plain concise prose; raw JSON objects rejected).
     - At least one `not_applicable_when` negative guard.
     - Threat scan and secret redaction pass.
     - Token Jaccard overlap `< 0.70` against active recipes in the same scope to prevent near-duplicate ontology collisions.
   - Lifecycle: `draft -> verified -> active -> retired`.
   - Served via an in-memory `TTLCache` and O(1) `load_recipe(slug, scope)` lookup (never exposing `draft`, `retired`, or other organizations' recipes).

## 2. SQLite + FTS5 Schema Highlights

The default `SQLiteBackend` uses Python's standard-library `sqlite3` in WAL mode with `foreign_keys=ON`, `busy_timeout=5000`, thread-local read-only WAL connections for concurrent lock-free reads, and a writer `RLock` serializing mutations.

External-content FTS5 virtual tables (`episodes_fts`, `derived_fts`, `recipes_fts`) use the `porter unicode61` tokenizer (with automatic in-place rebuild for pre-v0.3 `unicode61` databases) and are kept synchronized via `AFTER INSERT`, `AFTER DELETE`, and `AFTER UPDATE` triggers.

User queries pass through `_build_fts_queries()`, which extracts Unicode `\w+` tokens, removes English stopwords (falling back to all tokens if every word is a stopword), deduplicates up to 16 terms, quotes each term, and runs an **`AND`-first pass** (1.25x score boost) with automatic **`OR` fallback** to fill remaining result slots without duplicating targets or session lineages. Derived hits include FTS5 `snippet()` body excerpts alongside summaries, and `layer="all"` normalizes scores per layer with a reserved derived-file quota (`ceil(limit/2)`) to prevent small-N BM25 burial.

Both `search_episodes_fts` and `search_files_fts` accept optional UTC time bounds (`after`, `before`) parsed by `parse_time_bound()` (ISO dates/datetimes or relative windows like `30m`, `24h`, `7d`, `2w`). Episodic hits hydrate ±`context_window` neighboring events (default `1`) and expose `created_at`, `episode_id`, `session_id`, `matched_seq`, `match_mode`, `matched_terms`, and `missing_terms` through `search_memory` (paired with the `read_episode` tool for expanded verification).

An optional `embeddings` table stores opt-in vectors for `derived` files (including dreamed writes and `approve()` updates) and sliding overlapping 3-event timestamped `episodic` chunks. When an `Embedder` is configured, `DreamMem.search()` fuses lexical FTS5 results with strictly tenant-filtered cosine matches (`min_semantic_score=0.45`) via **weighted FTS-priority Reciprocal Rank Fusion** (`fts_rrf_weight=1.0`, `semantic_rrf_weight=0.55`, `k=60`). Recipe lookup and routing never use vector similarity.

## 3. Six-Stage Offline Dreaming Pipeline (`DreamEngine`)

Calling `mem.dream(scope=..., dry_run=...)` (or configuring `auto_dream_every_n_episodes > 0` for the serialized background `AutoDreamer`) runs six ordered stages:

| Stage | LLM Required? | Responsibility |
| --- | --- | --- |
| **0. Deterministic Curator** | No | Marks inactive non-pinned files `stale` (`> stale_after_days`), archives long-inactive stale files and retires unused recipes (`> archive_after_days`) while preserving `updated_at` and invalidating caches, and flags active files exceeding `max_file_chars`. |
| **1. Fact Extraction** | Yes | Role-budgeted chunking preserves 100% of `user` turns verbatim while capping verbose `assistant` replies (`dream_max_assistant_chars=400`), drains undreamed pages safely, passes UTC timestamps and full active files up to `max_file_chars`, redacts secrets, and applies `append`, `patch`, or `upsert` operations. Failed episodes remain undreamed for retry. |
| **2. Recipe Distillation** | Yes | Selects **only** `trust_level="verified"` episodes, clusters them by `(org_id, tool_signature)` so org-private traces never leak to global recipes, and attaches matching `rejected`/error episodes as contrastive anti-patterns. Refinements to already-`active` recipes are verified in memory and staged without demoting the live row. |
| **3. Oversized File Splitting** | Yes | Splits flagged oversized files into 2–4 concise child files under the **exact same parent prefix**. Archives or stages the original file per governance policy. |
| **4. Governance Accounting** | No | Tallies staged mutations and verification outcomes on `DreamReport`. |
| **5. Index Rebuild & Checkpoint** | No | Rebuilds deterministic `memory.md` index files for touched scopes, marks scanned episodes `dreamed_at`, invalidates TTL caches, and persists `DreamReport` in `dream_runs`. |

When `llm=None`, `dream()` safely runs Stage 0 maintenance and Stage 5 index regeneration while leaving undreamed episodes untouched for the next LLM-enabled run. When `dry_run=True`, zero mutations are committed.

## 4. Ergonomic Sessions (`MemorySession` / `AsyncMemorySession`)

`with mem.session(user_id="alice") as s:` automates the repetitive integration glue:
- Generates/holds a session ID and freezes Turn-1 `<memory-context>` until context exit.
- `s.prepare_messages(system_prompt, user_message, history=...)` keeps `system_prompt` byte-identical at index 0 and injects `<memory-context>` once on the first user turn (never duplicating it on follow-ups).
- `s.handle_tool_call(name, args)` dispatches safely and records tool invocations for automatic capture by `s.record_turn(...)`.

## 4. Prefix-Cache Invariance & Context Fencing

1. The application's **system prompt is never modified** by `dream-mem`.
2. `build_turn_context(scope, session_id=..., freeze=True)` renders `memory.md` + `AVAILABLE RECIPES` inside a `<memory-context>...</memory-context>` block for the **Turn-1 user message** and freezes it per session.
3. Mid-session `add_memory` / `update_memory` calls persist immediately to SQLite and invalidate cache entries for *new* sessions without altering the active session's frozen prefix.
4. `StreamingContextScrubber` strips block-shaped `<memory-context>` spans across streaming token deltas while preserving inline prose mentions, failing closed on unterminated spans at `flush()`.

## 5. Implementing a Custom `StorageBackend`

To back `dream-mem` with PostgreSQL, SQL Server, or another transactional store:

1. Implement the `StorageBackend` protocol defined in `dream_mem.storage.base` (episodic CRUD + search, derived file CRUD + revisions + search, recipe CRUD + search, pending mutations + dream run audit, and `close()`).
2. For PostgreSQL, map FTS5 virtual tables to `tsvector` + GIN indexes (`ts_rank_cd`) and preserve the tenant isolation predicates, lineage deduplication, and `cron`/`subagent` score demotion.
3. Pass your instance directly: `DreamMem(config, backend=PostgresBackend(dsn))`.
