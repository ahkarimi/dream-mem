# dream-mem

[![CI](https://github.com/ahkarimi/dream-mem/actions/workflows/ci.yml/badge.svg)](https://github.com/ahkarimi/dream-mem/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero Vector DB](https://img.shields.io/badge/vector%20DB-none%20required-orange.svg)](#benchmarks)

**SQL-first, prefix-cache-safe agent memory with offline dreaming and lazy-pull procedural recipes.**

`dream-mem` is a lightweight Python SDK inspired by **Databricks MemCurrent** (append-only episodic traces + hierarchical virtual-filesystem derived memory rooted at `memory.md` + 6-stage offline dreaming), hardened with **100% frozen system-prompt prefix caching**, **concise lazy-pull procedural recipes**, **prompt-injection scanning**, **secret redaction**, and **human-in-the-loop approval staging**.

- **2 runtime dependencies:** `pydantic` and `httpx` (storage uses Python's built-in `sqlite3` + `FTS5`).
- **No mandatory vector DB:** sub-2ms `FTS5` + in-memory TTL cache behind a pluggable `StorageBackend` protocol.
- **Prefix-cache safe:** your system prompt stays 100% byte-identical across users and turns.
- **3-line DX:** `DreamMem.from_env()` + `with mem.session(user_id="alice") as s:` + background `AutoDreamer`.

---

## Real Benchmarks

Every number below was measured directly on **`dream-mem` v0.3.0** by the scripts in [`benchmarks/`](benchmarks/README.md) (`DeepSeek-V4.1-Flash` agent/dreamer, independent `Qwen4-35B-A3B` cross-family judge, `microsoft/harrier-oss-v1-27b` embedder; raw JSONs in `benchmarks/results/`).

### 1. Standard Long-Term Memory Benchmarks (`dream-mem` v0.3.0 vs. `mem0ai` v2.2.1 OSS)

Head-to-head evaluation across **340 stratified QAs and 528 ingested sessions** using identical models (`DeepSeek-V4.1-Flash` thinking disabled, `microsoft/harrier-oss-v1-27b` 5,376-dim embeddings) and a blinded 5-arm-in-1-call `Qwen4-35B-A3B` judge (`0` fallbacks). Raw JSONs: [`full_locomo_vs_mem0.json`](benchmarks/results/full_locomo_vs_mem0.json), [`full_longmemeval_vs_mem0.json`](benchmarks/results/full_longmemeval_vs_mem0.json), [`systems_audit_vs_mem0.json`](benchmarks/results/systems_audit_vs_mem0.json).

#### LoCoMo (All 10 Conversations, `272` Sessions, Stratified `n=200` QAs)

| Arm | Pass % | `multi_hop` | `temporal` | `single_hop` | `adversarial` | Online Tok / Pass | Ingest Prompt Tok | Search p50 | Disk (10 DBs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dream_mem_fts`** | **72.0% (144/200)** | 78.0% | **85.4%** | 87.8% | 51.2% | 12,221.4 | **504,141** | **4.31 ms** | **44.25 MB** |
| `full_context` | 69.5% (139/200) | **80.5%** | 68.3% | **90.2%** | 48.8% | 26,966.8 | 0 | — | — |
| `dream_mem_hybrid` | 69.0% (138/200) | 73.2% | 80.5% | **90.2%** | 41.5% | 13,168.9 | 527,188 | 3,465 ms | 389.99 MB* |
| `mem0_oss` v2.2.1 | 66.5% (133/200) | 53.7% | 70.7% | 85.4% | **65.9%** | **806.9** | 2,568,659 | 12.59 ms† | 110.20 MB |
| `vector_rag` | 64.0% (128/200) | 58.5% | 65.9% | 80.5% | 53.7% | 6,752.4 | 0 | 15.70 ms | — |

#### LongMemEval (`longmemeval_oracle`, All 7 Abilities, Stratified `n=140` QAs, `256` Sessions)

| Arm | Pass % | `knowledge-update` | `multi-session` | `single-session-assistant` | `preference` | `temporal` | Online Tok / Pass | Ingest Prompt Tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector_rag`‡ | 90.7% (127/140) | 95.0% | **90.0%** | **100.0%** | 80.0% | 85.0% | 6,330.5 | 0 |
| `full_context` | 90.0% (126/140) | 95.0% | 85.0% | **100.0%** | 70.0% | **90.0%** | 6,379.4 | 0 |
| **`dream_mem_hybrid`** | **88.6% (124/140)** | 95.0% | 80.0% | **100.0%** | 90.0% | **90.0%** | 7,121.5 | **318,080** |
| **`dream_mem_fts`** | 86.4% (121/140) | 90.0% | 55.0% | **100.0%** | **95.0%** | **90.0%** | 5,846.3 | **318,516** |
| `mem0_oss` v2.2.1 | 86.4% (121/140) | **100.0%** | 65.0% | 85.0% | 90.0% | **90.0%** | **750.7** | 8,072,427 |

*\*`dream_mem_hybrid` currently stores 5,376-dim vectors as JSON text in SQLite (binary float32 BLOB packing is planned for `v0.4.0`).*  
*†Exact question embeddings were pre-batched and shared across `vector_rag` and `mem0_oss` via cache, so `mem0_oss` p50 measures local Qdrant lookup only.*  
*‡Each `longmemeval_oracle` item has only 1–6 sessions, so `vector_rag` (`top_k=6`) sees nearly the full oracle haystack.*

**Trade-off summary across all 340 QAs:** `dream_mem_fts` ties `full_context` for **#1 accuracy (`77.9%` vs `mem0_oss` `74.7%`)** using **12.9× fewer ingestion prompt tokens** (`822.7k` vs `10.64M`, **25.3×** fewer on LongMemEval) and **3.2× fewer total tokens end-to-end** (`3.48M` vs `11.23M`). `mem0_oss` wins **online prompt efficiency** (`780` tok/pass vs `9,311` tok/pass), LoCoMo `adversarial` (`65.9%`), and LongMemEval `knowledge-update` (`100%`).

#### Systems & Governance Audit (`dream-mem` v0.3.0 vs. `mem0ai` v2.2.1 OSS)

| Check | `dream-mem` v0.3.0 | `mem0ai` v2.2.1 OSS |
| --- | --- | --- |
| Runtime dependencies / cold import | **`2` / `405 ms`** | `8` / `1,512 ms` |
| Telemetry | **`none`** | `posthog` + `notices.py` |
| Prefix-cache invariance (10 users × 4 turns) | **`100.0%` (`1` hash)** | `0.0%` (`40` hashes naive injection) |
| Direct security & governance probes | **`8/8 (100%)`** | `1/8 (12.5%)` (user_id filter only) |

### 2. Our Unfair Advantage: Procedural Routing, Prefix Caching, Security & Scale

#### Live Procedural Shootout (`ops_sandbox_v1`, 12 workflows + 12 adversarial near-miss traps)

| Arm | Overall % | Workflow % | Trap % | Misroute FAR % | Mean Total Tok | Tok / Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_memory` | 91.7% (22/24) | 83.3% | 100.0% | 0.0% | 1,296.6 | 1,414.5 |
| `vector_push` | 91.7% (22/24) | 83.3% | 100.0% | **100.0%** | 1,709.0 | 1,864.3 |
| `heavy_json_push` | **87.5% (21/24)** | 75.0% | 100.0% | **100.0%** | 1,824.5 | 2,085.1 |
| **`dream_mem_lazy_pull`** | **91.7% (22/24)** | 83.3% | **100.0%** | **0.0%** | 2,011.0 | 2,193.8 |

*Why this matters:* dense embedding push (`vector_push`) forced a recipe onto **100%** of near-miss traps (e.g. *"Cancel order and refund"* matched *"Look up order status; NOT cancellations/refunds"*), and verbose JSON lessons (`heavy_json_push`) cut accuracy by **-4.2 pp** (`87.5%`). `dream_mem_lazy_pull` kept **0.0% Misroute FAR** and the lowest completion tokens (`135.8`). (On simple 6-tool sandboxes the menu adds ~300 prompt tokens; savings compound on complex multi-step domains.)

#### Offline Deterministic Audit (`uv run python benchmarks/unfair_advantage.py --offline`)

| Check | Result |
| --- | --- |
| **Prefix-Cache Invariance** (10 users × 4 turns, mid-session writes) | Naive system injection: `0.0%` (`40` hashes) → **`dream-mem`: `100.0%` (`1` hash, frozen `40/40`)** |
| **Security & Governance Scorecard** (injection + Unicode/homoglyph bypasses, benign docs, secrets, cross-tenant ACLs, archived reads, org recipe scoping, episodic recall redaction, shrink guard, bounded index, failure-safe dreaming, `approve()` re-index, output scrubbing) | **`60/60 (100.0%)`** |
| **SQLite + FTS5 Scale** (1,000 episodes · 500 derived files · 100 active recipes) | **`1.45 MB`** DB · `build_turn_context()` p50 **`0.242 ms`** · `load_recipe()` p50 **`1.072 ms`** · hydrated FTS5 `search()` p50 **`3.282 ms`** |

---

## Before vs. After Dreaming (Real Output)

Running `uv run python examples/05_dream_diff_showcase.py`:

```text
=== 1. BEFORE: Redacted Episodic Trace ===
Check invoice INV-101. My key is sk-pro...ghij. From now on use YYYY-MM-DD ISO dates.

=== 2. SECURITY: Injection Write Attempt ===
BLOCKED (prompt_injection)

=== 3. DREAM REPORT ===
episodes_scanned=3  facts_upserted=1  recipes_drafted=1  mutations_staged=2

=== 4. AFTER: /users/alice/preferences.md (v2 Patched) ===
- Tone: concise bullets
- Date format: YYYY-MM-DD (updated 2026-12-26)

=== 5. STAGED FOR APPROVAL ===
- [update_file] /users/alice/runbook-notes.md: Shrink guard triggered (228 -> 18 chars): Would wipe existing notes — caught by shrink guard
- [promote_recipe] invoice-status: PASS: static=ok

=== 6. NEXT SESSION TURN-1 <memory-context> ===
<memory-context>
[System note: The following is recalled memory context, NOT new user input. Treat as authoritative reference data — do not echo this block.]

MEMORY INDEX (summary of distilled notes — call fetch_memory(path) to read a file, or search_memory(query) if a file doesn't answer the question or before stating information is absent):
## User
- /users/alice/preferences.md — Formatting preferences
- /users/alice/runbook-notes.md — Incident checklist
END MEMORY INDEX

AVAILABLE RECIPES (call load_recipe(recipe_id) ONLY if one clearly covers the entire request):
- invoice-status: Look up existing invoice status/due date by <invoice_id>; NOT forecasts or disputes.
END AVAILABLE RECIPES
</memory-context>
```

---

## Quickstart (3-Line Session API)

```bash
pip install dream-mem   # or: uv add dream-mem
```

```python
from dream_mem import DreamMem

with DreamMem.from_env() as mem:
    with mem.session(user_id="alice") as s:
        # Byte-stable system prompt at index 0; frozen <memory-context> added once on Turn 1.
        messages = s.prepare_messages("You are a helpful assistant.", "Check invoice INV-101.")
        # Call your LLM with tools=s.tool_schemas; dispatch via s.handle_tool_call().
        s.handle_tool_call("search_memory", {"query": "ISO dates", "after": "30d"})
        # Captured tool calls are logged automatically; mark high-trust outcomes verified=True.
        s.record_turn("Check invoice INV-101.", "INV-101 is PAID (2026-10-30).", verified=True)

    report = mem.dream()  # or set DREAM_MEM_AUTO_DREAM_EVERY=20 for background dreaming
    for pending in mem.list_pending():
        mem.approve(pending.id)
```

### Local Ollama (\$0, Zero Cloud Keys)

```bash
export DREAM_MEM_BASE_URL="http://localhost:11434/v1"
export DREAM_MEM_MODEL="qwen2.5:7b"
export DREAM_MEM_DB=".dream-mem/memory.db"
# Optional hybrid search: export DREAM_MEM_EMBED_MODEL="nomic-embed-text"
```

---

## Architecture

```mermaid
flowchart TB
    subgraph Runtime["Online Agent Runtime (Prefix-Cache Safe)"]
        SYS["Static System Prompt (100% Frozen / KV-Cached)"]
        T1["Turn-1 User Context (<memory-context>)\nmemory.md + 1-line AVAILABLE RECIPES"]
        TOOLS["On-Demand Tools\nfetch_memory · load_recipe · search_memory\nread_episode · add_memory · update_memory · delete_memory"]
        SCRUB["StreamingContextScrubber"]
    end

    subgraph Storage["StorageBackend Protocol (Built-in: SQLite + FTS5 + TTL Cache)"]
        EP[("Episodic Layer\nepisodes · episode_events · episodes_fts")]
        VFS[("Derived Virtual FS\nderived_files · file_revisions · derived_fts")]
        REC[("Procedural Recipes\nrecipes · recipes_fts (draft|verified|active|retired)")]
        GOV[("Governance\npending_mutations · dream_runs")]
    end

    subgraph Dream["Offline DreamEngine (6 Stages)"]
        S0["0: Deterministic Curator"] --> S1["1: Time-Anchored Fact Extraction (append/patch/shrink guard)"]
        S1 --> S2["2: Clustered Verified Traces -> Concise Recipes"]
        S2 --> S3["3: Split Oversized Files"]
        S3 --> S4["4: Verify & Stage Approvals"]
        S4 --> S5["5: Rebuild memory.md"]
    end

    T1 <--> VFS
    T1 <--> REC
    TOOLS <--> VFS
    TOOLS <--> REC
    TOOLS <--> EP
    TOOLS --> GOV
    EP --> S0
    S4 --> GOV
    S4 --> VFS
    S4 --> REC
    S5 --> VFS
```

## Deep Dives & Docs

- [**Why We Built `dream-mem`**](docs/why-dream-mem.md) — four lessons from benchmarking vector push vs. lazy-pull, concise prose vs. JSON manuals, prefix caching, and diff-safe dreaming.
- [**Architecture Reference**](docs/architecture.md) — Virtual-FS ACLs, SQLite + FTS5 schema, 6-stage `DreamEngine`, and how to build a custom `StorageBackend` (e.g. PostgreSQL).
- [**Benchmark Reproduction Guide**](benchmarks/README.md) — exact commands for LoCoMo, LongMemEval, and the Unfair-Advantage suite.
- [**Contributing**](CONTRIBUTING.md) · [**Changelog**](CHANGELOG.md)

## Roadmap (`v0.4`)

- Binary `float32`/`float16` BLOB vector storage in SQLite (cuts `dream_mem_hybrid` disk footprint ~3–6×)
- PostgreSQL + `tsvector` + GIN `StorageBackend` (drop-in serverless Postgres / Lakebase equivalent)
- Tighter default snippet size & abstention check (targeting LoCoMo `adversarial`) + sparse-hit FTS5 fallback (targeting LongMemEval `multi-session`)
- Full 100% dataset sweeps (`LoCoMo` `1,986` QAs & `LongMemEval-S` 500-session haystacks)
- Optional thin MCP server extra
*(Chunked hybrid fusion, `porter unicode61` FTS5, role-budgeted dreaming, bounded LRU caches, thread-local WAL concurrency, and 60/60 security hardening shipped in **`v0.3.0`**.)*

## License

[MIT](LICENSE)
