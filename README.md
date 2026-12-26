# dream-mem

**SQL-first, prefix-cache-safe agent memory with offline dreaming and lazy-pull procedural recipes.**

`dream-mem` is a lightweight, zero-vector-DB Python SDK implementing the core ideas of **Databricks MemCurrent** (append-only episodic traces + hierarchical virtual-filesystem derived memory rooted at `memory.md` + offline dreaming), hardened with production patterns from agent engineering: **frozen KV-cache-safe Turn-1 menus**, **concise lazy-pull procedural recipes**, **prompt-injection scanning**, **secret redaction**, and **human-in-the-loop approval staging**.

- **Tiny dependency footprint:** only `pydantic` and `httpx` (storage uses Python's built-in `sqlite3` + `FTS5`).
- **No mandatory vector database:** deterministic SQL + `FTS5` + in-memory TTL cache behind a clean `StorageBackend` protocol.
- **Prefix-cache friendly:** your system prompt stays 100% byte-identical across users and sessions; dynamic memory enters Turn 1 as a fenced, session-frozen `<memory-context>` block.
- **MIT licensed** and easy to embed in any Python 3.11+ agent framework.

---

## Architecture

```mermaid
flowchart TB
    subgraph Runtime["Online Agent Runtime (Prefix-Cache Safe)"]
        SYS["Static System Prompt (Frozen / KV-Cached)"]
        T1["Turn-1 User Context (<memory-context>)\nmemory.md + 1-line AVAILABLE RECIPES"]
        TOOLS["On-Demand Tools\nfetch_memory · load_recipe · search_memory\nadd_memory · update_memory · delete_memory"]
        SCRUB["StreamingContextScrubber"]
    end

    subgraph Storage["StorageBackend Protocol (Built-in: SQLite + FTS5 + TTL Cache)"]
        EP[("Episodic Layer\nepisodes · episode_events · episodes_fts")]
        VFS[("Derived Virtual FS\nderived_files · file_revisions · derived_fts")]
        REC[("Procedural Recipes\nrecipes · recipes_fts (draft|verified|active|retired)")]
        GOV[("Governance\npending_mutations · dream_runs")]
    end

    subgraph Dream["Offline DreamEngine (6 Stages)"]
        S0["0: Deterministic Curator"] --> S1["1: Fact Extraction"]
        S1 --> S2["2: Verified Trace -> Concise Recipe"]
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

---

## Installation

```bash
pip install dream-mem
# or with uv:
uv add dream-mem
```

Python `>=3.11` with SQLite FTS5 enabled (included in standard Python builds).

---

## Quickstart (3-Line Session API)

```python
from dream_mem import DreamMem

# Reads DREAM_MEM_DB / OPENAI_API_KEY / DREAM_MEM_BASE_URL / DREAM_MEM_MODEL /
# DREAM_MEM_EMBED_MODEL / DREAM_MEM_AUTO_DREAM_EVERY from environment variables.
with DreamMem.from_env() as mem:
    with mem.session(user_id="alice") as s:
        # Byte-stable system prompt at index 0; frozen <memory-context> added once on Turn 1.
        messages = s.prepare_messages("You are a helpful assistant.", "Check invoice INV-1001.")
        # Call your LLM with tools=s.tool_schemas; dispatch tool calls via s.handle_tool_call().
        s.handle_tool_call("search_memory", {"query": "ISO dates", "after": "30d"})
        # Captured tool calls are logged automatically; mark high-trust outcomes verified=True.
        s.record_turn("Check invoice INV-1001.", "INV-1001 is PAID (2026-11-10).", verified=True)

    # Trigger dreaming manually (or automatically via DREAM_MEM_AUTO_DREAM_EVERY=20)
    report = mem.dream()
    for pending in mem.list_pending():
        mem.approve(pending.id)
```

For offline demos without an API key, run:

```bash
uv run python examples/01_quickstart.py
uv run python examples/02_agent_loop_prefix_cache.py
uv run python examples/03_recipe_verification.py
uv run python examples/04_session_and_autodream.py
```

---

## What's New in v0.2

- **Smarter Zero-LLM Retrieval:** Stopword filtering, `AND`-first with automatic `OR` fallback, ISO & relative time bounds (`after="7d"`, `before="2026-12-01"`), and ±window episodic context hydration (`context_window=1`, `read_episode_window()`).
- **Opt-In Hybrid Recall (`Embedder`):** Plug in any OpenAI-compatible `/embeddings` endpoint (`OpenAICompatEmbedder`) for Reciprocal Rank Fusion over `derived` and `episodic` memory. Semantic search is strictly **disabled** for procedural recipe routing so negative boundary rules stay exact.
- **Diff-Safe, Time-Anchored Dreaming:** Episodes carry UTC timestamps so relative dates resolve to explicit ISO dates; Stage 1 sees full active files (no 800-char truncation) and supports `append`, `patch`, and a shrink guard that stages large overwrites (`>50%` shrink) for approval.
- **Clustered & Live-Safe Recipe Evolution:** Stage 2 clusters verified trajectories by tool signature and refines already-`active` recipes in staging without demoting the live version until approved.
- **Resilient OpenAI-Compatible Clients:** Automatic one-time fallback if a local endpoint rejects `response_format={"type": "json_object"}` with HTTP 400/422.
- **3-Line DX:** `DreamMem.from_env()`, `MemorySession` / `AsyncMemorySession`, and background `AutoDreamer` (`auto_dream_every_n_episodes`).

---

## Why This Design?

| Dimension | Online Vector RAG | Push Router + Heavy JSON / Scripts | **`dream-mem` (SQL + Lazy-Pull)** |
| --- | --- | --- | --- |
| **Storage** | External Vector DB + embeddings | Vector DB or custom index | Single-file SQLite + FTS5 + TTL cache |
| **System Prompt Caching** | Broken if injected into system prompt | Often adds router LLM call per turn | 100% frozen system prompt; session-frozen user-turn block |
| **Procedural Selection** | Similarity conflates near-miss rules & exclusions | External router taxes abstentions; rigid scripts hijack near-misses | Compact 1-line `AVAILABLE RECIPES` menu with `NOT ...` guards + O(1) `load_recipe()` |
| **Recipe Payload** | Raw traces / fragmented chunks | Bloated JSON warnings distract the model | Concise 3–6 step prose + explicit negative guards (enforced by contract checks) |
| **Consolidation** | Live auto-upsert accumulates contradictions | Ad-hoc / manual | 6-stage offline `DreamEngine` mining **only** `verified` runs for recipes |
| **Safety & Governance** | Minimal write guards | Variable | Threat scanning, secret redaction, scope ACLs, approval staging, `<memory-context>` scrubbing |

Key empirical design choices baked into `dream-mem`:
1. **Lazy-Pull over Push Routing:** Exposing a compact menu in Turn 1 lets the agent select recipes with zero extra router calls and naturally skip out-of-scope or adversarial requests.
2. **Concise Prose over Verbose JSON or Rigid Scripts:** `RecipeManager` enforces character caps (`scope_line <= 180`, `prose_body <= 1400`), rejects raw JSON blobs, requires at least one `not_applicable_when` guard, and blocks high-overlap recipes (Jaccard `>= 0.70`).
3. **High-Trust Distillation Only:** Bare `status="success"` does not prove a run was right. Stage 2 dreaming only distills recipes from `trust_level="verified"` episodes (using `rejected`/error episodes as contrastive anti-patterns).
4. **Relational SQL Scales Naturally:** Curated procedural recipes grow with the number of distinct *workflows*, not the number of *users* or *questions*. An in-memory TTL cache keeps `load_recipe()` O(1).

---

## Security & Governance Built In

- **Strict Multi-Tenant ACLs:** Paths live under `/global/`, `/orgs/<id>/`, `/users/<id>/`, or `/agents/<id>/`. Traversal (`..`, `\`, illegal characters) is rejected, online writes cannot touch `/global/` or `/orgs/`, and spoofed tenant keys (`user_id`, `org_id`, etc.) are stripped from caller metadata.
- **Prompt-Injection & Exfiltration Scanning:** `ThreatScanner` uses bounded, chunked regexes (ReDoS-safe) with negated-forget handling so benign reminders pass while injection and credential-exfil attempts raise `ThreatBlockedError`.
- **Secret Redaction:** `SecretRedactor` masks vendor API keys, Bearer tokens, DSN passwords, PEM private keys, and sensitive dict keys before persisting episodes or sending data to an LLM.
- **Output Scrubbing:** `StreamingContextScrubber` strips block-shaped `<memory-context>` spans across arbitrary streaming chunk boundaries and fails closed on unterminated spans.
- **Approval Staging:** Unattended deletes, global/org updates, and recipe promotions stage in `pending_mutations` until approved via `mem.approve(mutation_id)` or rejected via `mem.reject(mutation_id)`.

---

## Development

```bash
uv sync
uv run pytest -v
uv run ruff check src tests examples
uv run mypy src
```

See [docs/architecture.md](docs/architecture.md) for schema details, the 6-stage dreaming pipeline, and instructions for implementing a custom `StorageBackend` (e.g., PostgreSQL).

## License

[MIT](LICENSE)
