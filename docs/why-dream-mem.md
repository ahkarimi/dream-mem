# Why We Built `dream-mem`: Four Lessons from Testing Agent Memory Architectures

Most agent memory libraries start with the same instinct: embed every conversation turn into a vector database, run top-k similarity search on every message, and inject the retrieved snippets into the prompt.

That works for casual chat recall — and quietly breaks in production multi-user agents.

When building **`dream-mem`** (an open-source, SQL-first implementation of the *episodic + virtual-filesystem derived memory + offline dreaming* architecture), we benchmarked multiple memory representations and routing strategies. Four counter-intuitive lessons shaped every line of the SDK.

---

## Lesson 1: Vector Similarity Cannot Enforce Negative Boundaries

Suppose you have a curated workflow:

> *"Look up trailing metrics for an individual entity; **NOT** future forecasts or refunds."*

Now a user asks: *"Predict what next quarter's metric will be and tell me if I should buy."*

To a dense embedding model and a neural reranker, both texts share nearly identical vocabulary, entities, and topic. Even aggressive similarity cutoffs trigger **massive false-alarm rates** because vector distance measures *topical proximity*, not *rule applicability*.

**What we do instead (`Lazy-Pull`):**
- Never hire a separate vector/LLM router to force a procedure onto the agent.
- Inject a tiny, deterministic 1-line `AVAILABLE RECIPES` menu into Turn 1 — each line naming its scope and explicit `NOT ...` exclusions.
- Let the agent call `load_recipe(recipe_id)` (an O(1) dictionary/TTL-cache lookup) **only** when one recipe covers the entire request.
- Even when no recipe is pulled, seeing the capability map helps the agent recognize out-of-scope requests sooner and avoid aimless tool thrashing.

---

## Lesson 2: Concise Prose Beats Both Bloated JSON Manuals and Rigid Pre-Execution Scripts

When comparing how to hand a learned workflow to a live agent, three formats stand out:

1. **Raw episodic traces / atomic fragments:** Stale IDs and one-off filters leak from past sessions, driving up tool/SQL errors.
2. **Rigid pre-execution scripts:** Cutting Turn 0–1 saves tokens on spotless textbook queries, but falls back frequently on messy real phrasing — and actively hijacks the agent when a near-miss query passes a basic entity check.
3. **Bloated JSON lesson manuals:** Long lists of defensive warnings make agents paranoid, triggering redundant double-check tool calls that burn extra tokens while lowering accuracy.

**The winner: Concise 3–6 step prose + explicit negative guards.**
`dream-mem`'s `RecipeManager` enforces this directly in code:
- `scope_line <= 180` chars
- `prose_body <= 1400` chars (plain prose; raw JSON objects rejected)
- Mandatory `not_applicable_when` guard (`>= 1` entry)
- Token Jaccard overlap `< 0.70` against active recipes to prevent near-duplicate collisions

---

## Lesson 3: Never Mutate the System Prompt for Memory

In a multi-user service, injecting retrieved memory or user preferences directly into `messages[0]` (the system prompt) has two quiet costs:
- **Zero cross-user KV prefix caching** (every user produces a unique system prompt hash).
- **Mid-session cache thrashing** whenever a memory write occurs.

In `dream-mem`, the static system prompt stays **100% byte-identical** across all users and turns (`distinct_system_hashes = 1` in our 10-user × 4-turn audit). Dynamic `memory.md` maps and `AVAILABLE RECIPES` menus enter Turn 1 inside a fenced, **session-frozen** `<memory-context>` block, paired with a stateful `StreamingContextScrubber` so accidental echoes never leak to users.

---

## Lesson 4: Offline Dreaming Needs Diff-Safe Edits and Governance

Two common failure modes break naive "background consolidation" jobs:
1. **Silent fact erasure:** Truncating an existing note before asking an LLM to rewrite it causes older facts at the bottom to vanish on the next `upsert`.
2. **Poisoning shared recipes from lucky runs:** A run returning `status="success"` can still use the wrong metric, wrong entity, or fragile workaround.

`dream-mem`'s 6-stage `DreamEngine` prevents both:
- Stage 1 passes full active files (up to `max_file_chars`), anchors relative dates to each episode's UTC timestamp, prefers **`append`** and targeted **`patch`** operations, and runs a **shrink guard** that stages overwrites shrinking a file by `>50%`.
- Stage 2 mines recipes **exclusively** from `trust_level="verified"` episodes (using `rejected`/error episodes as contrastive anti-patterns), clusters them by tool signature, verifies refinements to already-`active` recipes in memory without demoting the live version, and stages promotions in `pending_mutations`.
- Everything passes secret redaction, prompt-injection scanning, and strict multi-tenant ACL checks.

---

## Keeping Optional Embeddings Where They Actually Help

Vector similarity is **bad** at enforcing negative applicability rules for procedural recipes, but **great** at bridging synonym paraphrases in personal notes and episodic chat history (*"Postgres slowness"* ↔ *"database latency"*).

That is why `dream-mem` defaults to **zero-dependency SQLite + FTS5** (`AND`-first with stopwords, `OR` fallback, ISO/relative time bounds, ±window hydration) and offers an **opt-in** `Embedder` fused via Reciprocal Rank Fusion strictly for `derived` and `episodic` search — never for recipe routing.

---

Try the offline showcase and benchmarks yourself:

```bash
uv run python examples/05_dream_diff_showcase.py
uv run python benchmarks/unfair_advantage.py --offline
```
