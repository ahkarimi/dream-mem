"""Phase A accuracy tests: FTS5 AND-first, time bounds, hydration, hybrid search, dreaming."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from conftest import MockLLMClient

from dream_mem import (
    DreamingConfig,
    DreamMem,
    DreamMemConfig,
    EmbeddingConfig,
    Episode,
    EpisodeEvent,
    LLMConfig,
    LLMMessage,
    OpenAICompatEmbedder,
    OpenAICompatLLM,
    Recipe,
    Scope,
    ScopeViolationError,
    StorageConfig,
    parse_time_bound,
)


class _SemanticStubEmbedder:
    """Maps synonym concepts to identical axes with zero shared lexical words."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out: list[list[float]] = []
        for text in texts:
            low = text.lower()
            db_perf = (
                1.0
                if any(k in low for k in ("postgres", "slowness", "database", "latency"))
                else 0.0
            )
            billing = 1.0 if any(k in low for k in ("invoice", "billing", "refund")) else 0.0
            out.append([db_perf, billing, 0.05])
        return out

    def close(self) -> None:
        return None


def test_fts5_stopwords_and_first_or_fallback(mem: DreamMem) -> None:
    alice = Scope(user_id="alice", session_id="s1")
    mem.add("/users/alice/both.md", "Alice tuned Postgres vacuum settings.", alice, summary="DB")
    mem.add("/users/alice/only_one.md", "Postgres backup schedule.", alice, summary="Backup")
    mem.add("/users/alice/noise.md", "What did she say about nothing?", alice, summary="Noise")

    # Stopwords ("what", "did", "say", "about") must not drag noise.md into results.
    hits = mem.search("what did Alice say about Postgres?", alice, layer="derived", limit=5)
    assert [h.target for h in hits] == ["/users/alice/both.md", "/users/alice/only_one.md"]
    assert hits[0].score > hits[1].score


def test_temporal_filters_on_derived_and_episodic_search(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    old_dt = now - timedelta(days=20)
    recent_dt = now - timedelta(days=2)

    assert parse_time_bound("2026-12-01") == datetime(2026, 12, 1, tzinfo=UTC)
    parsed_rel = parse_time_bound("7d", now=now)
    assert parsed_rel == now - timedelta(days=7)
    with pytest.raises(ValueError):
        parse_time_bound("next-tuesday-ish")

    cfg = DreamMemConfig(storage=StorageConfig(db_path=tmp_path / "time.db"))
    with DreamMem(cfg) as mem:
        alice = Scope(user_id="alice", session_id="s1")
        mem.log_episode(
            Episode(
                scope=alice,
                created_at=old_dt,
                events=[EpisodeEvent(seq=1, role="user", content="deployment rollback note")],
            )
        )
        mem.log_episode(
            Episode(
                scope=alice,
                created_at=recent_dt,
                events=[EpisodeEvent(seq=1, role="user", content="deployment rollback update")],
            )
        )
        mem.add("/users/alice/old.md", "deployment rollback legacy", alice, summary="Old")
        mem.add("/users/alice/new.md", "deployment rollback modern", alice, summary="New")
        mem.backend._conn.execute(  # type: ignore[attr-defined]
            "UPDATE derived_files SET updated_at = ? WHERE path = ?",
            (old_dt.isoformat(timespec="microseconds"), "/users/alice/old.md"),
        )
        mem.backend._conn.commit()  # type: ignore[attr-defined]

        recent_ep = mem.search("deployment rollback", alice, layer="episodic", after="7d")
        assert len(recent_ep) == 1
        assert "update" in recent_ep[0].snippet

        older_ep = mem.search(
            "deployment rollback",
            alice,
            layer="episodic",
            before=(now - timedelta(days=7)).isoformat(),
        )
        assert len(older_ep) == 1
        assert "note" in older_ep[0].snippet

        recent_files = mem.search("deployment rollback", alice, layer="derived", after="7d")
        assert [h.target for h in recent_files] == ["/users/alice/new.md"]


def test_episodic_window_hydration_and_acl(mem: DreamMem) -> None:
    alice = Scope(org_id="acme", user_id="alice", session_id="s1")
    bob = Scope(org_id="acme", user_id="bob", session_id="s2")
    ep = mem.log_episode(
        Episode(
            scope=alice,
            events=[
                EpisodeEvent(seq=1, role="user", content="Why did checkout fail?"),
                EpisodeEvent(seq=2, role="assistant", content="Redis timeout error 504."),
                EpisodeEvent(seq=3, role="user", content="Should we increase timeout?"),
            ],
        )
    )

    hydrated = mem.search("Redis timeout", alice, layer="episodic", context_window=1)
    assert len(hydrated) == 1
    assert "Why did checkout fail?" in hydrated[0].snippet
    assert "Redis timeout error 504." in hydrated[0].snippet
    assert "Should we increase timeout?" in hydrated[0].snippet
    assert hydrated[0].metadata["window_seqs"] == [1, 2, 3]

    unhydrated = mem.search("Redis timeout", alice, layer="episodic", context_window=0)
    assert "Why did checkout fail?" not in unhydrated[0].snippet
    assert "Redis timeout error 504." in unhydrated[0].snippet

    window = mem.read_episode_window(ep.id, scope=alice, around_seq=2, window=1)
    assert [ev.seq for ev in window] == [1, 2, 3]
    with pytest.raises(ScopeViolationError):
        mem.read_episode_window(ep.id, scope=bob, around_seq=2, window=1)


def test_opt_in_hybrid_embedder_respects_acl_and_skips_recipes(tmp_path: Path) -> None:
    embedder = _SemanticStubEmbedder()
    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "hybrid.db"),
        embedder=EmbeddingConfig(min_semantic_score=0.5),
    )
    with DreamMem(cfg, embedder=embedder) as mem:
        alice = Scope(org_id="acme", user_id="alice", session_id="s1")
        bob = Scope(org_id="acme", user_id="bob", session_id="s2")

        # Zero shared lexical tokens with "Postgres slowness".
        mem.add("/users/alice/perf.md", "database latency tuning", alice, summary="Perf notes")
        mem.add("/users/bob/secret.md", "database latency secret", bob, summary="Bob private")
        mem.log_turn(alice, "Any issues?", "Observed database latency spike.")

        hits = mem.search("Postgres slowness", alice, layer="all", limit=5)
        targets = [h.target for h in hits]
        assert "/users/alice/perf.md" in targets
        assert "/users/bob/secret.md" not in targets
        assert any(h.layer == "episodic" for h in hits)

        # Recipe layer must NEVER call the embedder.
        mem.propose_recipe(
            Recipe(
                slug="latency-check",
                scope_line="Inspect database latency metrics; NOT billing.",
                prose_body="1. Run get_metrics().",
                not_applicable_when=["Billing"],
            )
        )
        mem.activate_recipe("latency-check")
        calls_before = len(embedder.calls)
        recipe_hits = mem.search("Postgres slowness", alice, layer="recipe")
        assert len(embedder.calls) == calls_before
        assert recipe_hits == []


def test_openai_compat_llm_json_mode_fallback_and_embedder() -> None:
    seen_payloads: list[dict[str, object]] = []

    def llm_handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "response_format" in body:
            return httpx.Response(400, text="response_format not supported")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"operations": []}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    with OpenAICompatLLM(
        LLMConfig(base_url="http://local/v1", model="m", max_retries=1),
        transport=httpx.MockTransport(llm_handler),
    ) as llm:
        r1 = llm.complete([LLMMessage(role="user", content="hi")], json_mode=True)
        r2 = llm.complete([LLMMessage(role="user", content="hi2")], json_mode=True)
        assert r1.content == '{"operations": []}'
        assert r2.content == '{"operations": []}'
    # First call tried json_object, retried without it, and third call skipped it directly!
    assert "response_format" in seen_payloads[0]
    assert "response_format" not in seen_payloads[1]
    assert "response_format" not in seen_payloads[2]

    def emb_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    with OpenAICompatEmbedder(
        EmbeddingConfig(base_url="http://local/v1", model="e"),
        transport=httpx.MockTransport(emb_handler),
    ) as emb:
        vecs = emb.embed(["first", "second"])
    assert vecs == [[1.0, 0.0], [0.0, 1.0]]


def test_dreaming_timestamps_full_context_append_patch_and_shrink_guard(tmp_path: Path) -> None:
    captured_user_prompt: list[str] = []
    long_tail_marker = "TAIL_MARKER_AFTER_800_CHARS"
    existing_long = ("- Existing durable rule.\n" * 40) + f"- {long_tail_marker}\n"
    assert len(existing_long) > 800

    def handler(messages: list[LLMMessage], _json_mode: bool) -> dict[str, object]:
        captured_user_prompt.append(messages[1].content)
        return {
            "operations": [
                {
                    "action": "append",
                    "path": "/users/alice/prefs.md",
                    "content": "- Added ISO date rule (2026-12-20).",
                    "reason": "new preference",
                },
                {
                    "action": "patch",
                    "path": "/users/alice/role.md",
                    "old_text": "Role: junior engineer",
                    "new_text": "Role: senior engineer (since 2026-12-20)",
                    "reason": "promotion",
                },
                {
                    "action": "upsert",
                    "path": "/users/alice/big.md",
                    "content": "Tiny overwrite.",
                    "reason": "accidentally dropped old lines",
                },
            ]
        }

    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "diff_safe.db"),
        dreaming=DreamingConfig(
            max_file_chars=4000,
            shrink_guard_ratio=0.5,
            shrink_guard_min_chars=200,
            require_approval_for_deletes=True,
        ),
    )
    with DreamMem(cfg, llm=MockLLMClient(handler)) as mem:
        alice = Scope(user_id="alice", session_id="s1")
        mem.add("/users/alice/prefs.md", "- Prefers dark mode.", alice, summary="Prefs")
        mem.add("/users/alice/role.md", "Role: junior engineer", alice, summary="Role")
        mem.add("/users/alice/big.md", existing_long, alice, summary="Big file")

        mem.log_episode(
            Episode(
                scope=alice,
                created_at=datetime(2026, 12, 20, 9, 30, tzinfo=UTC),
                events=[EpisodeEvent(seq=1, role="user", content="Today I got promoted.")],
            )
        )

        report = mem.dream()
        assert "timestamp=2026-12-20 09:30 UTC" in captured_user_prompt[0]
        assert long_tail_marker in captured_user_prompt[0]

        # Append kept original line.
        prefs = mem.fetch("/users/alice/prefs.md", alice).content
        assert "Prefers dark mode." in prefs
        assert "Added ISO date rule" in prefs

        # Patch updated single line cleanly.
        assert "senior engineer" in mem.fetch("/users/alice/role.md", alice).content

        # Shrink guard staged update_file instead of clobbering big.md!
        assert long_tail_marker in mem.fetch("/users/alice/big.md", alice).content
        pending = mem.list_pending(action="update_file")
        assert len(pending) == 1
        assert report.mutations_staged == 1
        mem.approve(pending[0].id)
        assert mem.fetch("/users/alice/big.md", alice).content == "Tiny overwrite."


def test_stage2_tool_clustering_and_live_safe_active_recipe_refinement(tmp_path: Path) -> None:
    seen_clusters: list[str] = []

    def handler(messages: list[LLMMessage], _json_mode: bool) -> dict[str, object]:
        if "procedural memory distiller" not in messages[0].content:
            return {"operations": []}
        seen_clusters.append(messages[1].content)
        if "TOOL SIGNATURE CLUSTER: lookup_order" in messages[1].content:
            return {
                "recipes": [
                    {
                        "slug": "order-status",
                        "scope_line": (
                            "Check order status by <order_id>; NOT cancellations/refunds."
                        ),
                        "prose_body": (
                            "1. Call lookup_order(id=<order_id>).\n"
                            "2. Return status and tracking number."
                        ),
                        "required_tools": ["lookup_order"],
                        "applicable_when": ["Existing order status"],
                        "not_applicable_when": ["Order cancellations", "Refund requests"],
                    }
                ]
            }
        return {"recipes": []}

    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "cluster.db"),
        dreaming=DreamingConfig(min_episodes_for_recipe=2, auto_approve_verified_recipes=False),
    )
    with DreamMem(cfg, llm=MockLLMClient(handler)) as mem:
        alice = Scope(user_id="alice", session_id="s1")
        # Pre-seed an ACTIVE recipe with slug "order-status".
        mem.propose_recipe(
            Recipe(
                slug="order-status",
                scope_line="Check order status by <order_id>; NOT cancellations.",
                prose_body="1. Call lookup_order(id=<order_id>).\n2. Return status.",
                required_tools=["lookup_order"],
                applicable_when=["Existing order status"],
                not_applicable_when=["Order cancellations"],
            )
        )
        mem.activate_recipe("order-status")

        # Log 2 verified episodes for cluster (lookup_order) + 2 for (get_weather).
        for oid in ("O-1", "O-2"):
            mem.log_turn(
                alice,
                f"Status {oid}",
                "Shipped",
                tool_calls=[{"name": "lookup_order", "args": {"id": oid}, "result": "shipped"}],
                verified=True,
            )
        for city in ("NYC", "LA"):
            mem.log_turn(
                alice,
                f"Weather {city}",
                "Sunny",
                tool_calls=[{"name": "get_weather", "args": {"city": city}, "result": "sunny"}],
                verified=True,
            )

        report = mem.dream()
        assert len(seen_clusters) == 2
        assert any("TOOL SIGNATURE CLUSTER: lookup_order" in c for c in seen_clusters)
        assert any("TOOL SIGNATURE CLUSTER: get_weather" in c for c in seen_clusters)
        assert report.recipes_drafted == 1
        assert report.recipes_verified == 1
        assert report.mutations_staged == 1

        # Live active recipe is STILL active with old text (never demoted to draft!).
        live_before = mem.load_recipe("order-status", alice)
        assert "tracking number" not in live_before

        # Approving the staged refinement swaps in the refined active version cleanly.
        pending = mem.list_pending(action="promote_recipe")
        assert len(pending) == 1
        mem.approve(pending[0].id)
        live_after = mem.load_recipe("order-status", alice)
        assert "tracking number" in live_after
