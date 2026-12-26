"""Conformance tests for SQLiteBackend, FTS5 sync triggers, and TTLCache."""

from __future__ import annotations

import time
from datetime import UTC, datetime

from dream_mem.models import DerivedFile, Episode, EpisodeEvent, Recipe, Scope
from dream_mem.storage.cache import TTLCache
from dream_mem.storage.sqlite import SQLiteBackend


def test_episode_append_list_and_mark_dreamed(backend: SQLiteBackend) -> None:
    alice = Scope(org_id="acme", user_id="alice", session_id="s1")
    ep = Episode(
        scope=alice,
        trust_level="verified",
        events=[
            EpisodeEvent(seq=1, role="user", content="How do I export CSV?"),
            EpisodeEvent(
                seq=2,
                role="assistant",
                event_type="tool_call",
                surface=False,
                tool_name="export_csv",
                tool_args={"table": "orders"},
            ),
            EpisodeEvent(seq=3, role="assistant", content="Use export_csv(table='orders')."),
        ],
    )
    backend.append_episode(ep)
    loaded = backend.get_episode(ep.id)
    assert loaded is not None
    assert len(loaded.events) == 3
    assert loaded.events[1].tool_name == "export_csv"
    assert loaded.dreamed_at is None

    undreamed = backend.list_episodes(scope=alice, undreamed_only=True)
    assert [e.id for e in undreamed] == [ep.id]

    updated = backend.mark_episodes_dreamed([ep.id], datetime.now(UTC))
    assert updated == 1
    assert backend.list_episodes(scope=alice, undreamed_only=True) == []


def test_fts5_sanitizes_punctuation_and_unicode(backend: SQLiteBackend) -> None:
    scope = Scope(user_id="alice", session_id="s1")
    backend.append_episode(
        Episode(
            scope=scope,
            events=[
                EpisodeEvent(
                    seq=1,
                    role="user",
                    content="Check deployment latency گزارش امروز 東京 error:timeout",
                )
            ],
        )
    )
    # Arbitrary FTS5 operators/punctuation must never crash MATCH.
    assert backend.search_episodes_fts('"" OR () AND * : ^ -', scope=scope) == []
    hits_en = backend.search_episodes_fts("deployment: latency?", scope=scope)
    assert len(hits_en) == 1
    hits_fa = backend.search_episodes_fts("گزارش", scope=scope)
    assert len(hits_fa) == 1
    hits_jp = backend.search_episodes_fts("東京", scope=scope)
    assert len(hits_jp) == 1


def test_episodic_search_lineage_dedup_cron_demotion_and_isolation(
    backend: SQLiteBackend,
) -> None:
    alice = Scope(org_id="acme", user_id="alice", session_id="root-1")
    alice_child = Scope(org_id="acme", user_id="alice", session_id="child-1")
    bob = Scope(org_id="acme", user_id="bob", session_id="bob-1")

    # Root + child session in the same lineage must collapse to 1 hit.
    backend.append_episode(
        Episode(
            scope=alice,
            source="interactive",
            events=[EpisodeEvent(seq=1, role="user", content="quarterly budget variance report")],
        )
    )
    backend.append_episode(
        Episode(
            scope=alice_child,
            parent_session_id="root-1",
            source="interactive",
            events=[
                EpisodeEvent(
                    seq=1, role="user", content="quarterly budget variance report follow-up"
                )
            ],
        )
    )
    # Repetitive cron job with identical vocabulary must rank below interactive hit.
    backend.append_episode(
        Episode(
            scope=Scope(org_id="acme", user_id="alice", session_id="cron-1"),
            source="cron",
            events=[
                EpisodeEvent(
                    seq=1,
                    role="user",
                    content="quarterly budget variance report quarterly budget variance report",
                )
            ],
        )
    )
    # Bob's private episode must never leak to Alice.
    backend.append_episode(
        Episode(
            scope=bob,
            source="interactive",
            events=[EpisodeEvent(seq=1, role="user", content="quarterly budget variance secret")],
        )
    )

    hits = backend.search_episodes_fts("quarterly budget variance", scope=alice, limit=10)
    assert len(hits) == 2
    assert hits[0].metadata["source"] == "interactive"
    assert hits[1].metadata["source"] == "cron"
    assert hits[0].score > hits[1].score
    assert all("secret" not in h.snippet for h in hits)


def test_derived_fts_sync_on_update_and_delete_plus_rollback(backend: SQLiteBackend) -> None:
    path = "/users/alice/notes.md"
    v1 = backend.put_file(
        DerivedFile(
            path=path,
            scope_tier="user",
            owner_id="alice",
            title="Alpha",
            summary="First version",
            content="alpha_unique_token lives here",
        ),
        actor="agent",
        reason="create",
    )
    assert v1.version == 1
    assert len(backend.search_files_fts("alpha_unique_token", prefixes=("/users/alice/",))) == 1

    # Update replaces old FTS token cleanly.
    v2 = backend.put_file(
        v1.model_copy(update={"summary": "Second version", "content": "beta_unique_token now"}),
        actor="agent",
        reason="update",
    )
    assert v2.version == 2
    assert backend.search_files_fts("alpha_unique_token", prefixes=("/users/alice/",)) == []
    assert len(backend.search_files_fts("beta_unique_token", prefixes=("/users/alice/",))) == 1

    # Rollback creates v3 restoring v1 content.
    revs = backend.list_revisions(path)
    assert [r.version for r in revs] == [2, 1]
    v3 = backend.restore_revision(path, 1, actor="admin", reason="revert")
    assert v3.version == 3
    assert "alpha_unique_token" in v3.content
    assert len(backend.search_files_fts("alpha_unique_token", prefixes=("/users/alice/",))) == 1

    # Archive hides from active FTS search.
    assert backend.delete_file(path, actor="admin", reason="cleanup") is True
    assert backend.search_files_fts("alpha_unique_token", prefixes=("/users/alice/",)) == []


def test_recipe_fts_update_and_scope(backend: SQLiteBackend) -> None:
    r = backend.upsert_recipe(
        Recipe(
            slug="tax-summary",
            scope_tier="global",
            owner_id="global",
            scope_line="Summarize quarterly tax filings; NOT forecasts.",
            prose_body="1. Load ledger.\n2. Sum tax lines.",
            not_applicable_when=["Future forecasts"],
            status="active",
        )
    )
    assert r.version == 1
    hits = backend.search_recipes_fts(
        "quarterly tax", scope_tiers=("global",), owner_ids=("global",)
    )
    assert [h.target for h in hits] == ["tax-summary"]

    backend.upsert_recipe(
        r.model_copy(update={"scope_line": "Summarize annual payroll; NOT forecasts."})
    )
    assert (
        backend.search_recipes_fts(
            "quarterly", scope_tiers=("global",), owner_ids=("global",)
        )
        == []
    )
    hits_new = backend.search_recipes_fts(
        "annual payroll", scope_tiers=("global",), owner_ids=("global",)
    )
    assert [h.target for h in hits_new] == ["tax-summary"]


def test_ttl_cache_expiry_and_invalidation() -> None:
    cache: TTLCache[str, str] = TTLCache(ttl_seconds=0.05)
    cache.set("recipes:a", "val-a")
    cache.set("recipes:b", "val-b")
    cache.set("index:a", "idx-a")
    assert cache.get("recipes:a") == "val-a"

    cache.invalidate_prefix("recipes:")
    assert cache.get("recipes:a") is None
    assert cache.get("recipes:b") is None
    assert cache.get("index:a") == "idx-a"

    time.sleep(0.07)
    assert cache.get("index:a") is None
