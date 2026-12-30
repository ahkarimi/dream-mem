"""Comprehensive regression tests for all v0.4.0 P0 correctness, security, and scaling fixes."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import MockLLMClient

from dream_mem import (
    DreamingConfig,
    DreamMem,
    DreamMemConfig,
    EmbeddingConfig,
    Episode,
    EpisodeEvent,
    LLMMessage,
    PendingMutation,
    Scope,
    ScopeViolationError,
    SecurityConfig,
    StorageConfig,
)
from dream_mem.storage.sqlite import SQLiteBackend


class _TopicEmbedder:
    """Deterministic embedder separating postgres/latency vs billing/invoice vs travel."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            v0 = 1.0 if any(k in low for k in ("postgres", "latency", "slow", "db")) else 0.0
            v1 = 1.0 if any(k in low for k in ("invoice", "billing", "refund")) else 0.0
            v2 = 1.0 if any(k in low for k in ("flight", "hotel", "paris")) else 0.0
            out.append([v0, v1, v2, 0.05])
        return out

    def close(self) -> None:
        return None


def test_embeddings_stored_as_binary_f32_blob_and_disk_compact(tmp_path: Path) -> None:
    db_path = tmp_path / "blobs.db"
    dims = 5376
    vec = [((i % 97) - 48) / 100.0 for i in range(dims)]
    with SQLiteBackend(db_path) as backend:
        for idx in range(100):
            backend.upsert_embedding("episodic", f"ep_{idx}", "org=|user=alice", "h", vec)
        loaded = backend.list_embeddings("episodic")
        assert len(loaded) == 100
        # Float32 round-trip precision check
        _, _, got_vec = loaded[0]
        assert len(got_vec) == dims
        assert max(abs(a - b) for a, b in zip(vec, got_vec, strict=True)) < 1e-5

    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT vector_json, length(vector_blob) FROM embeddings WHERE target = 'ep_0'"
        ).fetchone()
        assert row is not None
        assert row[0] == ""
        assert row[1] == dims * 4
    finally:
        conn.close()

    size_mb = db_path.stat().st_size / (1024 * 1024)
    # 100 * 5376 * 4 bytes = 2.05 MB raw (JSON text would be ~9-11 MB).
    assert size_mb < 3.5, f"Expected compact BLOB DB < 3.5 MB, got {size_mb:.2f} MB"


def test_legacy_json_embeddings_auto_migrated_to_blob(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE embeddings (
                layer TEXT NOT NULL,
                target TEXT NOT NULL,
                owner_scope TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (layer, target)
            )
            """
        )
        sample_vec = [0.25, -0.5, 0.75, 1.0]
        conn.execute(
            "INSERT INTO embeddings VALUES (?, ?, ?, ?, ?, ?)",
            (
                "derived",
                "/users/alice/a.md",
                "user:alice",
                "h1",
                json.dumps(sample_vec),
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    with SQLiteBackend(db_path) as backend:
        rows = backend.list_embeddings("derived", owner_scopes=("user:alice",))
        assert len(rows) == 1
        assert rows[0][0] == "/users/alice/a.md"
        assert max(abs(a - b) for a, b in zip(sample_vec, rows[0][2], strict=True)) < 1e-6

    conn2 = sqlite3.connect(str(db_path))
    try:
        migrated = conn2.execute(
            "SELECT vector_json, length(vector_blob) FROM embeddings "
            "WHERE target = '/users/alice/a.md'"
        ).fetchone()
        assert migrated == ("", 16)
    finally:
        conn2.close()


def test_semantic_search_filters_owner_scope_in_sql_without_cross_tenant_loads(
    tmp_path: Path,
) -> None:
    embedder = _TopicEmbedder()
    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "mt.db"),
        embedder=EmbeddingConfig(min_semantic_score=0.4),
        security=SecurityConfig(strict_org_user_isolation=True),
    )
    with DreamMem(cfg, embedder=embedder) as mem:
        foreign_ep_ids: set[str] = set()
        for t in range(12):
            sc = Scope(org_id=f"org{t}", user_id="shared_user", session_id=f"s{t}")
            mem.add(
                sc.user_path("notes.md"),
                f"postgres latency tuning notes for org{t}",
                sc,
                summary=f"postgres latency org{t}",
            )
            ep = mem.log_turn(sc, "postgres database is slow and high latency", "checking indexes")
            if t != 0:
                foreign_ep_ids.add(ep.id)

        list_calls: list[tuple[str, tuple[str, ...] | None]] = []
        get_ep_calls: list[str] = []
        orig_list = mem.backend.list_embeddings
        orig_get_ep = mem.backend.get_episode

        def spy_list(layer: Any, *, owner_scopes: tuple[str, ...] | None = None) -> Any:
            list_calls.append((layer, owner_scopes))
            return orig_list(layer, owner_scopes=owner_scopes)

        def spy_get_ep(ep_id: str) -> Any:
            get_ep_calls.append(ep_id)
            return orig_get_ep(ep_id)

        mem.backend.list_embeddings = spy_list  # type: ignore[method-assign]
        mem.backend.get_episode = spy_get_ep  # type: ignore[method-assign]

        target_scope = Scope(org_id="org0", user_id="shared_user")
        hits = mem.search("slow db", target_scope, layer="all", limit=6)
        assert hits, "Expected semantic hits for org0"
        assert all("org0" in h.snippet or "org0" in h.target for h in hits if h.layer == "derived")
        assert list_calls, "Expected SQL-scoped list_embeddings calls"
        for _layer, scopes in list_calls:
            assert scopes is not None and len(scopes) > 0
        # Crucial: NEVER hydrated a foreign tenant's episode!
        assert not (set(get_ep_calls) & foreign_ep_ids)


def test_query_embedding_cache_hits_ttl_and_lru(tmp_path: Path) -> None:
    embedder = _TopicEmbedder()
    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "qcache.db"),
        embedder=EmbeddingConfig(
            min_semantic_score=0.4,
            query_cache_max_size=2,
            query_cache_ttl_seconds=0.08,
        ),
    )
    with DreamMem(cfg, embedder=embedder) as mem:
        sc = Scope(user_id="alice")
        mem.add("/users/alice/db.md", "postgres latency tips", sc, summary="postgres latency")
        embedder.calls.clear()

        mem.search("postgres latency", sc, layer="derived")
        mem.search("  postgres   latency  ", sc, layer="derived")
        assert len(embedder.calls) == 1, "Expected whitespace-normalized cache hit"

        # Evict first entry by adding 2 new queries (max_size=2).
        mem.search("billing invoice", sc, layer="derived")
        mem.search("flight paris", sc, layer="derived")
        assert len(embedder.calls) == 3

        mem.search("postgres latency", sc, layer="derived")
        assert len(embedder.calls) == 4, "Expected LRU eviction of oldest query"

        # TTL expiration check.
        time.sleep(0.11)
        mem.search("postgres latency", sc, layer="derived")
        assert len(embedder.calls) == 5, "Expected TTL expiry miss"


def test_approve_update_file_on_strict_tenant_path(tmp_path: Path) -> None:
    embedder = _TopicEmbedder()
    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "approve_tenant.db"),
        embedder=EmbeddingConfig(min_semantic_score=0.4),
        security=SecurityConfig(strict_org_user_isolation=True),
        dreaming=DreamingConfig(require_approval_for_deletes=True),
    )
    with DreamMem(cfg, embedder=embedder) as mem:
        sc = Scope(org_id="acme", user_id="alice")
        path = "/tenants/acme/users/alice/notes.md"
        mem.add(path, "postgres latency notes v1 " * 12, sc, summary="db v1")

        mut = mem.backend.create_pending_mutation(
            PendingMutation(
                action="update_file",
                target=path,
                scope_tier="user",
                owner_id="acme/alice",
                payload={
                    "path": path,
                    "title": "notes",
                    "summary": "billing invoice v2",
                    "content": "updated billing invoice policy",
                    "kind": "note",
                },
                reason="shrink guard test",
                actor="dreamer",
            )
        )
        resolved = mem.approve(mut.id)
        assert resolved.status == "approved"
        saved = mem.fetch(path, sc)
        assert "billing invoice policy" in saved.content

        # Ensure derived embedding was refreshed for the approved content.
        hits = mem.search("billing invoice", sc, layer="derived", limit=3)
        assert hits and hits[0].target == path


def test_stage3_split_on_strict_tenant_path(tmp_path: Path) -> None:
    def split_handler(messages: list[LLMMessage], _json_mode: bool) -> dict[str, Any]:
        if "knowledge-base curator" in messages[0].content:
            return {
                "files": [
                    {
                        "path": "/tenants/acme/users/alice/part1.md",
                        "title": "Part 1",
                        "summary": "First half",
                        "content": "First half content",
                        "kind": "note",
                    },
                    {
                        "path": "/tenants/acme/users/alice/part2.md",
                        "title": "Part 2",
                        "summary": "Second half",
                        "content": "Second half content",
                        "kind": "note",
                    },
                ],
                "archive_original": True,
                "summary": "Split tenant note",
            }
        return {"operations": []}

    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "split_tenant.db"),
        security=SecurityConfig(strict_org_user_isolation=True),
        dreaming=DreamingConfig(max_file_chars=200, require_approval_for_deletes=True),
    )
    with DreamMem(cfg, llm=MockLLMClient(split_handler)) as mem:
        sc = Scope(org_id="acme", user_id="alice")
        mem.add(
            "/tenants/acme/users/alice/big.md",
            "Large tenant document content. " * 20,
            sc,
            summary="oversized",
        )
        rep = mem.dream(scope=sc)
        assert rep.files_split == 1
        assert not rep.warnings
        assert mem.fetch("/tenants/acme/users/alice/part1.md", sc).content == "First half content"
        assert mem.fetch("/tenants/acme/users/alice/part2.md", sc).content == "Second half content"
        # Rebuilt index must live under /tenants/acme/users/alice/, never /users/acme/alice/.
        assert mem.backend.get_file("/tenants/acme/users/alice/memory.md") is not None
        assert mem.backend.get_file("/users/acme/alice/memory.md") is None


def test_strict_org_isolation_blocks_unscoped_episodes_everywhere(tmp_path: Path) -> None:
    embedder = _TopicEmbedder()
    cfg_strict = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "iso.db"),
        embedder=EmbeddingConfig(min_semantic_score=0.4),
        security=SecurityConfig(strict_org_user_isolation=True),
    )
    with DreamMem(cfg_strict, embedder=embedder) as mem:
        legacy = Scope(user_id="alice", session_id="legacy")
        org_a = Scope(org_id="org-a", user_id="alice", session_id="sa")
        org_b = Scope(org_id="org-b", user_id="alice", session_id="sb")
        ep_legacy = mem.log_turn(legacy, "postgres legacy secret phrase", "noted")
        ep_a = mem.log_turn(org_a, "postgres org-a secret phrase", "noted")

        # Strict org-b MUST NOT see legacy (org=None) or org-a episodes via FTS, hybrid, or read.
        assert mem.backend.search_episodes_fts(
            "postgres secret", scope=org_b, strict_org_user_isolation=True
        ) == []
        assert mem.search("postgres latency", org_b, layer="episodic") == []
        with pytest.raises(ScopeViolationError):
            mem.read_episode_window(ep_legacy.id, scope=org_b)
        with pytest.raises(ScopeViolationError):
            mem.read_episode_window(ep_a.id, scope=org_b)

        # Non-strict mode still preserves legacy unscoped visibility.
        hits_legacy = mem.backend.search_episodes_fts(
            "postgres legacy", scope=org_b, strict_org_user_isolation=False
        )
        assert len(hits_legacy) == 1
        assert hits_legacy[0].metadata["episode_id"] == ep_legacy.id


def test_rollback_reindexes_derived_embedding(tmp_path: Path) -> None:
    embedder = _TopicEmbedder()
    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "rb.db"),
        embedder=EmbeddingConfig(min_semantic_score=0.4),
    )
    with DreamMem(cfg, embedder=embedder) as mem:
        sc = Scope(user_id="alice")
        path = "/users/alice/doc.md"
        mem.add(path, "postgres latency optimization guide", sc, summary="postgres latency")
        mem.update(path, sc, content="billing invoice refund policy", summary="billing invoice")

        # Before rollback: matches billing invoice, NOT postgres latency via semantic vector.
        pre = mem.search("postgres latency", sc, layer="derived")
        assert pre == []

        mem.rollback(path, 1, sc)
        # Query via synonym with zero lexical overlap to prove the semantic vector itself refreshed.
        post = mem.search("slow db", sc, layer="derived")
        assert post and post[0].target == path
        assert post[0].metadata.get("cosine", 0.0) > 0.8
        # Also confirm the stale v2 vector is completely gone.
        assert mem.search("billing invoice", sc, layer="derived") == []


def test_stage0_curator_archive_deletes_derived_embedding(tmp_path: Path) -> None:
    embedder = _TopicEmbedder()
    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "curator.db"),
        embedder=EmbeddingConfig(min_semantic_score=0.4),
        dreaming=DreamingConfig(stale_after_days=5, archive_after_days=10),
    )
    with DreamMem(cfg, embedder=embedder) as mem:
        sc = Scope(user_id="alice")
        path = "/users/alice/old.md"
        mem.add(path, "postgres latency notes", sc, summary="old db note")
        assert any(t == path for t, _, _ in mem.backend.list_embeddings("derived"))

        now = datetime.now(UTC)
        rep1 = mem.dream(now=now + timedelta(days=7))
        assert rep1.files_marked_stale == 1
        # Still stale (not archived yet) -> embedding remains until archive.
        assert any(t == path for t, _, _ in mem.backend.list_embeddings("derived"))

        rep2 = mem.dream(now=now + timedelta(days=12))
        assert rep2.files_archived == 1
        assert all(t != path for t, _, _ in mem.backend.list_embeddings("derived"))


def test_parent_session_index_and_multihop_lineage_dedup(tmp_path: Path) -> None:
    db_path = tmp_path / "lineage.db"
    with SQLiteBackend(db_path) as backend:
        sc_root = Scope(user_id="alice", session_id="root")
        sc_c1 = Scope(user_id="alice", session_id="child1")
        sc_c2 = Scope(user_id="alice", session_id="child2")
        backend.append_episode(
            Episode(
                scope=sc_root,
                events=[EpisodeEvent(seq=1, role="user", content="quarterly budget review alpha")],
            )
        )
        backend.append_episode(
            Episode(
                scope=sc_c1,
                parent_session_id="root",
                events=[EpisodeEvent(seq=1, role="user", content="quarterly budget review beta")],
            )
        )
        backend.append_episode(
            Episode(
                scope=sc_c2,
                parent_session_id="child1",
                events=[EpisodeEvent(seq=1, role="user", content="quarterly budget review gamma")],
            )
        )

        hits = backend.search_episodes_fts("quarterly budget review", scope=sc_root, limit=10)
        assert len(hits) == 1, "3-hop lineage root->child1->child2 must collapse to 1 hit"

    conn = sqlite3.connect(str(db_path))
    try:
        idx = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='index' AND name='idx_episodes_parent_session'"
        ).fetchone()
        assert idx is not None
    finally:
        conn.close()


def test_stage1_existing_memory_budget_capped_with_overflow_summaries(tmp_path: Path) -> None:
    captured_prompts: list[str] = []

    def capture_handler(messages: list[LLMMessage], _json_mode: bool) -> dict[str, Any]:
        captured_prompts.append(messages[1].content)
        return {"operations": []}

    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "budget.db"),
        dreaming=DreamingConfig(dream_existing_memory_max_chars=5_000, max_file_chars=2_500),
    )
    with DreamMem(cfg, llm=MockLLMClient(capture_handler)) as mem:
        sc = Scope(user_id="alice", session_id="s1")
        for i in range(10):
            mem.add(
                f"/users/alice/topic_{i:02d}.md",
                f"Detail line {i}: " + ("important fact " * 120),
                sc,
                summary=f"Summary for topic {i:02d}",
                pinned=(i == 0),
            )
        mem.log_turn(sc, "New preference: dark mode", "Got it")
        mem.dream(scope=sc)

        assert len(captured_prompts) == 1
        prompt = captured_prompts[0]
        existing_section = prompt.split("EXISTING USER MEMORY:\n", 1)[1].split(
            "\n\nNEW EPISODES:", 1
        )[0]
        assert len(existing_section) <= 5_400
        assert "/users/alice/topic_00.md" in existing_section  # pinned always kept first
        assert "Other existing files (titles/summaries only):" in existing_section
        assert "Summary for topic" in existing_section
