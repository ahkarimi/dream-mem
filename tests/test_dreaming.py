"""Tests for the 6-stage offline DreamEngine pipeline and approval staging."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from conftest import MockLLMClient

from dream_mem import (
    DreamingConfig,
    DreamMem,
    DreamMemConfig,
    LLMMessage,
    Scope,
    StorageConfig,
)
from dream_mem.models import DerivedFile


def test_zero_llm_deterministic_maintenance_skips_pinned(tmp_path: Path) -> None:
    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "maint.db"),
        dreaming=DreamingConfig(stale_after_days=14, archive_after_days=30),
    )
    old_time = datetime.now(UTC) - timedelta(days=40)
    with DreamMem(cfg) as mem:
        alice = Scope(user_id="alice")
        f_old = mem.add("/users/alice/old.md", "Old note", alice, summary="Old")
        f_stale = mem.add("/users/alice/stale.md", "Stale note", alice, summary="Stale")
        f_pin = mem.add("/users/alice/pin.md", "Pinned note", alice, summary="Pinned", pinned=True)

        # Backdate files via sqlite directly to simulate age.
        old_iso = old_time.isoformat()
        mem.backend._conn.execute(  # type: ignore[attr-defined]
            "UPDATE derived_files SET updated_at = ?, last_accessed_at = NULL WHERE path IN (?, ?)",
            (old_iso, f_old.path, f_pin.path),
        )
        mem.backend._conn.execute(  # type: ignore[attr-defined]
            "UPDATE derived_files SET status = 'stale', updated_at = ?, last_accessed_at = NULL "
            "WHERE path = ?",
            (old_iso, f_stale.path),
        )
        mem.backend._conn.commit()  # type: ignore[attr-defined]

        # Dry run makes zero changes (read via backend so we don't bump last_accessed_at).
        dry = mem.dream(dry_run=True)
        assert dry.files_marked_stale == 1
        assert dry.files_archived == 1
        raw_old = mem.backend.get_file(f_old.path)
        assert raw_old is not None and raw_old.status == "active"

        # Real run transitions old -> stale, stale -> archived, leaves pinned active.
        real = mem.dream()
        assert real.files_marked_stale == 1
        assert real.files_archived == 1
        assert mem.fetch(f_old.path, alice).status == "stale"
        try:
            mem.fetch(f_stale.path, alice)
            raise AssertionError("Archived file should be hidden by default")
        except FileNotFoundError:
            pass
        assert mem.fetch(f_stale.path, alice, include_archived=True).status == "archived"
        assert mem.fetch(f_pin.path, alice).status == "active"


def test_dreaming_stages_facts_deletes_verified_recipes_and_splits(tmp_path: Path) -> None:
    def handler(messages: list[LLMMessage], _json_mode: bool) -> dict[str, object]:
        sys_msg = messages[0].content
        if "memory consolidation engine" in sys_msg:
            return {
                "operations": [
                    {
                        "action": "upsert",
                        "path": "/users/alice/prefs.md",
                        "title": "Preferences",
                        "summary": "Prefers compact markdown tables.",
                        "content": "Always output markdown tables.",
                        "kind": "profile",
                    },
                    {
                        "action": "delete",
                        "path": "/users/alice/obsolete.md",
                        "reason": "Contradicted by newer preference",
                    },
                ]
            }
        if "procedural memory distiller" in sys_msg:
            # Verify unverified runs were excluded from the prompt!
            assert "UNVERIFIED_SHOULD_NOT_APPEAR" not in messages[1].content
            return {
                "recipes": [
                    {
                        "slug": "latency-check",
                        "scope_line": "Inspect API p95 latency for <service>; NOT billing.",
                        "prose_body": (
                            "1. Call get_metrics(service=<service>, metric='p95').\n"
                            "2. Compare against SLA threshold."
                        ),
                        "required_tools": ["get_metrics"],
                        "applicable_when": ["User asks for service p95 latency"],
                        "not_applicable_when": ["Billing or quota questions"],
                    }
                ]
            }
        if "knowledge-base curator" in sys_msg:
            return {
                "files": [
                    {
                        "path": "/users/alice/part-a.md",
                        "title": "Part A",
                        "summary": "First half",
                        "content": "Concise part A",
                    },
                    {
                        "path": "/users/alice/part-b.md",
                        "title": "Part B",
                        "summary": "Second half",
                        "content": "Concise part B",
                    },
                ],
                "archive_original": True,
            }
        return {}

    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "dream.db"),
        dreaming=DreamingConfig(
            max_file_chars=250,
            min_episodes_for_recipe=2,
            auto_approve_verified_recipes=False,
            require_approval_for_deletes=True,
        ),
    )
    mock_llm = MockLLMClient(handler)
    with DreamMem(cfg, llm=mock_llm) as mem:
        alice = Scope(user_id="alice", session_id="s1")
        mem.add("/users/alice/obsolete.md", "Old rule", alice, summary="Old")
        mem.backend.put_file(
            DerivedFile(
                path="/users/alice/huge.md",
                scope_tier="user",
                owner_id="alice",
                summary="Oversized doc",
                content="word " * 80,
            ),
            actor="agent",
            reason="seed",
        )

        # 2 verified episodes + 1 unverified + 1 rejected contrastive episode.
        mem.log_turn(alice, "Check p95 for api", "api p95=120ms", verified=True)
        mem.log_turn(alice, "Check p95 for auth", "auth p95=45ms", verified=True)
        mem.log_turn(alice, "UNVERIFIED_SHOULD_NOT_APPEAR", "ok", verified=False)
        mem.log_turn(alice, "What is my bill?", "Wrong tool", rejected=True)

        report = mem.dream()
        assert report.episodes_scanned == 4
        assert report.facts_upserted == 1
        assert report.recipes_drafted == 1
        assert report.recipes_verified == 1
        assert report.recipes_activated == 0
        assert report.files_split == 1
        # delete obsolete + promote recipe + archive huge.md
        assert report.mutations_staged == 3

        # Recipe is verified but NOT active until approved.
        assert mem.load_recipe("latency-check", alice).startswith("Error:")
        assert mem.fetch("/users/alice/obsolete.md", alice).status == "active"

        for pending in mem.list_pending():
            mem.approve(pending.id)

        assert "RECIPE: latency-check" in mem.load_recipe("latency-check", alice)
        for archived_path in ("/users/alice/obsolete.md", "/users/alice/huge.md"):
            try:
                mem.fetch(archived_path, alice)
                raise AssertionError(f"{archived_path} should be hidden by default")
            except FileNotFoundError:
                pass
            assert mem.fetch(archived_path, alice, include_archived=True).status == "archived"
        assert mem.fetch("/users/alice/part-a.md", alice).status == "active"
        assert mem.fetch("/users/alice/part-b.md", alice).status == "active"
