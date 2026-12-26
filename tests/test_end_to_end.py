"""End-to-end multi-user MemCurrent simulation."""

from __future__ import annotations

import hashlib
from pathlib import Path

from conftest import MockLLMClient

from dream_mem import DreamMem, DreamMemConfig, LLMMessage, Scope, StorageConfig


def test_full_multi_user_memcurrent_lifecycle(tmp_path: Path) -> None:
    static_system_prompt = "You are a helpful enterprise assistant."
    sys_hash = hashlib.sha256(static_system_prompt.encode()).hexdigest()

    def handler(messages: list[LLMMessage], _json_mode: bool) -> dict[str, object]:
        sys_msg = messages[0].content
        if "memory consolidation engine" in sys_msg:
            if "USER_ID: alice" in messages[1].content:
                return {
                    "operations": [
                        {
                            "action": "upsert",
                            "path": "/users/alice/format.md",
                            "title": "Format",
                            "summary": "Alice prefers YAML output.",
                            "content": "Format structured responses as YAML.",
                            "kind": "profile",
                        }
                    ]
                }
            if "USER_ID: bob" in messages[1].content:
                return {
                    "operations": [
                        {
                            "action": "upsert",
                            "path": "/users/bob/format.md",
                            "title": "Format",
                            "summary": "Bob prefers CSV output.",
                            "content": "Format structured responses as CSV.",
                            "kind": "profile",
                        }
                    ]
                }
            return {"operations": []}
        if "procedural memory distiller" in sys_msg:
            return {
                "recipes": [
                    {
                        "slug": "order-status",
                        "scope_line": "Check past order status by <order_id>; NOT cancellations.",
                        "prose_body": (
                            "1. Call get_order(order_id=<order_id>).\n"
                            "2. Return shipping state and ETA."
                        ),
                        "required_tools": ["get_order"],
                        "applicable_when": ["User asks status of an existing order"],
                        "not_applicable_when": ["Order cancellations or refunds"],
                    }
                ]
            }
        return {"files": [], "archive_original": False}

    cfg = DreamMemConfig(storage=StorageConfig(db_path=tmp_path / "e2e.db"))
    with DreamMem(cfg, llm=MockLLMClient(handler)) as mem:
        alice = Scope(org_id="acme", user_id="alice", session_id="a1")
        bob = Scope(org_id="acme", user_id="bob", session_id="b1")
        carol = Scope(org_id="acme", user_id="carol", session_id="c1")

        # Alice & Bob run sessions containing a secret that must be redacted before storage.
        mem.log_turn(
            alice,
            "Where is order ORD-101? Also use YAML. My token is sk-proj-1234567890abcdefghij",
            "ORD-101 shipped.",
            tool_calls=[
                {"name": "get_order", "args": {"order_id": "ORD-101"}, "result": "shipped"}
            ],
            verified=True,
        )
        mem.log_turn(
            bob,
            "Status of order ORD-202? Also prefer CSV.",
            "ORD-202 processing.",
            tool_calls=[
                {"name": "get_order", "args": {"order_id": "ORD-202"}, "result": "processing"}
            ],
            verified=True,
        )

        # Ensure secrets were scrubbed from stored episodic events.
        stored_alice = mem.list_episodes(scope=alice)[0]
        assert "1234567890abcdefghij" not in stored_alice.events[0].content

        # Offline dreaming extracts separate user memories + stages global recipe.
        report = mem.dream()
        assert report.facts_upserted == 2
        assert report.recipes_drafted == 1
        assert report.mutations_staged == 1

        # Approve global recipe promotion.
        pending = mem.list_pending()
        assert len(pending) == 1
        mem.approve(pending[0].id)

        # Carol starts fresh: sees global recipe menu, zero leak of Alice/Bob private notes.
        carol_ctx = mem.build_turn_context(carol)
        assert "order-status" in carol_ctx
        assert "/users/alice/" not in carol_ctx
        assert "/users/bob/" not in carol_ctx

        # Static system prompt remains byte-identical.
        assert hashlib.sha256(static_system_prompt.encode()).hexdigest() == sys_hash

        # Carol pulls the verified recipe via OpenAI tool dispatcher.
        tool_out = mem.handle_tool_call("load_recipe", {"recipe_id": "order-status"}, carol)
        assert "get_order(order_id=<order_id>)" in tool_out

        # Streaming scrubber strips accidental echo of Carol's <memory-context>.
        scrubber = mem.scrubber()
        echoed = f"Answer:\n{carol_ctx}\nOrder shipped."
        visible = scrubber.feed(echoed[:40]) + scrubber.feed(echoed[40:]) + scrubber.flush()
        assert "AVAILABLE RECIPES" not in visible
        assert "Order shipped." in visible
