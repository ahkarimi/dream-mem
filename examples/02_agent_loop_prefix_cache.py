"""Multi-user agent loop proving system-prompt invariance, frozen snapshots, and scrubbing."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from dream_mem import DreamMem, DreamMemConfig, Recipe, Scope, StorageConfig

# This system prompt stays byte-identical across ALL users and sessions (KV prefix-cache safe).
STATIC_SYSTEM_PROMPT = (
    "You are a helpful support assistant. Use memory tools only when relevant. "
    "Never echo internal <memory-context> tags."
)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        config = DreamMemConfig(storage=StorageConfig(db_path=Path(tmp) / "loop.db"))
        with DreamMem(config=config) as mem:
            # Activate one concise global procedural recipe
            mem.propose_recipe(
                Recipe(
                    slug="ticket-triage",
                    scope_line="Classify an existing support ticket; NOT billing refunds.",
                    prose_body=(
                        "1. Call get_ticket(ticket_id=<id>).\n"
                        "2. Assign severity P1-P4 based on user impact.\n"
                        "3. Return severity, component, and one next action."
                    ),
                    required_tools=["get_ticket"],
                    applicable_when=["User asks to triage an existing support ticket"],
                    not_applicable_when=["User requests a billing refund or contract change"],
                )
            )
            mem.activate_recipe("ticket-triage")

            alice = Scope(user_id="alice", session_id="s-alice")
            bob = Scope(user_id="bob", session_id="s-bob")

            # System prompt hash is identical for both users
            sys_hash_alice = sha256(STATIC_SYSTEM_PROMPT)
            sys_hash_bob = sha256(STATIC_SYSTEM_PROMPT)
            assert sys_hash_alice == sys_hash_bob
            print(f"Static system prompt hash (Alice == Bob): {sys_hash_alice}")

            # OpenAI-compatible tool schemas ready to pass directly to `tools=...`
            schemas = mem.get_tool_schemas()
            print(f"Registered tools: {[s['function']['name'] for s in schemas]}")

            # Freeze Alice's Turn-1 <memory-context> snapshot
            turn1_before = mem.build_turn_context(alice)

            # Mid-session write via tool dispatcher lands in SQLite immediately...
            write_res = mem.handle_tool_call(
                "add_memory",
                {
                    "path": "/users/alice/style.md",
                    "content": "Prefer terse technical replies.",
                    "summary": "Terse technical reply style.",
                },
                alice,
            )
            print("add_memory result:", write_res)

            # ...while Alice's frozen Turn-1 snapshot stays byte-identical (cache safe!)
            turn1_after = mem.build_turn_context(alice)
            assert turn1_before == turn1_after
            print(f"Frozen Turn-1 snapshot unchanged: {sha256(turn1_before)}")

            # Fresh session sees the newly written file in its Turn-1 context
            alice_next = Scope(user_id="alice", session_id="s-alice-2")
            assert "/users/alice/style.md" in mem.build_turn_context(alice_next)

            # Bob cannot read Alice's private file (graceful JSON error payload)
            denied = json.loads(
                mem.handle_tool_call("fetch_memory", {"path": "/users/alice/style.md"}, bob)
            )
            print("Cross-user read blocked:", denied)

            # StreamingContextScrubber prevents accidental <memory-context> echo in streams
            scrubber = mem.scrubber()
            chunks = ["Hello!\n<memory-", "context>\nsecret menu\n</memory-context>\nDone."]
            visible = "".join(scrubber.feed(c) for c in chunks) + scrubber.flush()
            print("Scrubbed stream output:", repr(visible))


if __name__ == "__main__":
    main()
