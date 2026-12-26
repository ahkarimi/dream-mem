"""Offline-runnable quickstart demonstrating episodic logging, dreaming, and lazy-pull."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from dream_mem import (
    DreamMem,
    DreamMemConfig,
    LLMMessage,
    LLMResponse,
    Scope,
    StorageConfig,
)


class DemoLLM:
    """Minimal offline LLMClient stub (swap with OpenAICompatLLM in production)."""

    def complete(self, messages: list[LLMMessage], *, json_mode: bool = False) -> LLMResponse:
        system = messages[0].content
        if "memory consolidation engine" in system:
            return LLMResponse(
                content=json.dumps(
                    {
                        "operations": [
                            {
                                "action": "upsert",
                                "path": "/users/alice/preferences.md",
                                "title": "Reporting Preferences",
                                "summary": "Prefers concise bullet tables and ISO dates.",
                                "content": (
                                    "- Use compact markdown tables for summaries.\n"
                                    "- Always format dates as YYYY-MM-DD."
                                ),
                                "kind": "profile",
                                "reason": "Explicit user preference from session trace",
                            }
                        ]
                    }
                ),
                prompt_tokens=120,
                completion_tokens=45,
            )
        if "procedural memory distiller" in system:
            return LLMResponse(
                content=json.dumps(
                    {
                        "recipes": [
                            {
                                "slug": "invoice-status-check",
                                "scope_line": (
                                    "Look up past invoice status by <invoice_id>; "
                                    "NOT refunds or tax forecasts."
                                ),
                                "prose_body": (
                                    "1. Call lookup_invoice(id=<invoice_id>).\n"
                                    "2. Confirm payment status and ISO due date.\n"
                                    "3. Present status, amount, and date in one short line."
                                ),
                                "required_tools": ["lookup_invoice"],
                                "applicable_when": ["User asks for an existing invoice's status"],
                                "not_applicable_when": [
                                    "User requests a refund, dispute, or future forecast"
                                ],
                            }
                        ]
                    }
                ),
                prompt_tokens=180,
                completion_tokens=70,
            )
        return LLMResponse(content='{"files": [], "archive_original": false}')

    def close(self) -> None:
        return None


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "quickstart.db"
        config = DreamMemConfig(storage=StorageConfig(db_path=db_path))
        alice = Scope(user_id="alice", session_id="sess-1")
        bob = Scope(user_id="bob", session_id="sess-2")

        with DreamMem(config=config, llm=DemoLLM()) as mem:
            # 1. Log verified interactive turns (plus one rejected contrastive turn)
            mem.log_turn(
                alice,
                "Check status of invoice INV-1001. Also always use ISO dates.",
                "INV-1001 is PAID (2026-11-10, $450.00).",
                tool_calls=[
                    {
                        "name": "lookup_invoice",
                        "args": {"id": "INV-1001"},
                        "result": "status=PAID, due=2026-11-10, amount=450.00",
                    }
                ],
                verified=True,
            )
            mem.log_turn(
                bob,
                "What is the status of invoice INV-2042?",
                "INV-2042 is OPEN (2026-12-30, $190.00).",
                tool_calls=[
                    {
                        "name": "lookup_invoice",
                        "args": {"id": "INV-2042"},
                        "result": "status=OPEN, due=2026-12-30, amount=190.00",
                    }
                ],
                verified=True,
            )

            # 2. Run offline dreaming (extracts Alice's profile + drafts global recipe)
            report = mem.dream()
            print(
                f"Dream complete: episodes={report.episodes_scanned}, "
                f"facts={report.facts_upserted}, "
                f"recipes_drafted={report.recipes_drafted}, "
                f"staged={report.mutations_staged}"
            )

            # 3. Approve staged recipe promotion
            for pending in mem.list_pending():
                mem.approve(pending.id)
                print(f"Approved mutation: {pending.action} -> {pending.target}")

            # 4. Build Turn-1 <memory-context> for Alice (sees her profile + global menu)
            ctx_alice = mem.build_turn_context(alice)
            print("\n--- Alice Turn-1 Context ---")
            print(ctx_alice)

            # 5. Build Turn-1 <memory-context> for Bob (never sees Alice's private notes!)
            ctx_bob = mem.build_turn_context(bob)
            assert "/users/alice/" not in ctx_bob

            # 6. Lazy-pull the verified concise recipe on demand (O(1) dict/cache lookup)
            print("\n--- Lazy-Pulled Recipe ---")
            print(mem.load_recipe("invoice-status-check", bob))

            # 7. Zero-LLM FTS5 search
            hits = mem.search("ISO dates", alice)
            print(f"\nSearch hits for 'ISO dates': {[h.target for h in hits]}")


if __name__ == "__main__":
    main()
