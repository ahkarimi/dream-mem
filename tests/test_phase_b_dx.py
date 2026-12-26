"""Phase B DX tests: from_env(), MemorySession/AsyncMemorySession, and AutoDreamer."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import MockLLMClient

from dream_mem import (
    AsyncDreamMem,
    DreamingConfig,
    DreamMem,
    DreamMemConfig,
    LLMMessage,
    Recipe,
    StorageConfig,
)


def test_from_env_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "env.db"
    monkeypatch.setenv("DREAM_MEM_DB", str(db_file))
    monkeypatch.delenv("DREAM_MEM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DREAM_MEM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("DREAM_MEM_EMBED_MODEL", raising=False)
    monkeypatch.delenv("DREAM_MEM_AUTO_DREAM_EVERY", raising=False)

    # Zero-LLM default when no key or base URL is set.
    with DreamMem.from_env() as mem:
        assert mem.llm is None
        assert mem.embedder is None
        assert mem.config.storage.db_path == db_file

    # Local OpenAI-compatible URL + embed model + auto-dream interval.
    monkeypatch.setenv("DREAM_MEM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("DREAM_MEM_MODEL", "qwen2.5")
    monkeypatch.setenv("DREAM_MEM_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("DREAM_MEM_AUTO_DREAM_EVERY", "5")
    with DreamMem.from_env() as mem:
        assert mem.llm is not None
        assert mem.embedder is not None
        assert mem.config.llm is not None and mem.config.llm.model == "qwen2.5"
        assert mem.config.embedder is not None
        assert mem.config.embedder.model == "nomic-embed-text"
        assert mem.config.dreaming.auto_dream_every_n_episodes == 5


def test_memory_session_prepare_messages_tool_capture_and_unfreeze(mem: DreamMem) -> None:
    mem.propose_recipe(
        Recipe(
            slug="status-check",
            scope_line="Check status of an order; NOT refunds.",
            prose_body="1. Call lookup_order(id=<id>).",
            not_applicable_when=["Refunds"],
        )
    )
    mem.activate_recipe("status-check")

    sys_prompt = "You are a concise assistant."
    with mem.session(user_id="alice", session_id="dx-1") as s:
        s.add("/users/alice/style.md", "Prefer bullet points.", summary="Style")

        # Turn 1 injects <memory-context> once and leaves system prompt byte-untouched.
        msgs1 = s.prepare_messages(sys_prompt, "Hi")
        assert msgs1[0] == {"role": "system", "content": sys_prompt}
        assert "<memory-context>" in msgs1[1]["content"]
        assert "status-check" in msgs1[1]["content"]

        # Turn 2 does NOT duplicate <memory-context> when already present in history.
        history = [msgs1[1], {"role": "assistant", "content": "Hello!"}]
        msgs2 = s.prepare_messages(sys_prompt, "Second question", history=history)
        assert msgs2[0] == {"role": "system", "content": sys_prompt}
        assert msgs2[1]["content"].count("<memory-context>") == 1
        assert "<memory-context>" not in msgs2[3]["content"]

        # Tool calls dispatched through session are captured automatically into record_turn().
        s.handle_tool_call("load_recipe", {"recipe_id": "status-check"})
        ep = s.record_turn("Check order", "Done", verified=True)
        tool_events = [ev for ev in ep.events if ev.event_type == "tool_call"]
        assert [ev.tool_name for ev in tool_events] == ["load_recipe"]

        # Mid-session write stays hidden from frozen Turn-1 snapshot.
        ctx_before = s.context
        s.add("/users/alice/later.md", "Added mid-session.", summary="Later")
        assert s.context == ctx_before

    # Exiting the session context unfreezes its snapshot so a fresh session sees later.md.
    with mem.session(user_id="alice", session_id="dx-1") as s_reopen:
        assert "/users/alice/later.md" in s_reopen.context


async def test_async_memory_session_and_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DREAM_MEM_DB", str(tmp_path / "async_dx.db"))
    monkeypatch.delenv("DREAM_MEM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DREAM_MEM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    async with AsyncDreamMem.from_env() as amem:
        async with amem.session(user_id="alice", session_id="as-dx") as s:
            await s.add("/users/alice/pref.md", "Likes JSON output.", summary="JSON")
            msgs = await s.prepare_messages("SYS", "Help me")
            assert msgs[0] == {"role": "system", "content": "SYS"}
            assert "/users/alice/pref.md" in msgs[1]["content"]
            await s.handle_tool_call("search_memory", {"query": "JSON"})
            ep = await s.record_turn("Help me", "Sure!", verified=True)
            assert any(ev.tool_name == "search_memory" for ev in ep.events)


def test_autodreamer_triggers_in_background_and_shuts_down_cleanly(tmp_path: Path) -> None:
    def handler(messages: list[LLMMessage], _json_mode: bool) -> dict[str, object]:
        if "memory consolidation engine" in messages[0].content:
            return {
                "operations": [
                    {
                        "action": "upsert",
                        "path": "/users/alice/auto.md",
                        "title": "Auto",
                        "summary": "Extracted automatically.",
                        "content": "Background dream worked.",
                        "kind": "note",
                    }
                ]
            }
        return {"recipes": []}

    cfg = DreamMemConfig(
        storage=StorageConfig(db_path=tmp_path / "auto.db"),
        dreaming=DreamingConfig(auto_dream_every_n_episodes=2),
    )
    with DreamMem(cfg, llm=MockLLMClient(handler)) as mem:
        with mem.session(user_id="alice") as s:
            s.record_turn("First turn", "Ack 1")
            assert mem.last_dream_report is None
            s.record_turn("Second turn", "Ack 2")
            report = mem.wait_for_dream(timeout=5.0)
            assert report is not None
            assert report.episodes_scanned == 2
            assert report.facts_upserted == 1
            assert mem.last_dream_report is not None
            assert "Background dream worked." in s.fetch("/users/alice/auto.md").content
