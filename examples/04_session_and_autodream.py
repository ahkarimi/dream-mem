"""3-line MemorySession DX, background AutoDreamer, temporal search, and hybrid embedder."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from dream_mem import (
    DreamingConfig,
    DreamMem,
    DreamMemConfig,
    LLMMessage,
    LLMResponse,
    StorageConfig,
)

STATIC_SYSTEM = "You are a concise engineering assistant."


class TinyLLM:
    """Offline stub LLMClient demonstrating diff-safe append extraction."""

    def complete(self, messages: list[LLMMessage], *, json_mode: bool = False) -> LLMResponse:
        if "memory consolidation engine" in messages[0].content:
            return LLMResponse(
                content=json.dumps(
                    {
                        "operations": [
                            {
                                "action": "append",
                                "path": "/users/alice/notes.md",
                                "title": "Engineering Notes",
                                "summary": "Database and deploy notes.",
                                "content": "- Prefers blue-green deployments (learned 2026-12-26).",
                                "kind": "note",
                                "reason": "Captured preference from session",
                            }
                        ]
                    }
                )
            )
        return LLMResponse(content='{"recipes": []}')

    def close(self) -> None:
        return None


class ToyEmbedder:
    """Minimal deterministic bag-of-concept embedder proving opt-in hybrid RRF recall."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            perf = 1.0 if any(w in low for w in ("latency", "slowness", "postgres", "db")) else 0.0
            deploy = 1.0 if any(w in low for w in ("deploy", "release", "rollout")) else 0.0
            vectors.append([perf, deploy, 0.1])
        return vectors

    def close(self) -> None:
        return None


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cfg = DreamMemConfig(
            storage=StorageConfig(db_path=Path(tmp) / "dx.db"),
            dreaming=DreamingConfig(auto_dream_every_n_episodes=2),
        )
        with DreamMem(cfg, llm=TinyLLM(), embedder=ToyEmbedder()) as mem:
            with mem.session(user_id="alice", session_id="s-1") as s:
                # 1. Turn-1 messages keep the system prompt untouched and inject context once.
                s.add(
                    "/users/alice/notes.md",
                    "- Investigating database latency spikes.",
                    summary="Database notes",
                )
                msgs = s.prepare_messages(STATIC_SYSTEM, "How are deployments configured?")
                assert msgs[0] == {"role": "system", "content": STATIC_SYSTEM}

                # 2. Tool calls executed through the session are captured automatically.
                s.handle_tool_call("search_memory", {"query": "Postgres slowness"})
                s.record_turn(
                    "How are deployments configured?",
                    "We use blue-green deployments.",
                    verified=True,
                )

            with mem.session(user_id="alice", session_id="s-2") as s2:
                s2.record_turn("Check release steps.", "Use blue-green rollout.", verified=True)
                # Second episode triggers background AutoDreamer automatically!
                report = mem.wait_for_dream(timeout=5.0)
                assert report is not None
                print(
                    f"AutoDreamer completed: episodes={report.episodes_scanned}, "
                    f"facts_upserted={report.facts_upserted}"
                )
                print("Updated notes:\n" + s2.fetch("/users/alice/notes.md").content)

                # Semantic paraphrase ("Postgres slowness") matches "database latency" via RRF!
                hits = s2.search("Postgres slowness", after="7d", context_window=1)
                print("Hybrid hits:", [h.target for h in hits])


if __name__ == "__main__":
    main()
