"""High-level ergonomic session wrappers for 3-line agent integration."""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING, Any

from dream_mem.models import (
    DerivedFile,
    Episode,
    EpisodeSource,
    EpisodeStatus,
    FileKind,
    Scope,
    SearchHit,
    SearchLayer,
    new_id,
)
from dream_mem.security.fencing import OPEN_TAG, StreamingContextScrubber

if TYPE_CHECKING:
    from dream_mem.client import AsyncDreamMem, DreamMem


def _parse_args_dict(args: dict[str, Any] | str) -> dict[str, Any] | None:
    if isinstance(args, dict):
        return args
    try:
        loaded = json.loads(args)
        return loaded if isinstance(loaded, dict) else None
    except json.JSONDecodeError:
        return None


def _build_messages(
    system_prompt: str,
    context_block: str,
    user_message: str,
    history: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    prior = list(history or [])
    has_context = any(
        msg.get("role") == "user" and OPEN_TAG in str(msg.get("content") or "")
        for msg in prior
    )
    if not prior:
        first_content = f"{context_block}\n\n{user_message}" if context_block else user_message
        messages.append({"role": "user", "content": first_content})
        return messages

    injected = False
    for msg in prior:
        if (
            not has_context
            and not injected
            and context_block
            and msg.get("role") == "user"
        ):
            messages.append(
                {**msg, "content": f"{context_block}\n\n{msg.get('content') or ''}"}
            )
            injected = True
        else:
            messages.append(dict(msg))
    messages.append({"role": "user", "content": user_message})
    return messages


class MemorySession:
    """Ergonomic scoped session handling Turn-1 freezing, tool capture, and auto-logging."""

    def __init__(
        self,
        mem: DreamMem,
        *,
        user_id: str | None = None,
        org_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        freeze: bool = True,
        include_memory_index: bool = True,
        include_recipes: bool = True,
        include_writes: bool = True,
    ) -> None:
        self._mem = mem
        self.session_id = session_id or new_id()
        self.scope = Scope(
            org_id=org_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=self.session_id,
        )
        self._freeze = freeze
        self._include_memory_index = include_memory_index
        self._include_recipes = include_recipes
        self._include_writes = include_writes
        self._turn_tool_calls: list[dict[str, Any]] = []
        self._closed = False

    def __enter__(self) -> MemorySession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the frozen Turn-1 snapshot held for this session."""
        if not self._closed:
            self._mem.unfreeze_session(self.session_id)
            self._closed = True

    @property
    def context(self) -> str:
        """Session-frozen fenced ``<memory-context>`` block for Turn 1."""
        return self._mem.build_turn_context(
            self.scope,
            session_id=self.session_id,
            freeze=self._freeze,
            include_memory_index=self._include_memory_index,
            include_recipes=self._include_recipes,
        )

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        """OpenAI function-calling schemas matching this session's flags."""
        return self._mem.get_tool_schemas(
            include_writes=self._include_writes,
            include_recipes=self._include_recipes,
        )

    def prepare_messages(
        self,
        system_prompt: str,
        user_message: str,
        *,
        history: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build OpenAI messages with a byte-stable system prompt and single Turn-1 context."""
        return _build_messages(system_prompt, self.context, user_message, history)

    def recall(
        self,
        query: str,
        *,
        limit: int = 8,
        max_chars: int = 3000,
        layer: SearchLayer | str = "all",
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 0,
    ) -> str:
        """Single-pass compact memory recall block for 1-round low-token answers."""
        return self._mem.recall(
            query,
            self.scope,
            limit=limit,
            max_chars=max_chars,
            layer=layer,
            after=after,
            before=before,
            context_window=context_window,
        )

    def prepare_recall_messages(
        self,
        system_prompt: str,
        user_message: str,
        *,
        history: list[dict[str, Any]] | None = None,
        limit: int = 8,
        max_chars: int = 3000,
        layer: SearchLayer | str = "all",
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 0,
    ) -> list[dict[str, Any]]:
        """Build 1-round messages keeping system_prompt frozen and injecting recall on user turn."""
        recalled = self.recall(
            user_message,
            limit=limit,
            max_chars=max_chars,
            layer=layer,
            after=after,
            before=before,
            context_window=context_window,
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in history or []:
            messages.append(dict(msg))
        user_content = f"{recalled}\n\n{user_message}" if recalled else user_message
        messages.append({"role": "user", "content": user_content})
        return messages

    def handle_tool_call(self, name: str, args: dict[str, Any] | str) -> str:
        """Dispatch a tool call under this session's scope and capture it for record_turn()."""
        result = self._mem.handle_tool_call(name, args, self.scope)
        self._turn_tool_calls.append(
            {
                "name": name,
                "args": _parse_args_dict(args),
                "result": result,
            }
        )
        return result

    def scrubber(self) -> StreamingContextScrubber:
        """Return a fresh StreamingContextScrubber for streaming assistant output."""
        return self._mem.scrubber()

    def scrub_output(self, text: str) -> str:
        """Strip any leaked ``<memory-context>`` block from completed assistant text."""
        return self._mem.scrub_output(text)

    def record_turn(
        self,
        user_message: str,
        assistant_message: str,
        *,
        tool_calls: list[dict[str, Any]] | None = None,
        status: EpisodeStatus = "success",
        verified: bool = False,
        rejected: bool = False,
        feedback_note: str | None = None,
        source: EpisodeSource = "interactive",
        parent_session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Episode:
        """Log the completed turn using captured tool calls unless explicitly overridden."""
        calls = tool_calls if tool_calls is not None else list(self._turn_tool_calls)
        self._turn_tool_calls.clear()
        return self._mem.log_turn(
            self.scope,
            user_message,
            assistant_message,
            tool_calls=calls or None,
            status=status,
            verified=verified,
            rejected=rejected,
            feedback_note=feedback_note,
            source=source,
            parent_session_id=parent_session_id,
            metadata=metadata,
        )

    def fetch(self, path: str, *, include_archived: bool = False) -> DerivedFile:
        return self._mem.fetch(path, self.scope, include_archived=include_archived)

    def add(
        self,
        path: str,
        content: str,
        *,
        summary: str = "",
        title: str = "",
        kind: FileKind = "note",
        pinned: bool = False,
    ) -> DerivedFile:
        return self._mem.add(
            path,
            content,
            self.scope,
            summary=summary,
            title=title,
            kind=kind,
            pinned=pinned,
        )

    def update(
        self,
        path: str,
        *,
        content: str | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
        summary: str | None = None,
    ) -> DerivedFile:
        return self._mem.update(
            path,
            self.scope,
            content=content,
            old_text=old_text,
            new_text=new_text,
            summary=summary,
        )

    def load_recipe(self, slug: str) -> str:
        return self._mem.load_recipe(slug, self.scope)

    def search(
        self,
        query: str,
        *,
        layer: SearchLayer | str = "all",
        limit: int = 5,
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 1,
    ) -> list[SearchHit]:
        return self._mem.search(
            query,
            self.scope,
            layer=layer,
            limit=limit,
            after=after,
            before=before,
            context_window=context_window,
        )


class AsyncMemorySession:
    """Async scoped session wrapper returned by ``AsyncDreamMem.session()``."""

    def __init__(
        self,
        amem: AsyncDreamMem,
        *,
        user_id: str | None = None,
        org_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        freeze: bool = True,
        include_memory_index: bool = True,
        include_recipes: bool = True,
        include_writes: bool = True,
    ) -> None:
        self._amem = amem
        self.session_id = session_id or new_id()
        self.scope = Scope(
            org_id=org_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=self.session_id,
        )
        self._freeze = freeze
        self._include_memory_index = include_memory_index
        self._include_recipes = include_recipes
        self._include_writes = include_writes
        self._turn_tool_calls: list[dict[str, Any]] = []
        self._closed = False

    async def __aenter__(self) -> AsyncMemorySession:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release the frozen Turn-1 snapshot held for this session."""
        if not self._closed:
            await self._amem.unfreeze_session(self.session_id)
            self._closed = True

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        return self._amem.get_tool_schemas(
            include_writes=self._include_writes,
            include_recipes=self._include_recipes,
        )

    async def get_context(self) -> str:
        return await self._amem.build_turn_context(
            self.scope,
            session_id=self.session_id,
            freeze=self._freeze,
            include_memory_index=self._include_memory_index,
            include_recipes=self._include_recipes,
        )

    async def prepare_messages(
        self,
        system_prompt: str,
        user_message: str,
        *,
        history: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        ctx = await self.get_context()
        return _build_messages(system_prompt, ctx, user_message, history)

    async def recall(
        self,
        query: str,
        *,
        limit: int = 8,
        max_chars: int = 3000,
        layer: SearchLayer | str = "all",
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 0,
    ) -> str:
        return await self._amem.recall(
            query,
            self.scope,
            limit=limit,
            max_chars=max_chars,
            layer=layer,
            after=after,
            before=before,
            context_window=context_window,
        )

    async def prepare_recall_messages(
        self,
        system_prompt: str,
        user_message: str,
        *,
        history: list[dict[str, Any]] | None = None,
        limit: int = 8,
        max_chars: int = 3000,
        layer: SearchLayer | str = "all",
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 0,
    ) -> list[dict[str, Any]]:
        recalled = await self.recall(
            user_message,
            limit=limit,
            max_chars=max_chars,
            layer=layer,
            after=after,
            before=before,
            context_window=context_window,
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in history or []:
            messages.append(dict(msg))
        user_content = f"{recalled}\n\n{user_message}" if recalled else user_message
        messages.append({"role": "user", "content": user_content})
        return messages

    async def handle_tool_call(self, name: str, args: dict[str, Any] | str) -> str:
        result = await self._amem.handle_tool_call(name, args, self.scope)
        self._turn_tool_calls.append(
            {
                "name": name,
                "args": _parse_args_dict(args),
                "result": result,
            }
        )
        return result

    def scrubber(self) -> StreamingContextScrubber:
        return self._amem.scrubber()

    def scrub_output(self, text: str) -> str:
        return self._amem.scrub_output(text)

    async def record_turn(
        self,
        user_message: str,
        assistant_message: str,
        *,
        tool_calls: list[dict[str, Any]] | None = None,
        status: EpisodeStatus = "success",
        verified: bool = False,
        rejected: bool = False,
        feedback_note: str | None = None,
        source: EpisodeSource = "interactive",
        parent_session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Episode:
        calls = tool_calls if tool_calls is not None else list(self._turn_tool_calls)
        self._turn_tool_calls.clear()
        return await self._amem.log_turn(
            self.scope,
            user_message,
            assistant_message,
            tool_calls=calls or None,
            status=status,
            verified=verified,
            rejected=rejected,
            feedback_note=feedback_note,
            source=source,
            parent_session_id=parent_session_id,
            metadata=metadata,
        )

    async def fetch(self, path: str, *, include_archived: bool = False) -> DerivedFile:
        return await self._amem.fetch(path, self.scope, include_archived=include_archived)

    async def add(
        self,
        path: str,
        content: str,
        *,
        summary: str = "",
        title: str = "",
        kind: FileKind = "note",
        pinned: bool = False,
    ) -> DerivedFile:
        return await self._amem.add(
            path,
            content,
            self.scope,
            summary=summary,
            title=title,
            kind=kind,
            pinned=pinned,
        )

    async def load_recipe(self, slug: str) -> str:
        return await self._amem.load_recipe(slug, self.scope)

    async def search(
        self,
        query: str,
        *,
        layer: SearchLayer | str = "all",
        limit: int = 5,
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 1,
    ) -> list[SearchHit]:
        return await self._amem.search(
            query,
            self.scope,
            layer=layer,
            limit=limit,
            after=after,
            before=before,
            context_window=context_window,
        )
