"""Shared pytest fixtures and deterministic MockLLMClient for dream-mem tests."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from dream_mem import DreamMem, DreamMemConfig, LLMMessage, LLMResponse, StorageConfig
from dream_mem.storage.sqlite import SQLiteBackend


class MockLLMClient:
    """Deterministic LLMClient recording calls and dispatching scripted JSON responses."""

    def __init__(
        self,
        handler: Callable[[list[LLMMessage], bool], dict[str, Any] | str] | None = None,
    ) -> None:
        self._handler = handler
        self.calls: list[tuple[list[LLMMessage], bool]] = []
        self.closed = False

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls.append((messages, json_mode))
        if self._handler is not None:
            result = self._handler(messages, json_mode)
            content = result if isinstance(result, str) else json.dumps(result)
            return LLMResponse(content=content, prompt_tokens=100, completion_tokens=40)
        return LLMResponse(content="{}", prompt_tokens=10, completion_tokens=5)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "dream_mem_test.db"


@pytest.fixture
def backend(tmp_db_path: Path) -> Iterator[SQLiteBackend]:
    store = SQLiteBackend(tmp_db_path)
    try:
        yield store
    finally:
        store.close()


@pytest.fixture
def mem(tmp_db_path: Path) -> Iterator[DreamMem]:
    config = DreamMemConfig(storage=StorageConfig(db_path=tmp_db_path))
    instance = DreamMem(config=config)
    try:
        yield instance
    finally:
        instance.close()
