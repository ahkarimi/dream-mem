"""Pluggable LLMClient protocol and JSON response parsing helpers."""

from __future__ import annotations

import json
import re
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel

from dream_mem.exceptions import LLMClientError

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)


class LLMMessage(BaseModel):
    """Chat message passed to an LLMClient."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """Completion payload and token accounting returned by an LLMClient."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


@runtime_checkable
class LLMClient(Protocol):
    """Minimal protocol enabling any LLM provider or test stub to power DreamEngine."""

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate a completion for *messages*."""
        ...

    def close(self) -> None:
        """Release any underlying HTTP connections."""
        ...


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM text, stripping optional markdown code fences."""
    cleaned = text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMClientError(f"LLM did not return a JSON object: {text[:200]!r}") from None
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"Failed to parse JSON object from LLM output: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMClientError(f"Expected JSON object from LLM, got {type(parsed).__name__}")
    return parsed
