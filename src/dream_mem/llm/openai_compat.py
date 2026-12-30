"""Lightweight OpenAI-compatible HTTP LLM client built on httpx."""

from __future__ import annotations

import threading
import time
from typing import Any

import httpx

from dream_mem.config import LLMConfig
from dream_mem.exceptions import LLMClientError
from dream_mem.llm.base import LLMMessage, LLMResponse

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class OpenAICompatLLM:
    """Calls any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, Ollama, vLLM)."""

    def __init__(self, config: LLMConfig, *, transport: httpx.BaseTransport | None = None) -> None:
        self.config = config
        self._endpoint = f"{config.base_url.rstrip('/')}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._client = httpx.Client(
            timeout=config.timeout_seconds,
            headers=headers,
            transport=transport,
        )
        self._supports_json_mode = True
        self._pace_lock = threading.Lock()
        self._last_request_mono = 0.0

    def _pace(self) -> None:
        interval = self.config.min_request_interval_seconds
        if interval <= 0.0:
            return
        with self._pace_lock:
            now = time.monotonic()
            wait = interval - (now - self._last_request_mono)
            if self._last_request_mono > 0.0 and wait > 0.0:
                time.sleep(wait)
            self._last_request_mono = time.monotonic()

    def __enter__(self) -> OpenAICompatLLM:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx client."""
        self._client.close()

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request with exponential backoff on transient failures."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if self.config.extra_body:
            for key, value in self.config.extra_body.items():
                if key not in {"model", "messages"}:
                    payload[key] = value
        if json_mode and self._supports_json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_error: str = ""
        attempts = self.config.max_retries + 1
        json_fallback_used = False
        attempt = 0
        while attempt < attempts:
            self._pace()
            try:
                response = self._client.post(self._endpoint, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"HTTP error calling {self._endpoint}: {exc}"
                if attempt < attempts - 1:
                    time.sleep(0.5 * (2**attempt))
                    attempt += 1
                    continue
                raise LLMClientError(last_error) from exc

            if (
                response.status_code in {400, 422}
                and "response_format" in payload
                and not json_fallback_used
            ):
                # Some OpenAI-compatible local backends reject response_format=json_object.
                self._supports_json_mode = False
                payload.pop("response_format", None)
                json_fallback_used = True
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < attempts - 1:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                time.sleep(0.5 * (2**attempt))
                attempt += 1
                continue

            if response.status_code >= 400:
                raise LLMClientError(
                    f"LLM request failed with HTTP {response.status_code}: {response.text[:300]}"
                )

            try:
                data = response.json()
                content = str(data["choices"][0]["message"]["content"] or "")
                usage = data.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                return LLMResponse(
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise LLMClientError(f"Malformed chat completion response: {exc}") from exc

        raise LLMClientError(last_error or "LLM request exhausted retries")
