"""Optional opt-in embedding protocol and OpenAI-compatible HTTP embedder."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Protocol, runtime_checkable

import httpx

from dream_mem.config import EmbeddingConfig
from dream_mem.exceptions import LLMClientError

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


@runtime_checkable
class Embedder(Protocol):
    """Minimal protocol for optional semantic/hybrid search over derived and episodic memory."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string, preserving order."""
        ...

    def close(self) -> None:
        """Release any underlying HTTP connections."""
        ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute pure-Python cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class OpenAICompatEmbedder:
    """Calls any OpenAI-compatible ``/embeddings`` endpoint (OpenAI, Ollama, vLLM, LiteLLM)."""

    def __init__(
        self,
        config: EmbeddingConfig,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self._endpoint = f"{config.base_url.rstrip('/')}/embeddings"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._client = httpx.Client(
            timeout=config.timeout_seconds,
            headers=headers,
            transport=transport,
        )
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

    def __enter__(self) -> OpenAICompatEmbedder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx client."""
        self._client.close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for *texts* with exponential backoff on retries."""
        if not texts:
            return []
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": texts,
        }
        if self.config.extra_body:
            for key, value in self.config.extra_body.items():
                if key not in {"model", "input"}:
                    payload[key] = value
        last_error = ""
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            self._pace()
            try:
                response = self._client.post(self._endpoint, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"HTTP error calling {self._endpoint}: {exc}"
                if attempt < attempts - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise LLMClientError(last_error) from exc

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < attempts - 1:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                time.sleep(0.5 * (2**attempt))
                continue

            if response.status_code >= 400:
                raise LLMClientError(
                    f"Embedding request failed with HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )

            try:
                data = response.json()
                items = sorted(data["data"], key=lambda item: int(item.get("index", 0)))
                vectors = [[float(v) for v in item["embedding"]] for item in items]
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise LLMClientError(f"Malformed embeddings response: {exc}") from exc

            if len(vectors) != len(texts):
                raise LLMClientError(
                    f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}"
                )
            return vectors

        raise LLMClientError(last_error or "Embedding request exhausted retries")
