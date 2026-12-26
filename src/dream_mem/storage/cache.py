"""Thread-safe in-memory TTL cache for O(1) recipe and index lookups."""

from __future__ import annotations

import threading
import time
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class TTLCache(Generic[K, V]):
    """Simple bounded-lifetime key-value cache backed by monotonic time."""

    def __init__(self, ttl_seconds: float = 60.0) -> None:
        self._ttl_seconds = max(0.0, ttl_seconds)
        self._entries: dict[K, tuple[float, V]] = {}
        self._lock = threading.RLock()

    def get(self, key: K) -> V | None:
        """Return cached value if present and unexpired, else None."""
        if self._ttl_seconds <= 0.0:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._entries[key]
                return None
            return value

    def set(self, key: K, value: V) -> None:
        """Store *value* under *key* with the configured TTL."""
        if self._ttl_seconds <= 0.0:
            return
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._entries[key] = (expires_at, value)

    def invalidate(self, key: K) -> None:
        """Remove a single key from the cache if present."""
        with self._lock:
            self._entries.pop(key, None)

    def invalidate_prefix(self, prefix: str) -> None:
        """Remove all string keys starting with *prefix*."""
        with self._lock:
            to_delete = [
                key
                for key in self._entries
                if isinstance(key, str) and key.startswith(prefix)
            ]
            for key in to_delete:
                del self._entries[key]

    def clear(self) -> None:
        """Drop all cached entries."""
        with self._lock:
            self._entries.clear()
