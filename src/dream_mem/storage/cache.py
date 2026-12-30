"""Thread-safe bounded in-memory TTL+LRU cache for O(1) recipe and index lookups."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")

_MAX_EXPIRY_SWEEP = 16


class TTLCache(Generic[K, V]):
    """Bounded-lifetime and bounded-size LRU cache backed by monotonic time."""

    def __init__(self, ttl_seconds: float = 60.0, *, max_size: int = 2048) -> None:
        self._ttl_seconds = max(0.0, ttl_seconds)
        self._max_size = max(0, max_size)
        self._entries: OrderedDict[K, tuple[float, V]] = OrderedDict()
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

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
            self._entries.move_to_end(key)
            return value

    def set(self, key: K, value: V) -> None:
        """Store *value* under *key* with TTL and LRU eviction when over max_size."""
        if self._ttl_seconds <= 0.0:
            return
        now = time.monotonic()
        expires_at = now + self._ttl_seconds
        with self._lock:
            swept = 0
            while self._entries and swept < _MAX_EXPIRY_SWEEP:
                oldest_key, (oldest_exp, _) = next(iter(self._entries.items()))
                if now >= oldest_exp:
                    self._entries.popitem(last=False)
                    swept += 1
                else:
                    break
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = (expires_at, value)
            if self._max_size > 0:
                while len(self._entries) > self._max_size:
                    self._entries.popitem(last=False)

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
