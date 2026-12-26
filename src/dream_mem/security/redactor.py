"""Secret redaction utilities for logs, episodic storage, and outbound LLM calls."""

from __future__ import annotations

import re
from typing import Any

_SENSITIVE_DICT_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "secret",
        "secret_key",
        "private_key",
        "access_key",
        "password",
        "passwd",
        "credentials",
        "credential",
        "token",
        "access_token",
        "refresh_token",
        "auth_token",
        "session_token",
        "client_secret",
        "authorization",
        "bearer",
    }
)

_SENSITIVE_KEY_SUFFIXES: tuple[str, ...] = (
    "_password",
    "_secret",
    "_token",
    "_api_key",
    "_apikey",
    "_credential",
    "_credentials",
    "_private_key",
)

_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]{1,40}PRIVATE KEY-----"
    r"[\s\S]{1,16384}?"
    r"-----END [A-Z0-9 ]{1,40}PRIVATE KEY-----"
)
_VENDOR_TOKEN_RE = re.compile(
    r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,256}"
    r"|gh[pousr]_[A-Za-z0-9]{20,256}"
    r"|github_pat_[A-Za-z0-9_]{20,256}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9-]{16,256})\b"
)
_BEARER_RE = re.compile(r"(Bearer\s+)([A-Za-z0-9._~+/=-]{12,512})", re.IGNORECASE)
_DSN_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]{1,20}://[^:/\s@]{1,128}:)([^@/\s]{1,256})(@)"
)
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:api_key|apikey|token|access_token|refresh_token|secret|client_secret|"
    r"password|signature|x-amz-signature)=)([^&\s\"']{1,512})",
    re.IGNORECASE,
)
_KV_SECRET_RE = re.compile(
    r"(\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|refresh[_-]?token|"
    r"client[_-]?secret|password|passwd|auth[_-]?token)\b\s*[:=]\s*[\"']?)"
    r"([A-Za-z0-9._+/=-]{8,256})([\"']?)",
    re.IGNORECASE,
)

_MAX_WALK_DEPTH = 32


def mask_secret(value: str) -> str:
    """Mask a token value, preserving brief affixes only for long tokens."""
    if len(value) < 18:
        return "[REDACTED]"
    return f"{value[:6]}...{value[-4:]}"


def _is_sensitive_key(key: str) -> bool:
    lowered = key.strip().lower()
    return lowered in _SENSITIVE_DICT_KEYS or lowered.endswith(_SENSITIVE_KEY_SUFFIXES)


class SecretRedactor:
    """Redacts API keys, tokens, DSN passwords, PEM keys, and sensitive dict entries."""

    def redact_text(self, text: str) -> str:
        """Return *text* with recognized secrets masked."""
        if not text:
            return text
        out = _PEM_RE.sub("[REDACTED_PRIVATE_KEY]", text)
        out = _DSN_RE.sub(lambda m: f"{m.group(1)}[REDACTED]{m.group(3)}", out)
        out = _QUERY_SECRET_RE.sub(lambda m: f"{m.group(1)}[REDACTED]", out)
        out = _BEARER_RE.sub(lambda m: f"{m.group(1)}{mask_secret(m.group(2))}", out)
        out = _VENDOR_TOKEN_RE.sub(lambda m: mask_secret(m.group(0)), out)
        out = _KV_SECRET_RE.sub(
            lambda m: f"{m.group(1)}{mask_secret(m.group(2))}{m.group(3)}",
            out,
        )
        return out

    def redact_mapping(self, data: Any, *, max_depth: int = _MAX_WALK_DEPTH) -> Any:
        """Recursively redact secrets inside JSON-like dicts, lists, and strings."""
        return self._walk(data, 0, max_depth)

    def _walk(self, node: Any, depth: int, max_depth: int) -> Any:
        if depth > max_depth:
            return "[redacted: nesting limit]"
        if isinstance(node, str):
            return self.redact_text(node)
        if isinstance(node, dict):
            result: dict[Any, Any] = {}
            for key, value in node.items():
                if isinstance(key, str) and _is_sensitive_key(key):
                    result[key] = (
                        mask_secret(value) if isinstance(value, str) else "[REDACTED]"
                    )
                else:
                    result[key] = self._walk(value, depth + 1, max_depth)
            return result
        if isinstance(node, list):
            return [self._walk(item, depth + 1, max_depth) for item in node]
        if isinstance(node, tuple):
            return tuple(self._walk(item, depth + 1, max_depth) for item in node)
        return node
