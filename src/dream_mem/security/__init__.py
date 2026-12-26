"""Security primitives: threat scanning, secret redaction, and context fencing."""

from dream_mem.security.fencing import (
    CLOSE_TAG,
    OPEN_TAG,
    StreamingContextScrubber,
    build_memory_context_block,
    fence_recalled_context,
    sanitize_context,
)
from dream_mem.security.redactor import SecretRedactor
from dream_mem.security.threats import ThreatMatch, ThreatScanner

__all__ = [
    "CLOSE_TAG",
    "OPEN_TAG",
    "SecretRedactor",
    "StreamingContextScrubber",
    "ThreatMatch",
    "ThreatScanner",
    "build_memory_context_block",
    "fence_recalled_context",
    "sanitize_context",
]
