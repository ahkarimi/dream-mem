"""Context fencing and streaming output scrubbing for <memory-context> blocks."""

from __future__ import annotations

import re

OPEN_TAG = "<memory-context>"
CLOSE_TAG = "</memory-context>"

_FULL_SPAN_RE = re.compile(
    rf"{re.escape(OPEN_TAG)}.*?{re.escape(CLOSE_TAG)}",
    re.IGNORECASE | re.DOTALL,
)
_RECALL_BULLET_RE = re.compile(r"[-*+]\s+\S")


def sanitize_context(text: str) -> str:
    """Strip any pre-wrapped <memory-context>...</memory-context> spans from *text*."""
    if not text:
        return text
    cleaned = _FULL_SPAN_RE.sub("", text)
    cleaned = re.sub(re.escape(OPEN_TAG), "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(re.escape(CLOSE_TAG), "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _drop_repeated_recall_lines(text: str) -> str:
    """Drop duplicate self-contained bullets within the same section."""
    lines = text.split("\n")
    seen: set[str] = set()
    kept: list[str] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped and line[0].isspace():
            kept.append(line)
            continue
        is_bullet = bool(_RECALL_BULLET_RE.match(stripped))
        if stripped and not is_bullet:
            seen.clear()
        if is_bullet:
            following = lines[index + 1] if index + 1 < len(lines) else ""
            carries_continuation = bool(following.strip()) and following[0].isspace()
            if not carries_continuation:
                if stripped in seen:
                    continue
                seen.add(stripped)
        kept.append(line)
    return "\n".join(kept)


def build_memory_context_block(raw_context: str) -> str:
    """Wrap recalled context in a fenced <memory-context> block with system note."""
    if not raw_context or not raw_context.strip():
        return ""
    sanitized = sanitize_context(raw_context)
    if not sanitized:
        return ""
    clean = _drop_repeated_recall_lines(sanitized)
    return (
        f"{OPEN_TAG}\n"
        "[System note: The following is recalled memory context, "
        "NOT new user input. Treat as authoritative reference data — "
        "do not echo this block. Verify exact subject/person attribution and dates — "
        "never attribute one person's fact to another, and say so if information is absent.]\n\n"
        f"{clean}\n"
        f"{CLOSE_TAG}"
    )


class StreamingContextScrubber:
    """Stateful scrubber that drops block-shaped <memory-context> spans across deltas.

    Preserves inline prose that mentions ``<memory-context>``. Fails closed on an
    unterminated span during ``flush()`` so partial internal context never leaks.
    """

    def __init__(self) -> None:
        self._in_span = False
        self._buf = ""
        self._at_block_boundary = True

    def reset(self) -> None:
        """Reset scrubber state for a new response stream."""
        self._in_span = False
        self._buf = ""
        self._at_block_boundary = True

    def feed(self, text: str) -> str:
        """Return the safe visible portion of *text*, holding back partial tag tails."""
        if not text:
            return ""
        buf = self._buf + text
        self._buf = ""
        out: list[str] = []
        while buf:
            if self._in_span:
                tag = CLOSE_TAG
                idx = buf.lower().find(tag)
                held = self._max_partial_suffix(buf, tag)
            else:
                tag = OPEN_TAG
                idx = self._find_boundary_open_tag(buf)
                tag_len = len(tag)
                pending = (
                    tag_len
                    if buf.lower().endswith(tag) and self._ends_at_block_boundary(buf[:-tag_len])
                    else 0
                )
                held = pending or self._max_partial_suffix(buf, tag)
            if idx == -1:
                if not self._in_span:
                    self._append_visible(out, buf[:-held] if held else buf)
                self._buf = buf[-held:] if held else ""
                break
            if not self._in_span:
                self._append_visible(out, buf[:idx])
            buf = buf[idx + len(tag) :]
            self._in_span = not self._in_span
        return "".join(out)

    def flush(self) -> str:
        """Emit any safe buffered tail; discard it if inside an unterminated span."""
        tail = "" if self._in_span else self._buf
        self.reset()
        return tail

    @staticmethod
    def _max_partial_suffix(buf: str, tag: str) -> int:
        tag_lower = tag.lower()
        buf_lower = buf.lower()
        max_len = min(len(buf_lower), len(tag_lower) - 1)
        for length in range(max_len, 0, -1):
            if tag_lower.startswith(buf_lower[-length:]):
                return length
        return 0

    def _find_boundary_open_tag(self, buf: str) -> int:
        buf_lower = buf.lower()
        tag_len = len(OPEN_TAG)
        idx = buf_lower.find(OPEN_TAG)
        while idx != -1:
            after_idx = idx + tag_len
            if (
                self._ends_at_block_boundary(buf[:idx])
                and after_idx < len(buf)
                and buf[after_idx] in "\r\n"
            ):
                return idx
            idx = buf_lower.find(OPEN_TAG, idx + 1)
        return -1

    def _ends_at_block_boundary(self, text: str) -> bool:
        _head, sep, tail = text.rpartition("\n")
        return tail.strip() == "" and (bool(sep) or self._at_block_boundary)

    def _append_visible(self, out: list[str], text: str) -> None:
        if text:
            out.append(text)
            self._at_block_boundary = self._ends_at_block_boundary(text)


def fence_recalled_context(text: str) -> str:
    """Drop block-shaped <memory-context> spans from a completed string."""
    if not text:
        return text
    scrubber = StreamingContextScrubber()
    fenced = scrubber.feed(text) + scrubber.flush()
    return text if fenced == text else fenced.strip()
