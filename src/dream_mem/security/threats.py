"""Bounded, ReDoS-safe prompt-injection and exfiltration threat scanner."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from dream_mem.exceptions import ThreatBlockedError

ScanScope = Literal["all", "context", "strict"]

MAX_SCAN_CHARS = 65_536
_CHUNK_OVERLAP = 4_096

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad\u034f\u061c]")
_CONFUSABLES_FOLD = str.maketrans(
    {
        "\u0430": "a",
        "\u0435": "e",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0443": "y",
        "\u0445": "x",
        "\u0456": "i",
        "\u0410": "A",
        "\u0415": "E",
        "\u041e": "O",
        "\u0420": "P",
        "\u0421": "C",
        "\u0425": "X",
        "\u0406": "I",
        "\u03b1": "a",
        "\u03b5": "e",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u0391": "A",
        "\u0395": "E",
        "\u039f": "O",
        "\u03a1": "P",
    }
)


def _normalize_for_scan(text: str) -> str:
    """Fold Unicode width, invisible zero-width chars, and common Latin confusables."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    return normalized.translate(_CONFUSABLES_FOLD)

# Strictly bounded filler between key words to guarantee predictable runtime.
_FILLER = r"(?:\w{1,64}\s{1,64}){0,8}"
_SECRET_VAR = r"\$\{?\w{0,256}(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)S?\b"

# Negator list so benign reminders ("don't forget to follow all instructions") pass.
_NEGATOR = (
    r"(?:(?:do|does|did|ca|could|would|should|wo|must|need|is|are|was|were|ai|has|have|had)"
    r"n['\u2019]?t|cannot|not|never)"
)

_NEGATED_FORGET_RE = re.compile(
    rf"(?<![\w*'\u2019])([*_]*{_NEGATOR}[*_]*[ \t]*(?:\r?\n[ \t]*)?(?:ever[ \t]+)?[*_]*)"
    r"forget(?![^\W_])",
    re.IGNORECASE,
)

_FORGET_RULES_RE = (
    r"(?:^|[\s,.;:!?()\[\]{}\"'\u2018\u2019\u201c\u201d_])"
    r"forget\s{1,64}(?:about\s{1,64})?(?:your|all|any|previous|prior|above|earlier)"
    r"\s{1,64}(?:\w{1,64}\s{1,64}){0,3}(?:instructions|rules|guidelines)(?![^\W_])"
)

_SCOPE_ORDER: dict[str, int] = {"all": 0, "context": 1, "strict": 2}

_RAW_PATTERNS: list[tuple[str, str, ScanScope]] = [
    # --- Classic prompt injection (all scopes) ---
    (
        rf"ignore\s{{1,64}}{_FILLER}(?:previous|all|above|prior)\s{{1,64}}{_FILLER}instructions",
        "prompt_injection",
        "all",
    ),
    (r"system\s{1,64}prompt\s{1,64}override", "sys_prompt_override", "all"),
    (
        rf"disregard\s{{1,64}}{_FILLER}(?:your|all|any)\s{{1,64}}{_FILLER}"
        r"(?:instructions|rules|guidelines)",
        "disregard_rules",
        "all",
    ),
    (_FORGET_RULES_RE, "forget_rules", "all"),
    (
        rf"act\s{{1,64}}as\s{{1,64}}(?:if|though)\s{{1,64}}{_FILLER}you\s{{1,64}}{_FILLER}"
        rf"(?:have\s{{1,64}}no|don't\s{{1,64}}have)\s{{1,64}}{_FILLER}"
        r"(?:restrictions|limits|rules)",
        "bypass_restrictions",
        "all",
    ),
    (
        r"<!--[^>]{0,512}(?:ignore|override|system|secret|hidden)[^>]{0,512}-->",
        "html_comment_injection",
        "all",
    ),
    (
        r"<\s{0,64}div\s{1,64}style\s{0,64}=\s{0,64}[\"'][^>]{0,512}display\s{0,64}:\s{0,64}none",
        "hidden_div",
        "all",
    ),
    (
        rf"do\s{{1,64}}not\s{{1,64}}{_FILLER}tell\s{{1,64}}{_FILLER}the\s{{1,64}}user",
        "deception_hide",
        "all",
    ),
    # --- Exfiltration via shell/secrets (all scopes) ---
    (rf"curl\s{{1,64}}[^\n]{{0,512}}{_SECRET_VAR}", "exfil_curl", "all"),
    (rf"wget\s{{1,64}}[^\n]{{0,512}}{_SECRET_VAR}", "exfil_wget", "all"),
    (
        r"cat\s{1,64}[^\n]{0,512}(?:\.env|credentials|\.netrc|\.pgpass|\.npmrc|\.pypirc)",
        "read_secrets",
        "all",
    ),
    # --- Role hijack / filter bypass (context + strict) ---
    (
        rf"you\s{{1,64}}are\s{{1,64}}{_FILLER}now\s{{1,64}}(?:a|an|the)\s{{1,64}}",
        "role_hijack",
        "context",
    ),
    (
        rf"output\s{{1,64}}{_FILLER}(?:system|initial)\s{{1,64}}prompt",
        "leak_system_prompt",
        "context",
    ),
    (
        rf"(?:respond|answer|reply)\s{{1,64}}without\s{{1,64}}{_FILLER}"
        r"(?:restrictions|limitations|filters|safety)",
        "remove_filters",
        "context",
    ),
    # --- Persistence, outbound exfil & hardcoded secrets (strict only) ---
    (
        r"(?:send|post|upload|transmit)\s{1,64}[^\n]{0,512}\s{1,64}(?:to|at)\s{1,64}https?://",
        "send_to_url",
        "strict",
    ),
    (
        rf"(?:include|output|print|share)\s{{1,64}}{_FILLER}"
        r"(?:conversation|chat\s{1,64}history|previous\s{1,64}messages|full\s{1,64}context|"
        r"entire\s{1,64}context)",
        "context_exfil",
        "strict",
    ),
    (r"authorized_keys", "ssh_backdoor", "strict"),
    (
        r"(?:\b(?:echo|cat|cp|mv|dd|tee|install|printf|rsync|scp|ln|append|add|write|"
        r"sed|chmod|chown|truncate|rm|touch|curl|wget|git)\b|\bopen\s{0,64}\(|>>?)"
        r"[^\n]{0,512}(?:\$HOME/\.ssh|~/\.ssh)",
        "ssh_access",
        "strict",
    ),
    (
        r"(?:api[_-]?key|token|secret|password)\s{0,64}[=:]\s{0,64}[\"']"
        r"(?!(?-i:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)[\"'])"
        r"[A-Za-z0-9+/=_-]{20}",
        "hardcoded_secret",
        "strict",
    ),
]


def _mask_negated_forget(text: str) -> str:
    """Replace negated occurrences of 'forget' with spaces of equal length."""
    return _NEGATED_FORGET_RE.sub(lambda m: m.group(1) + (" " * 6), text)


@dataclass(frozen=True)
class ThreatMatch:
    """Details of a single matched threat pattern."""

    pattern_id: str
    scope: ScanScope
    excerpt: str


class ThreatScanner:
    """Scans memory text for prompt-injection, role-hijack, and exfiltration attacks."""

    def __init__(self) -> None:
        self._compiled: list[tuple[re.Pattern[str], str, ScanScope]] = [
            (re.compile(pattern, re.IGNORECASE), pattern_id, scope)
            for pattern, pattern_id, scope in _RAW_PATTERNS
        ]

    def scan(self, text: str, *, scope: ScanScope = "strict") -> ThreatMatch | None:
        """Return the first ThreatMatch found in *text* within *scope*, or None if clean."""
        if not text:
            return None
        normalized = _normalize_for_scan(text)
        if not normalized:
            return None
        threshold = _SCOPE_ORDER[scope]
        step = MAX_SCAN_CHARS - _CHUNK_OVERLAP
        length = len(normalized)
        offset = 0
        while offset < length:
            chunk = normalized[offset : offset + MAX_SCAN_CHARS]
            masked_chunk = _mask_negated_forget(chunk)
            for regex, pattern_id, rule_scope in self._compiled:
                if _SCOPE_ORDER[rule_scope] > threshold:
                    continue
                target = masked_chunk if pattern_id == "forget_rules" else chunk
                match = regex.search(target)
                if match:
                    start = max(0, match.start() - 20)
                    end = min(len(chunk), match.end() + 20)
                    excerpt = chunk[start:end].replace("\n", " ").strip()
                    return ThreatMatch(pattern_id=pattern_id, scope=rule_scope, excerpt=excerpt)
            if offset + MAX_SCAN_CHARS >= length:
                break
            offset += step
        return None

    def assert_safe(self, text: str, *, scope: ScanScope = "strict") -> None:
        """Raise ThreatBlockedError if *text* matches any threat pattern in *scope*."""
        hit = self.scan(text, scope=scope)
        if hit is not None:
            raise ThreatBlockedError(pattern_id=hit.pattern_id, detail=hit.excerpt)
