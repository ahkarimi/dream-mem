"""Virtual filesystem over derived markdown memory with strict scope ACLs and versioning."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from dream_mem.config import SecurityConfig
from dream_mem.exceptions import InvalidPathError, PatchError, ScopeViolationError
from dream_mem.models import (
    DerivedFile,
    FileKind,
    FileRevision,
    MemoryTier,
    Scope,
    utc_now,
)
from dream_mem.security.redactor import SecretRedactor
from dream_mem.security.threats import ThreatScanner
from dream_mem.storage.base import StorageBackend
from dream_mem.storage.cache import TTLCache

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MATCH_FOLD = str.maketrans(
    {
        **dict.fromkeys('"`\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f', "'"),
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
    }
)
_TIER_LABELS: tuple[tuple[MemoryTier, str], ...] = (
    ("global", "Global"),
    ("org", "Organization"),
    ("user", "User"),
    ("agent", "Agent"),
)


def normalize_path(path: str) -> str:
    """Normalize a virtual-filesystem path and reject traversal or illegal segments."""
    if not path or any(ord(ch) < 32 for ch in path):
        raise InvalidPathError(f"Invalid virtual path: {path!r}")
    raw = path.strip().replace("\\", "/")
    if not raw.startswith("/"):
        raw = f"/{raw}"
    segments = [seg for seg in raw.split("/") if seg]
    if not segments:
        raise InvalidPathError("Virtual path cannot be empty or root '/'")
    for seg in segments:
        if seg in {".", ".."} or not _SEGMENT_RE.match(seg):
            raise InvalidPathError(f"Invalid path segment {seg!r} in {path!r}")
    return "/" + "/".join(segments)


def classify_path(path: str) -> tuple[MemoryTier, str]:
    """Return ``(scope_tier, owner_id)`` for a normalized virtual path."""
    norm = normalize_path(path)
    parts = [seg for seg in norm.split("/") if seg]
    root = parts[0]
    if root == "global":
        if len(parts) < 2:
            raise InvalidPathError(f"Global path must include a filename: {norm!r}")
        return "global", "global"
    if root == "tenants":
        if len(parts) < 5 or parts[2] != "users":
            raise InvalidPathError(
                f"Tenant user path must be /tenants/<org_id>/users/<user_id>/<file>: {norm!r}"
            )
        return "user", f"{parts[1]}/{parts[3]}"
    if root == "orgs":
        if len(parts) < 3:
            raise InvalidPathError(f"Org path must be /orgs/<org_id>/<file>: {norm!r}")
        return "org", parts[1]
    if root == "users":
        if len(parts) < 3:
            raise InvalidPathError(f"User path must be /users/<user_id>/<file>: {norm!r}")
        return "user", parts[1]
    if root == "agents":
        if len(parts) < 3:
            raise InvalidPathError(f"Agent path must be /agents/<agent_id>/<file>: {norm!r}")
        return "agent", parts[1]
    raise InvalidPathError(
        "Path must start with /global/, /orgs/<id>/, /tenants/<org>/users/<id>/, "
        f"/users/<id>/, or /agents/<id>/: {norm!r}"
    )


def scope_for_owner(scope_tier: MemoryTier, owner_id: str) -> Scope:
    """Build a canonical Scope for a classified ``(scope_tier, owner_id)`` pair."""
    if scope_tier == "global":
        return Scope()
    if scope_tier == "org":
        return Scope(org_id=owner_id)
    if scope_tier == "agent":
        return Scope(agent_id=owner_id)
    if "/" in owner_id:
        org_id, user_id = owner_id.split("/", 1)
        return Scope(org_id=org_id, user_id=user_id)
    return Scope(user_id=owner_id)


def _normalize_for_match(text: str) -> str:
    return " ".join(text.replace("\\n", " ").translate(_MATCH_FOLD).split())


def _span_occurrences(text: str, span: str) -> int:
    if not span:
        return 0
    return sum(1 for i in range(len(text) - len(span) + 1) if text.startswith(span, i))


def _apply_unique_patch(content: str, old_text: str, new_text: str) -> str:
    if not old_text:
        raise PatchError("no_match", "old_text must be non-empty")
    count = _span_occurrences(content, old_text)
    if count > 1:
        raise PatchError(
            "ambiguous",
            f"'{old_text}' appears {count} times in the file; include more surrounding context.",
        )
    if count == 1:
        patched = content.replace(old_text, new_text, 1)
    else:
        # Fallback: typography- and whitespace-folded unique line-span search.
        needle = _normalize_for_match(old_text)
        if not any(ch.isalnum() for ch in needle):
            raise PatchError("no_match", f"No match found for {old_text!r}")
        lines = content.splitlines(keepends=True)
        matches: list[tuple[int, int]] = []
        target_line_count = max(1, old_text.count("\n") + 1)
        for start in range(len(lines)):
            for end in range(start + 1, min(len(lines), start + target_line_count + 2) + 1):
                candidate = "".join(lines[start:end])
                if _normalize_for_match(candidate) == needle:
                    matches.append((start, end))
        if len(matches) == 0:
            raise PatchError("no_match", f"No match found for {old_text!r}")
        if len(matches) > 1:
            raise PatchError(
                "ambiguous",
                f"Typography-normalized match for {old_text!r} is ambiguous "
                f"({len(matches)} spans).",
            )
        start, end = matches[0]
        trailing_nl = "\n" if lines[end - 1].endswith("\n") and not new_text.endswith("\n") else ""
        patched = "".join(lines[:start]) + new_text + trailing_nl + "".join(lines[end:])
    if patched == content:
        raise PatchError("noop", "Patch made no change to the file content")
    return patched


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class VirtualFS:
    """Scoped virtual filesystem for derived markdown memory and deterministic memory.md maps."""

    def __init__(
        self,
        backend: StorageBackend,
        cache: TTLCache[str, str],
        security_config: SecurityConfig,
        *,
        scanner: ThreatScanner | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self._backend = backend
        self._cache = cache
        self._security = security_config
        self._scanner = scanner or ThreatScanner()
        self._redactor = redactor or SecretRedactor()

    def can_read(self, path: str, scope: Scope) -> bool:
        """Return True when *scope* is permitted to read *path*."""
        norm = normalize_path(path)
        classify_path(norm)
        prefixes = scope.readable_prefixes(
            strict_org_user_isolation=self._security.strict_org_user_isolation
        )
        return any(norm.startswith(prefix) for prefix in prefixes)

    def can_write(self, path: str, scope: Scope, *, elevated: bool = False) -> bool:
        """Return True when *scope* (with optional *elevated* privilege) may write *path*."""
        norm = normalize_path(path)
        tier, owner_id = classify_path(norm)
        if elevated:
            if tier == "global":
                return True
            if tier == "org":
                return scope.org_id is None or scope.org_id == owner_id
            if tier == "user":
                if "/" in owner_id:
                    org_owner, user_owner = owner_id.split("/", 1)
                    org_ok = scope.org_id is None or scope.org_id == org_owner
                    user_ok = scope.user_id is None or scope.user_id == user_owner
                    return org_ok and user_ok
                return scope.user_id is None or scope.user_id == owner_id
            return scope.agent_id is None or scope.agent_id == owner_id
        prefixes = scope.writable_prefixes(
            strict_org_user_isolation=self._security.strict_org_user_isolation
        )
        return any(norm.startswith(prefix) for prefix in prefixes)

    def _assert_read(self, path: str, scope: Scope) -> str:
        norm = normalize_path(path)
        if not self.can_read(norm, scope):
            raise ScopeViolationError(f"Scope is not allowed to read {norm!r}")
        return norm

    def _assert_write(
        self, path: str, scope: Scope, *, elevated: bool
    ) -> tuple[str, MemoryTier, str]:
        norm = normalize_path(path)
        tier, owner_id = classify_path(norm)
        if not self.can_write(norm, scope, elevated=elevated):
            raise ScopeViolationError(
                f"Scope is not allowed to write {norm!r} (tier={tier}, elevated={elevated})"
            )
        return norm, tier, owner_id

    def _prepare_content(self, content: str) -> str:
        cleaned = (
            self._redactor.redact_text(content)
            if self._security.enable_secret_redaction
            else content
        )
        if self._security.enable_threat_scan:
            self._scanner.assert_safe(cleaned, scope="strict")
        return cleaned

    def read(
        self,
        path: str,
        scope: Scope,
        *,
        record_access: bool = True,
        include_archived: bool = False,
    ) -> DerivedFile:
        """Fetch an active derived file (or archived when include_archived=True)."""
        norm = self._assert_read(path, scope)
        file = self._backend.get_file(norm)
        if file is None or (file.status == "archived" and not include_archived):
            raise FileNotFoundError(f"Derived memory file not found: {norm}")
        if self._security.enable_threat_scan:
            self._scanner.assert_safe(file.content, scope="context")
        if record_access:
            self._backend.record_file_access(norm, utc_now())
        max_chars = self._security.read_max_content_chars
        if len(file.content) > max_chars:
            truncated = file.content[: max(0, max_chars - 16)].rstrip() + "... [truncated]"
            return file.model_copy(update={"content": truncated})
        return file

    def write(
        self,
        path: str,
        content: str,
        scope: Scope,
        *,
        summary: str = "",
        title: str = "",
        kind: FileKind = "note",
        pinned: bool = False,
        actor: str = "agent",
        reason: str = "write",
        elevated: bool = False,
    ) -> DerivedFile:
        """Create or replace a derived file with threat scanning, redaction, and versioning."""
        norm, tier, owner_id = self._assert_write(path, scope, elevated=elevated)
        cleaned = self._prepare_content(content)
        clean_summary = self._prepare_content(summary) if summary else ""
        clean_title = title.strip() or norm.rsplit("/", 1)[-1].removesuffix(".md")
        file = DerivedFile(
            path=norm,
            scope_tier=tier,
            owner_id=owner_id,
            kind=kind,
            title=clean_title,
            summary=clean_summary,
            content=cleaned,
            content_hash=_content_hash(cleaned),
            pinned=pinned,
            status="active",
        )
        saved = self._backend.put_file(file, actor=actor, reason=reason)
        self._cache.invalidate_prefix("index:")
        return saved

    def patch(
        self,
        path: str,
        old_text: str,
        new_text: str,
        scope: Scope,
        *,
        summary: str | None = None,
        actor: str = "agent",
        reason: str = "patch",
        elevated: bool = False,
    ) -> DerivedFile:
        """Apply a unique single-span edit to an existing derived file."""
        norm, _tier, _owner_id = self._assert_write(path, scope, elevated=elevated)
        existing = self._backend.get_file(norm)
        if existing is None or existing.status == "archived":
            raise FileNotFoundError(f"Derived memory file not found: {norm}")
        patched_content = _apply_unique_patch(existing.content, old_text, new_text)
        cleaned = self._prepare_content(patched_content)
        next_summary = (
            self._prepare_content(summary) if summary is not None else existing.summary
        )
        updated = existing.model_copy(
            update={
                "content": cleaned,
                "summary": next_summary,
                "content_hash": _content_hash(cleaned),
                "status": "active",
            }
        )
        saved = self._backend.put_file(updated, actor=actor, reason=reason)
        self._cache.invalidate_prefix("index:")
        return saved

    def delete(
        self,
        path: str,
        scope: Scope,
        *,
        actor: str = "agent",
        reason: str = "archive",
        elevated: bool = False,
    ) -> bool:
        """Soft-archive a derived file if permitted by ACL."""
        norm, _tier, _owner_id = self._assert_write(path, scope, elevated=elevated)
        removed = self._backend.delete_file(norm, actor=actor, reason=reason)
        if removed:
            self._cache.invalidate_prefix("index:")
        return removed

    def list_revisions(self, path: str, scope: Scope, *, limit: int = 20) -> list[FileRevision]:
        """Return version history for a readable derived file."""
        norm = self._assert_read(path, scope)
        return self._backend.list_revisions(norm, limit=limit)

    def rollback(
        self,
        path: str,
        version: int,
        scope: Scope,
        *,
        actor: str = "admin",
        reason: str = "rollback",
        elevated: bool = True,
    ) -> DerivedFile:
        """Restore a previous revision of *path* as a new current version."""
        norm, _tier, _owner_id = self._assert_write(path, scope, elevated=elevated)
        restored = self._backend.restore_revision(norm, version, actor=actor, reason=reason)
        self._cache.invalidate_prefix("index:")
        return restored

    def render_memory_index(self, scope: Scope, *, use_cache: bool = True) -> str:
        """Render a deterministic, bounded, timestamp-free memory.md map for *scope*."""
        cache_key = f"index:{scope.cache_key()}"
        if use_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached
        prefixes = scope.readable_prefixes(
            strict_org_user_isolation=self._security.strict_org_user_isolation
        )
        files = self._backend.list_files(prefixes=prefixes, status="active")
        grouped: dict[MemoryTier, list[DerivedFile]] = defaultdict(list)
        total_entries = 0
        for file in files:
            if file.kind == "index":
                continue
            grouped[file.scope_tier].append(file)
            total_entries += 1
        if not grouped:
            return ""
        header = (
            "MEMORY INDEX (summary of distilled notes — call fetch_memory(path) to read a "
            "file, or search_memory(query) if a file doesn't answer the question or before "
            "stating information is absent):"
        )
        footer = "END MEMORY INDEX"
        budget = self._security.menu_max_chars
        lines: list[str] = [header]
        # Reserve space for footer and optional overflow hint line.
        used = len(header) + len(footer) + 64
        shown = 0
        truncated = False
        for tier, label in _TIER_LABELS:
            entries = sorted(
                grouped.get(tier, []), key=lambda f: (not f.pinned, f.path)
            )
            if not entries:
                continue
            tier_header = f"## {label}"
            added_header = False
            for entry in entries:
                desc = entry.summary or entry.title or "(no summary)"
                desc = " ".join(desc.split())
                if len(desc) > 120:
                    desc = desc[:117].rstrip() + "..."
                line = f"- {entry.path} — {desc}"
                extra_cost = len(line) + 1 + (0 if added_header else len(tier_header) + 1)
                if used + extra_cost > budget:
                    truncated = True
                    break
                if not added_header:
                    lines.append(tier_header)
                    used += len(tier_header) + 1
                    added_header = True
                lines.append(line)
                used += len(line) + 1
                shown += 1
            if truncated:
                break
        if truncated:
            remaining = max(1, total_entries - shown)
            lines.append(f"- ... ({remaining} more files; call search_memory)")
        lines.append(footer)
        rendered = "\n".join(lines)
        if use_cache:
            self._cache.set(cache_key, rendered)
        return rendered

    def rebuild_index(self, scope: Scope, *, actor: str = "dreamer") -> DerivedFile | None:
        """Persist or refresh the canonical memory.md index file for *scope*."""
        rendered = self.render_memory_index(scope, use_cache=False)
        if not rendered:
            return None
        if scope.user_id:
            if self._security.strict_org_user_isolation and scope.org_id:
                target = scope.user_path("memory.md")
            else:
                target = f"/users/{scope.user_id}/memory.md"
        elif scope.org_id:
            target = f"/orgs/{scope.org_id}/memory.md"
        else:
            target = "/global/memory.md"
        existing = self._backend.get_file(target)
        if existing is not None and existing.content == rendered:
            return existing
        tier, owner_id = classify_path(target)
        index_file = DerivedFile(
            path=target,
            scope_tier=tier,
            owner_id=owner_id,
            kind="index",
            title="memory.md",
            summary="Auto-generated directory of derived memory files.",
            content=rendered,
            content_hash=_content_hash(rendered),
            pinned=True,
            status="active",
        )
        saved = self._backend.put_file(index_file, actor=actor, reason="rebuild_index")
        self._cache.invalidate_prefix("index:")
        return saved
