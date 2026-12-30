"""Core Pydantic v2 domain models for dream-mem."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MemoryTier = Literal["global", "org", "user", "agent"]
TrustLevel = Literal["unverified", "verified", "rejected"]
EpisodeSource = Literal["interactive", "cron", "subagent", "api"]
EpisodeStatus = Literal["success", "error", "partial"]
EventRole = Literal["user", "assistant", "tool", "system"]
EventType = Literal["message", "tool_call", "tool_result", "feedback", "marker"]
FileKind = Literal["index", "note", "profile", "rule", "skill"]
FileStatus = Literal["active", "stale", "archived"]
RecipeStatus = Literal["draft", "verified", "active", "retired"]
MutationAction = Literal["delete_file", "promote_recipe", "update_global", "update_file"]
MutationStatus = Literal["pending", "approved", "rejected"]
SearchLayer = Literal["derived", "episodic", "recipe"]

IDENTITY_KEYS: frozenset[str] = frozenset(
    {"org_id", "user_id", "agent_id", "session_id", "actor_id"}
)

_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def new_id() -> str:
    """Generate a compact random UUID hex identifier."""
    return uuid.uuid4().hex


class Scope(BaseModel):
    """Tenant and session scope governing reads, writes, and episodic isolation."""

    model_config = ConfigDict(frozen=True)

    org_id: str | None = None
    user_id: str | None = None
    agent_id: str | None = None
    session_id: str | None = None

    @field_validator("org_id", "user_id", "agent_id", "session_id")
    @classmethod
    def _validate_identifier(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _ID_RE.match(value) or value in {".", ".."}:
            raise ValueError(
                f"Invalid scope identifier {value!r}: must match ^[A-Za-z0-9._-]{{1,128}}$ "
                "and not be '.' or '..'"
            )
        return value

    def readable_prefixes(self, *, strict_org_user_isolation: bool = False) -> tuple[str, ...]:
        """Return all virtual-filesystem path prefixes visible to this scope."""
        prefixes: list[str] = ["/global/"]
        if self.org_id:
            prefixes.append(f"/orgs/{self.org_id}/")
        if self.org_id and self.user_id:
            prefixes.append(f"/tenants/{self.org_id}/users/{self.user_id}/")
        if self.user_id and not (strict_org_user_isolation and self.org_id):
            prefixes.append(f"/users/{self.user_id}/")
        if self.agent_id:
            prefixes.append(f"/agents/{self.agent_id}/")
        return tuple(prefixes)

    def writable_prefixes(self, *, strict_org_user_isolation: bool = False) -> tuple[str, ...]:
        """Return virtual-filesystem prefixes an unprivileged online agent may write."""
        prefixes: list[str] = []
        if self.org_id and self.user_id:
            prefixes.append(f"/tenants/{self.org_id}/users/{self.user_id}/")
        if self.user_id and not (strict_org_user_isolation and self.org_id):
            prefixes.append(f"/users/{self.user_id}/")
        if self.agent_id:
            prefixes.append(f"/agents/{self.agent_id}/")
        return tuple(prefixes)

    def user_prefix(self) -> str:
        """Return the canonical user prefix, tenant-scoped when org_id is set."""
        if self.user_id is None:
            raise ValueError("Scope.user_id must be set to build a user path prefix")
        if self.org_id:
            return f"/tenants/{self.org_id}/users/{self.user_id}/"
        return f"/users/{self.user_id}/"

    def user_path(self, filename: str) -> str:
        """Build a canonical virtual-filesystem path under this scope's user prefix."""
        clean = filename.lstrip("/")
        if not clean:
            raise ValueError("filename must be non-empty")
        return f"{self.user_prefix()}{clean}"

    def cache_key(self) -> str:
        """Stable key uniquely identifying tenant visibility (excluding session_id)."""
        return (
            f"org={self.org_id or ''}|user={self.user_id or ''}|agent={self.agent_id or ''}"
        )

    @staticmethod
    def strip_identity_keys(metadata: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Remove tenant-scoping keys from caller-supplied metadata to prevent spoofing."""
        cleaned: dict[str, Any] = {}
        stripped: list[str] = []
        for key, value in metadata.items():
            if key in IDENTITY_KEYS:
                stripped.append(key)
            else:
                cleaned[key] = value
        return cleaned, stripped


class EpisodeEvent(BaseModel):
    """Single immutable event inside an episodic session trace."""

    seq: int
    role: EventRole
    event_type: EventType = "message"
    surface: bool = True
    content: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class Episode(BaseModel):
    """Append-only record of an agent interaction session or turn."""

    id: str = Field(default_factory=new_id)
    scope: Scope = Field(default_factory=Scope)
    source: EpisodeSource = "interactive"
    parent_session_id: str | None = None
    status: EpisodeStatus = "success"
    trust_level: TrustLevel = "unverified"
    feedback_note: str | None = None
    events: list[EpisodeEvent] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    dreamed_at: datetime | None = None


class DerivedFile(BaseModel):
    """Versioned markdown document inside the virtual filesystem."""

    path: str
    scope_tier: MemoryTier
    owner_id: str
    kind: FileKind = "note"
    title: str = ""
    summary: str = ""
    content: str
    content_hash: str = ""
    pinned: bool = False
    status: FileStatus = "active"
    version: int = 1
    access_count: int = 0
    last_accessed_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class FileRevision(BaseModel):
    """Immutable historical snapshot of a derived file version."""

    revision_id: str = Field(default_factory=new_id)
    path: str
    version: int
    content: str
    summary: str
    actor: str
    reason: str
    created_at: datetime = Field(default_factory=utc_now)


class Recipe(BaseModel):
    """Concise, guarded procedural recipe distilled from verified execution traces."""

    slug: str
    scope_tier: Literal["global", "org"] = "global"
    owner_id: str = "global"
    scope_line: str
    prose_body: str
    required_tools: list[str] = Field(default_factory=list)
    applicable_when: list[str] = Field(default_factory=list)
    not_applicable_when: list[str] = Field(default_factory=list)
    status: RecipeStatus = "draft"
    version: int = 1
    source_episode_ids: list[str] = Field(default_factory=list)
    verification_notes: str = ""
    pinned: bool = False
    usage_count: int = 0
    last_used_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class PendingMutation(BaseModel):
    """Governed mutation staged for explicit human or automated approval."""

    id: str = Field(default_factory=new_id)
    action: MutationAction
    target: str
    scope_tier: MemoryTier
    owner_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    actor: str = "dreamer"
    status: MutationStatus = "pending"
    created_at: datetime = Field(default_factory=utc_now)
    resolved_at: datetime | None = None


class SearchHit(BaseModel):
    """Unified full-text search hit across derived files, episodes, or recipes."""

    layer: SearchLayer
    target: str
    title: str = ""
    snippet: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class DreamReport(BaseModel):
    """Summary metrics and warnings produced by an offline dreaming run."""

    run_id: str = Field(default_factory=new_id)
    dry_run: bool = False
    episodes_scanned: int = 0
    files_marked_stale: int = 0
    files_archived: int = 0
    recipes_retired: int = 0
    facts_upserted: int = 0
    recipes_drafted: int = 0
    recipes_verified: int = 0
    recipes_activated: int = 0
    conflicts_resolved: int = 0
    files_split: int = 0
    mutations_staged: int = 0
    indexes_rebuilt: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    warnings: list[str] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None
