"""StorageBackend protocol defining the persistence seam for dream-mem."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

from dream_mem.models import (
    DerivedFile,
    DreamReport,
    Episode,
    EpisodeSource,
    FileKind,
    FileRevision,
    FileStatus,
    MutationAction,
    MutationStatus,
    PendingMutation,
    Recipe,
    RecipeStatus,
    Scope,
    SearchHit,
    TrustLevel,
)


@runtime_checkable
class StorageBackend(Protocol):
    """Persistence contract enabling drop-in SQLite, PostgreSQL, or custom backends."""

    # --- Episodic layer ---

    def append_episode(self, episode: Episode) -> Episode:
        """Persist an immutable episode and its ordered events."""
        ...

    def get_episode(self, episode_id: str) -> Episode | None:
        """Fetch an episode and its events by ID."""
        ...

    def list_episodes(
        self,
        *,
        scope: Scope | None = None,
        undreamed_only: bool = False,
        trust_level: TrustLevel | None = None,
        source: EpisodeSource | None = None,
        limit: int = 100,
    ) -> list[Episode]:
        """List episodes matching the given filters."""
        ...

    def mark_episodes_dreamed(self, episode_ids: list[str], dreamed_at: datetime) -> int:
        """Mark episodes as processed by the offline dreaming pipeline."""
        ...

    def search_episodes_fts(
        self,
        query: str,
        *,
        scope: Scope,
        limit: int = 5,
        max_snippet_chars: int = 4000,
        after: datetime | None = None,
        before: datetime | None = None,
        context_window: int = 1,
        strict_org_user_isolation: bool = False,
    ) -> list[SearchHit]:
        """Full-text search episodic traces with scope isolation and lineage dedup."""
        ...

    # --- Derived virtual filesystem ---

    def get_file(self, path: str) -> DerivedFile | None:
        """Return a derived file by canonical path, or None."""
        ...

    def put_file(
        self,
        file: DerivedFile,
        *,
        actor: str = "agent",
        reason: str = "write",
        preserve_updated_at: bool = False,
    ) -> DerivedFile:
        """Insert or update a derived file, bumping version and recording a revision."""
        ...

    def list_files(
        self,
        *,
        prefixes: tuple[str, ...] | None = None,
        status: FileStatus | None = None,
        kind: FileKind | None = None,
    ) -> list[DerivedFile]:
        """List derived files matching optional path prefixes, status, and kind."""
        ...

    def delete_file(self, path: str, *, actor: str = "agent", reason: str = "archive") -> bool:
        """Soft-archive a derived file by path."""
        ...

    def list_revisions(self, path: str, *, limit: int = 20) -> list[FileRevision]:
        """Return immutable version history for *path*, newest first."""
        ...

    def restore_revision(
        self,
        path: str,
        version: int,
        *,
        actor: str = "admin",
        reason: str = "rollback",
    ) -> DerivedFile:
        """Restore *path* to a historical revision by recording a new version."""
        ...

    def record_file_access(self, path: str, accessed_at: datetime) -> None:
        """Increment access_count and update last_accessed_at for *path*."""
        ...

    def search_files_fts(
        self,
        query: str,
        *,
        prefixes: tuple[str, ...],
        limit: int = 5,
        max_snippet_chars: int = 4000,
        after: datetime | None = None,
        before: datetime | None = None,
    ) -> list[SearchHit]:
        """Full-text search active derived files visible under *prefixes*."""
        ...

    # --- Procedural recipes ---

    def get_recipe(
        self,
        slug: str,
        *,
        scope_tier: str = "global",
        owner_id: str = "global",
    ) -> Recipe | None:
        """Fetch a recipe by (scope_tier, owner_id, slug)."""
        ...

    def upsert_recipe(self, recipe: Recipe) -> Recipe:
        """Insert or update a recipe, bumping version on updates."""
        ...

    def list_recipes(
        self,
        *,
        scope_tiers: tuple[str, ...] | None = None,
        owner_ids: tuple[str, ...] | None = None,
        status: RecipeStatus | None = None,
    ) -> list[Recipe]:
        """List recipes filtered by tier, owner, and lifecycle status."""
        ...

    def record_recipe_usage(
        self,
        slug: str,
        *,
        scope_tier: str = "global",
        owner_id: str = "global",
        used_at: datetime,
    ) -> None:
        """Increment usage_count and update last_used_at for a recipe."""
        ...

    def search_recipes_fts(
        self,
        query: str,
        *,
        scope_tiers: tuple[str, ...],
        owner_ids: tuple[str, ...],
        status: RecipeStatus = "active",
        limit: int = 5,
    ) -> list[SearchHit]:
        """Full-text search recipes matching scope and lifecycle status."""
        ...

    # --- Optional embedding storage (hybrid search) ---

    def upsert_embedding(
        self,
        layer: Literal["derived", "episodic"],
        target: str,
        owner_scope: str,
        content_hash: str,
        vector: list[float],
    ) -> None:
        """Persist or replace an embedding vector for a derived file or episode."""
        ...

    def delete_embedding(
        self,
        layer: Literal["derived", "episodic"],
        target: str,
    ) -> None:
        """Remove a stored embedding vector if present."""
        ...

    def list_embeddings(
        self,
        layer: Literal["derived", "episodic"],
        *,
        owner_scopes: tuple[str, ...] | None = None,
    ) -> list[tuple[str, str, list[float]]]:
        """Return ``(target, owner_scope, vector)`` tuples for *layer*."""
        ...

    # --- Governance & audit ---

    def create_pending_mutation(self, mutation: PendingMutation) -> PendingMutation:
        """Record a mutation awaiting approval."""
        ...

    def get_pending_mutation(self, mutation_id: str) -> PendingMutation | None:
        """Fetch a staged mutation by ID."""
        ...

    def list_pending_mutations(
        self,
        *,
        status: MutationStatus | None = None,
        action: MutationAction | None = None,
    ) -> list[PendingMutation]:
        """List staged mutations filtered by status and action."""
        ...

    def resolve_pending_mutation(
        self,
        mutation_id: str,
        status: MutationStatus,
        resolved_at: datetime,
    ) -> PendingMutation:
        """Transition a pending mutation to approved or rejected."""
        ...

    def record_dream_run(self, report: DreamReport) -> None:
        """Persist a completed DreamReport for auditability."""
        ...

    def list_dream_runs(self, *, limit: int = 20) -> list[DreamReport]:
        """Return recent dreaming run reports, newest first."""
        ...

    def close(self) -> None:
        """Release underlying connections and file handles."""
        ...
