"""Stage 0 deterministic zero-LLM maintenance curator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from dream_mem.config import DreamingConfig
from dream_mem.models import utc_now
from dream_mem.storage.base import StorageBackend


@dataclass
class MaintenanceResult:
    """Counts and oversized file paths discovered by deterministic curation."""

    files_marked_stale: int = 0
    files_archived: int = 0
    recipes_retired: int = 0
    oversized_paths: list[str] = field(default_factory=list)


def run_deterministic_maintenance(
    backend: StorageBackend,
    config: DreamingConfig,
    *,
    now: datetime | None = None,
    dry_run: bool = False,
) -> MaintenanceResult:
    """Transition untouched non-pinned files/recipes and flag oversized documents."""
    ref_now = now or utc_now()
    stale_cutoff = ref_now - timedelta(days=config.stale_after_days)
    archive_cutoff = ref_now - timedelta(days=config.archive_after_days)
    result = MaintenanceResult()

    for file in backend.list_files():
        if file.kind == "index" or file.status == "archived":
            continue
        if file.status == "active" and len(file.content) > config.max_file_chars:
            result.oversized_paths.append(file.path)
        if file.pinned:
            continue
        last_active = file.last_accessed_at or file.updated_at
        if file.status == "stale" and last_active <= archive_cutoff:
            result.files_archived += 1
            if not dry_run:
                backend.put_file(
                    file.model_copy(update={"status": "archived"}),
                    actor="curator",
                    reason=f"inactive > {config.archive_after_days}d",
                    preserve_updated_at=True,
                )
                backend.delete_embedding("derived", file.path)
        elif file.status == "active" and last_active <= stale_cutoff:
            result.files_marked_stale += 1
            if not dry_run:
                backend.put_file(
                    file.model_copy(update={"status": "stale"}),
                    actor="curator",
                    reason=f"inactive > {config.stale_after_days}d",
                    preserve_updated_at=True,
                )

    for recipe in backend.list_recipes(status="active"):
        if recipe.pinned:
            continue
        last_used = recipe.last_used_at or recipe.updated_at
        if last_used <= archive_cutoff:
            result.recipes_retired += 1
            if not dry_run:
                backend.upsert_recipe(
                    recipe.model_copy(
                        update={
                            "status": "retired",
                            "verification_notes": (
                                f"RETIRED by curator: unused > {config.archive_after_days}d"
                            ),
                        }
                    )
                )

    return result
