"""Configuration models for dream-mem."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class StorageConfig(BaseModel):
    """Storage backend and in-memory TTL cache configuration."""

    db_path: Path = Path(".dream-mem/memory.db")
    cache_ttl_seconds: float = Field(default=60.0, ge=0.0)
    cache_max_size: int = Field(default=2048, ge=0)
    frozen_sessions_max_size: int = Field(default=512, ge=0)


class LLMConfig(BaseModel):
    """OpenAI-compatible HTTP LLM endpoint settings for offline dreaming."""

    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    extra_body: dict[str, Any] | None = None
    min_request_interval_seconds: float = Field(default=0.0, ge=0.0)


class EmbeddingConfig(BaseModel):
    """Optional OpenAI-compatible embeddings endpoint for hybrid memory search."""

    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    model: str = "text-embedding-3-small"
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    min_semantic_score: float = Field(default=0.45, ge=0.0, le=1.0)
    fts_rrf_weight: float = Field(default=1.0, gt=0.0)
    semantic_rrf_weight: float = Field(default=0.55, ge=0.0)
    episodic_chunk_events: int = Field(default=3, ge=1, le=20)
    episodic_chunk_stride: int = Field(default=2, ge=1, le=20)
    query_cache_max_size: int = Field(default=512, ge=0)
    query_cache_ttl_seconds: float = Field(default=300.0, ge=0.0)
    extra_body: dict[str, Any] | None = None
    min_request_interval_seconds: float = Field(default=0.0, ge=0.0)


class DreamingConfig(BaseModel):
    """Offline dreaming pipeline thresholds, recipe budgets, and governance flags."""

    max_file_chars: int = Field(default=4000, ge=200)
    stale_after_days: int = Field(default=14, ge=1)
    archive_after_days: int = Field(default=30, ge=2)
    min_episodes_for_recipe: int = Field(default=2, ge=1)
    recipe_max_prose_chars: int = Field(default=1400, ge=100)
    recipe_max_scope_chars: int = Field(default=180, ge=20)
    recipe_overlap_jaccard_threshold: float = Field(default=0.70, gt=0.0, le=1.0)
    auto_approve_verified_recipes: bool = False
    require_approval_for_deletes: bool = True
    batch_size: int = Field(default=20, ge=1, le=500)
    auto_dream_every_n_episodes: int = Field(default=0, ge=0)
    auto_dream_min_interval_seconds: float = Field(default=0.0, ge=0.0)
    shrink_guard_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    shrink_guard_min_chars: int = Field(default=200, ge=1)
    dream_max_assistant_chars: int = Field(default=800, ge=100)
    dream_chunk_chars: int = Field(default=7500, ge=1000)
    dream_batch_max_chars: int = Field(default=9000, ge=1000)
    dream_existing_memory_max_chars: int = Field(default=16_000, ge=1_000)


class SecurityConfig(BaseModel):
    """Threat scanning, secret redaction, and context bounding settings."""

    enable_threat_scan: bool = True
    enable_secret_redaction: bool = True
    search_max_snippet_chars: int = Field(default=1000, ge=200)
    read_max_content_chars: int = Field(default=4000, ge=100)
    menu_max_chars: int = Field(default=6000, ge=200)
    strict_org_user_isolation: bool = False


class DreamMemConfig(BaseModel):
    """Top-level configuration for a DreamMem instance."""

    storage: StorageConfig = Field(default_factory=StorageConfig)
    llm: LLMConfig | None = None
    embedder: EmbeddingConfig | None = None
    dreaming: DreamingConfig = Field(default_factory=DreamingConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DreamMemConfig:
        """Validate and construct a DreamMemConfig from a plain dictionary."""
        return cls.model_validate(data)
