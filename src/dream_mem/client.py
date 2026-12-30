"""Public sync and async SDK facades for dream-mem."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from dream_mem.config import (
    DreamingConfig,
    DreamMemConfig,
    EmbeddingConfig,
    LLMConfig,
    StorageConfig,
)
from dream_mem.dreaming.engine import DreamEngine
from dream_mem.dreaming.scheduler import AutoDreamer
from dream_mem.exceptions import (
    ApprovalRequiredError,
    DreamMemError,
    InvalidPathError,
    LLMClientError,
    ScopeViolationError,
)
from dream_mem.llm.base import LLMClient
from dream_mem.llm.embeddings import Embedder, OpenAICompatEmbedder, cosine_similarity
from dream_mem.llm.openai_compat import OpenAICompatLLM
from dream_mem.models import (
    DerivedFile,
    DreamReport,
    Episode,
    EpisodeEvent,
    EpisodeSource,
    EpisodeStatus,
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
    SearchLayer,
    TrustLevel,
    utc_now,
)
from dream_mem.recipes import RecipeManager, RecipeVerifier
from dream_mem.security.fencing import (
    StreamingContextScrubber,
    build_memory_context_block,
    fence_recalled_context,
)
from dream_mem.security.redactor import SecretRedactor
from dream_mem.security.threats import ThreatScanner
from dream_mem.session import AsyncMemorySession, MemorySession
from dream_mem.storage.base import StorageBackend
from dream_mem.storage.cache import TTLCache
from dream_mem.storage.sqlite import (
    SQLiteBackend,
    _extract_query_terms,
    _term_coverage,
    parse_time_bound,
)
from dream_mem.tools import ToolDispatcher, get_tool_schemas
from dream_mem.vfs import VirtualFS, classify_path, normalize_path, scope_for_owner

logger = logging.getLogger(__name__)
_VALID_FILE_KINDS: frozenset[str] = frozenset({"index", "note", "profile", "rule", "skill"})
_RRF_K = 60.0
_EMBED_BATCH_SIZE = 32


def _episodic_chunks(
    episode: Episode,
    chunk_events: int,
    stride: int,
    max_chars: int,
) -> list[tuple[str, str]]:
    """Split surface episode events into sliding overlapping timestamped text chunks."""
    surf = [ev for ev in episode.events if ev.surface and ev.content.strip()]
    if not surf:
        return []
    win = max(1, chunk_events)
    step = max(1, stride)
    slices: list[list[EpisodeEvent]]
    if len(surf) <= win:
        slices = [surf]
    else:
        slices = []
        idx = 0
        while idx < len(surf):
            sl = surf[idx : idx + win]
            if sl:
                slices.append(sl)
            if idx + win >= len(surf):
                break
            idx += step
    sid = episode.scope.session_id or episode.id[:8]
    date_hdr = episode.created_at.strftime("%Y-%m-%d %H:%M UTC")
    out: list[tuple[str, str]] = []
    for sl in slices:
        seq_start = sl[0].seq
        seq_end = sl[-1].seq
        lines = [f"[{sid} | {date_hdr}]"]
        for ev in sl:
            lines.append(f"[{ev.role}] {ev.content.strip()}")
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max(0, max_chars - 16)].rstrip() + "... [truncated]"
        out.append((f"{episode.id}#seq={seq_start}-{seq_end}", text))
    return out


def _parse_chunk_target(target: str) -> tuple[str, int | None, int | None]:
    """Parse ``episode_id#seq=start-end`` or legacy ``episode_id`` targets."""
    if "#seq=" not in target:
        return target, None, None
    ep_id, span = target.split("#seq=", 1)
    if "-" in span:
        s_raw, e_raw = span.split("-", 1)
        try:
            return ep_id, int(s_raw), int(e_raw)
        except ValueError:
            return ep_id, None, None
    try:
        seq = int(span)
        return ep_id, seq, seq
    except ValueError:
        return ep_id, None, None


def _episode_visible_to_scope(
    episode: Episode,
    scope: Scope,
    *,
    strict_org_user_isolation: bool = False,
) -> bool:
    if scope.org_id is not None:
        org_ok = (
            episode.scope.org_id == scope.org_id
            if strict_org_user_isolation
            else (episode.scope.org_id is None or episode.scope.org_id == scope.org_id)
        )
    else:
        org_ok = episode.scope.org_id is None
    user_ok = (
        episode.scope.user_id is None or episode.scope.user_id == scope.user_id
        if scope.user_id is not None
        else episode.scope.user_id is None
    )
    return org_ok and user_ok


def _allowed_derived_owner_scopes(scope: Scope, *, strict_iso: bool) -> tuple[str, ...]:
    keys: list[str] = ["global:global"]
    if scope.org_id:
        keys.append(f"org:{scope.org_id}")
    if scope.org_id and scope.user_id:
        keys.append(f"user:{scope.org_id}/{scope.user_id}")
    if scope.user_id and not (strict_iso and scope.org_id):
        keys.append(f"user:{scope.user_id}")
    if scope.agent_id:
        keys.append(f"agent:{scope.agent_id}")
    return tuple(keys)


def _allowed_episodic_owner_scopes(scope: Scope, *, strict_iso: bool) -> tuple[str, ...]:
    if scope.org_id is not None:
        org_vals: tuple[str, ...] = (scope.org_id,) if strict_iso else ("", scope.org_id)
    else:
        org_vals = ("",)
    user_vals: tuple[str, ...] = ("", scope.user_id) if scope.user_id is not None else ("",)
    return tuple(f"org={o}|user={u}" for o in org_vals for u in user_vals)


def _episode_surface_text(episode: Episode, max_chars: int) -> str:
    lines: list[str] = []
    for ev in episode.events:
        if ev.surface and ev.content.strip():
            lines.append(f"[{ev.role}] {ev.content.strip()}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        return text[: max(0, max_chars - 16)].rstrip() + "... [truncated]"
    return text


def _build_config_from_env(db_path: str | Path | None = None) -> DreamMemConfig:
    resolved_db = Path(db_path) if db_path is not None else Path(
        os.environ.get("DREAM_MEM_DB") or ".dream-mem/memory.db"
    )
    base_url = (
        os.environ.get("DREAM_MEM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
    ).strip()
    api_key = (
        os.environ.get("DREAM_MEM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    ).strip() or None
    model = (os.environ.get("DREAM_MEM_MODEL") or "gpt-4o-mini").strip()
    embed_model = (os.environ.get("DREAM_MEM_EMBED_MODEL") or "").strip()
    auto_every_raw = (os.environ.get("DREAM_MEM_AUTO_DREAM_EVERY") or "0").strip()
    try:
        auto_every = max(0, int(auto_every_raw))
    except ValueError:
        auto_every = 0

    llm_cfg: LLMConfig | None = None
    if api_key or base_url:
        llm_cfg = LLMConfig(
            base_url=base_url or "https://api.openai.com/v1",
            api_key=api_key,
            model=model,
        )

    embed_cfg: EmbeddingConfig | None = None
    if embed_model:
        embed_cfg = EmbeddingConfig(
            base_url=base_url or "https://api.openai.com/v1",
            api_key=api_key,
            model=embed_model,
        )

    return DreamMemConfig(
        storage=StorageConfig(db_path=resolved_db),
        llm=llm_cfg,
        embedder=embed_cfg,
        dreaming=DreamingConfig(auto_dream_every_n_episodes=auto_every),
    )


class DreamMem:
    """SQL-first, prefix-cache-safe agent memory engine with offline dreaming."""

    def __init__(
        self,
        config: DreamMemConfig | None = None,
        *,
        backend: StorageBackend | None = None,
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
        verifiers: list[RecipeVerifier] | None = None,
    ) -> None:
        self.config = config or DreamMemConfig()
        self._owns_backend = backend is None
        self.backend: StorageBackend = (
            backend if backend is not None else SQLiteBackend(self.config.storage.db_path)
        )
        self._owns_llm = llm is None and self.config.llm is not None
        self.llm: LLMClient | None = (
            llm
            if llm is not None
            else (OpenAICompatLLM(self.config.llm) if self.config.llm is not None else None)
        )
        self._owns_embedder = embedder is None and self.config.embedder is not None
        self.embedder: Embedder | None = (
            embedder
            if embedder is not None
            else (
                OpenAICompatEmbedder(self.config.embedder)
                if self.config.embedder is not None
                else None
            )
        )

        self.scanner = ThreatScanner()
        self.redactor = SecretRedactor()
        self._index_cache: TTLCache[str, str] = TTLCache(
            ttl_seconds=self.config.storage.cache_ttl_seconds,
            max_size=self.config.storage.cache_max_size,
        )
        self._recipe_cache: TTLCache[str, list[Recipe]] = TTLCache(
            ttl_seconds=self.config.storage.cache_ttl_seconds,
            max_size=self.config.storage.cache_max_size,
        )
        q_ttl = (
            self.config.embedder.query_cache_ttl_seconds
            if self.config.embedder is not None
            else 300.0
        )
        q_max = (
            self.config.embedder.query_cache_max_size
            if self.config.embedder is not None
            else 512
        )
        self._query_embed_cache: TTLCache[str, list[float]] = TTLCache(
            ttl_seconds=q_ttl,
            max_size=q_max,
        )
        self.vfs = VirtualFS(
            self.backend,
            self._index_cache,
            self.config.security,
            scanner=self.scanner,
            redactor=self.redactor,
        )
        self.recipes = RecipeManager(
            self.backend,
            self._recipe_cache,
            self.config.dreaming,
            self.config.security,
            verifiers=verifiers,
            scanner=self.scanner,
            redactor=self.redactor,
        )
        self.dream_engine = DreamEngine(
            self.backend,
            self.vfs,
            self.recipes,
            self.config,
            llm=self.llm,
            scanner=self.scanner,
            redactor=self.redactor,
            on_file_written=self._index_derived_file,
        )
        self._dispatcher = ToolDispatcher(self)
        self._frozen_lock = threading.RLock()
        self._frozen_contexts: OrderedDict[str, str] = OrderedDict()
        self._auto_dreamer: AutoDreamer | None = None
        if self.config.dreaming.auto_dream_every_n_episodes > 0:
            self._auto_dreamer = AutoDreamer(
                lambda: self.dream(),
                every_n_episodes=self.config.dreaming.auto_dream_every_n_episodes,
                min_interval_seconds=self.config.dreaming.auto_dream_min_interval_seconds,
            )

    @classmethod
    def from_config(
        cls,
        config_dict: dict[str, Any],
        *,
        backend: StorageBackend | None = None,
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
        verifiers: list[RecipeVerifier] | None = None,
    ) -> DreamMem:
        """Construct a DreamMem instance from a plain configuration dictionary."""
        return cls(
            DreamMemConfig.from_dict(config_dict),
            backend=backend,
            llm=llm,
            embedder=embedder,
            verifiers=verifiers,
        )

    @classmethod
    def from_env(
        cls,
        *,
        db_path: str | Path | None = None,
        verifiers: list[RecipeVerifier] | None = None,
    ) -> DreamMem:
        """Construct a DreamMem instance from environment variables."""
        return cls(_build_config_from_env(db_path=db_path), verifiers=verifiers)

    def __enter__(self) -> DreamMem:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop background dreaming, then close owned embedder, LLM, and storage handles."""
        if self._auto_dreamer is not None:
            self._auto_dreamer.stop()
        if self._owns_embedder and self.embedder is not None:
            self.embedder.close()
        if self._owns_llm and self.llm is not None:
            self.llm.close()
        if self._owns_backend:
            self.backend.close()

    def session(
        self,
        *,
        user_id: str | None = None,
        org_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        freeze: bool = True,
        include_memory_index: bool = True,
        include_recipes: bool = True,
        include_writes: bool = True,
    ) -> MemorySession:
        """Create an ergonomic scoped MemorySession managing Turn-1 context and auto-logging."""
        return MemorySession(
            self,
            user_id=user_id,
            org_id=org_id,
            agent_id=agent_id,
            session_id=session_id,
            freeze=freeze,
            include_memory_index=include_memory_index,
            include_recipes=include_recipes,
            include_writes=include_writes,
        )

    # --- Prefix-cache-safe Turn-1 context & scrubbing ---

    def build_turn_context(
        self,
        scope: Scope,
        *,
        session_id: str | None = None,
        freeze: bool = True,
        include_memory_index: bool = True,
        include_recipes: bool = True,
    ) -> str:
        """Return a fenced ``<memory-context>`` block for the Turn-1 user message.

        When *freeze* is True and a *session_id* (or ``scope.session_id``) is set,
        the rendered block is frozen for the lifetime of that session so mid-session
        memory writes never invalidate KV prefix caching.
        """
        eff_session = session_id or scope.session_id
        freeze_key = (
            f"{eff_session}|{scope.cache_key()}|idx={int(include_memory_index)}"
            f"|rec={int(include_recipes)}"
            if (freeze and eff_session)
            else None
        )
        if freeze_key is not None:
            with self._frozen_lock:
                cached = self._frozen_contexts.get(freeze_key)
                if cached is not None:
                    self._frozen_contexts.move_to_end(freeze_key)
                    return cached

        sections: list[str] = []
        if include_memory_index:
            idx_text = self.vfs.render_memory_index(scope)
            if idx_text:
                sections.append(idx_text)
        if include_recipes:
            menu_text = self.recipes.render_recipe_menu(scope)
            if menu_text:
                sections.append(menu_text)
        fenced = build_memory_context_block("\n\n".join(sections))
        if freeze_key is not None:
            max_frozen = self.config.storage.frozen_sessions_max_size
            with self._frozen_lock:
                if max_frozen > 0:
                    if freeze_key in self._frozen_contexts:
                        self._frozen_contexts.move_to_end(freeze_key)
                    self._frozen_contexts[freeze_key] = fenced
                    while len(self._frozen_contexts) > max_frozen:
                        self._frozen_contexts.popitem(last=False)
        return fenced

    def unfreeze_session(self, session_id: str) -> None:
        """Clear any frozen Turn-1 snapshots associated with *session_id*."""
        prefix = f"{session_id}|"
        with self._frozen_lock:
            keys = [key for key in self._frozen_contexts if key.startswith(prefix)]
            for key in keys:
                del self._frozen_contexts[key]

    def scrubber(self) -> StreamingContextScrubber:
        """Return a fresh StreamingContextScrubber for assistant delta streams."""
        return StreamingContextScrubber()

    def scrub_output(self, text: str) -> str:
        """Strip any leaked block-shaped ``<memory-context>`` spans from model output."""
        return fence_recalled_context(text)

    # --- Episodic logging ---

    def _redact_event(self, ev: EpisodeEvent) -> EpisodeEvent:
        if not self.config.security.enable_secret_redaction:
            return ev
        return ev.model_copy(
            update={
                "content": self.redactor.redact_text(ev.content),
                "tool_args": (
                    self.redactor.redact_mapping(ev.tool_args)
                    if ev.tool_args is not None
                    else None
                ),
                "error": self.redactor.redact_text(ev.error) if ev.error else None,
            }
        )

    def _index_embedding(
        self,
        layer: Literal["derived", "episodic"],
        target: str,
        owner_scope: str,
        text: str,
    ) -> None:
        if self.embedder is None or not text.strip():
            return
        try:
            vectors = self.embedder.embed([text])
            if vectors and vectors[0]:
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                self.backend.upsert_embedding(layer, target, owner_scope, digest, vectors[0])
        except LLMClientError as exc:
            logger.warning("Optional embedding index skipped for %s/%s: %s", layer, target, exc)

    def _index_derived_file(self, file: DerivedFile) -> None:
        if self.embedder is None or file.kind == "index" or file.status != "active":
            return
        embed_text = f"{file.title}\n{file.summary}\n{file.content}".strip()
        self._index_embedding(
            "derived",
            file.path,
            f"{file.scope_tier}:{file.owner_id}",
            embed_text,
        )

    def _index_episode_chunks(self, episode: Episode) -> None:
        if self.embedder is None:
            return
        emb_cfg = self.config.embedder
        chunk_events = emb_cfg.episodic_chunk_events if emb_cfg is not None else 3
        stride = emb_cfg.episodic_chunk_stride if emb_cfg is not None else 2
        chunks = _episodic_chunks(
            episode,
            chunk_events=chunk_events,
            stride=stride,
            max_chars=self.config.security.read_max_content_chars,
        )
        if not chunks:
            return
        owner_scope = (
            f"org={episode.scope.org_id or ''}|user={episode.scope.user_id or ''}"
        )
        for start in range(0, len(chunks), _EMBED_BATCH_SIZE):
            batch = chunks[start : start + _EMBED_BATCH_SIZE]
            texts = [text for _target, text in batch]
            try:
                vectors = self.embedder.embed(texts)
            except LLMClientError as exc:
                logger.warning(
                    "Optional episodic chunk embedding skipped for %s: %s",
                    episode.id,
                    exc,
                )
                return
            for (target, text), vec in zip(batch, vectors, strict=False):
                if vec:
                    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    self.backend.upsert_embedding(
                        "episodic", target, owner_scope, digest, vec
                    )

    def log_episode(self, episode: Episode) -> Episode:
        """Persist an episode after stripping spoofed identity keys and redacting secrets."""
        clean_meta, _stripped = Scope.strip_identity_keys(episode.metadata)
        if self.config.security.enable_secret_redaction:
            clean_meta = self.redactor.redact_mapping(clean_meta)
            clean_feedback = (
                self.redactor.redact_text(episode.feedback_note)
                if episode.feedback_note
                else None
            )
        else:
            clean_feedback = episode.feedback_note
        sanitized = episode.model_copy(
            update={
                "metadata": clean_meta,
                "feedback_note": clean_feedback,
                "events": [self._redact_event(ev) for ev in episode.events],
            }
        )
        saved = self.backend.append_episode(sanitized)
        if self.embedder is not None:
            self._index_episode_chunks(saved)
        if self._auto_dreamer is not None:
            self._auto_dreamer.notify_episode()
        return saved

    def log_turn(
        self,
        scope: Scope,
        user_message: str,
        assistant_message: str,
        *,
        tool_calls: list[dict[str, Any]] | None = None,
        status: EpisodeStatus = "success",
        verified: bool = False,
        rejected: bool = False,
        feedback_note: str | None = None,
        source: EpisodeSource = "interactive",
        parent_session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Episode:
        """Convenience helper to log a single user -> [tools] -> assistant turn."""
        events: list[EpisodeEvent] = [
            EpisodeEvent(seq=1, role="user", event_type="message", content=user_message)
        ]
        seq = 2
        for tc in tool_calls or []:
            tool_name = str(tc.get("name") or "tool")
            tool_args = tc.get("args")
            events.append(
                EpisodeEvent(
                    seq=seq,
                    role="assistant",
                    event_type="tool_call",
                    surface=False,
                    tool_name=tool_name,
                    tool_args=tool_args if isinstance(tool_args, dict) else None,
                    content=f"call {tool_name}",
                )
            )
            seq += 1
            error = tc.get("error")
            result = str(tc.get("result") or "")
            events.append(
                EpisodeEvent(
                    seq=seq,
                    role="tool",
                    event_type="tool_result",
                    surface=False,
                    tool_name=tool_name,
                    content=result,
                    error=str(error) if error else None,
                )
            )
            seq += 1
        events.append(
            EpisodeEvent(seq=seq, role="assistant", event_type="message", content=assistant_message)
        )
        trust: TrustLevel = "rejected" if rejected else ("verified" if verified else "unverified")
        episode = Episode(
            scope=scope,
            source=source,
            parent_session_id=parent_session_id,
            status=status,
            trust_level=trust,
            feedback_note=feedback_note,
            events=events,
            metadata=metadata or {},
        )
        return self.log_episode(episode)

    def get_episode(self, episode_id: str) -> Episode | None:
        """Fetch a persisted episode by ID."""
        return self.backend.get_episode(episode_id)

    def read_episode_window(
        self,
        episode_id: str,
        *,
        scope: Scope,
        around_seq: int | None = None,
        window: int = 3,
    ) -> list[EpisodeEvent]:
        """Read ordered events around *around_seq* from an episode with strict ACL check."""
        episode = self.backend.get_episode(episode_id)
        if episode is None:
            raise FileNotFoundError(f"Episode not found: {episode_id}")
        if not _episode_visible_to_scope(
            episode,
            scope,
            strict_org_user_isolation=self.config.security.strict_org_user_isolation,
        ):
            raise ScopeViolationError(f"Scope is not allowed to read episode {episode_id!r}")
        if around_seq is None:
            return list(episode.events)
        lo = around_seq - max(0, window)
        hi = around_seq + max(0, window)
        return [ev for ev in episode.events if lo <= ev.seq <= hi]

    def list_episodes(
        self,
        *,
        scope: Scope | None = None,
        undreamed_only: bool = False,
        trust_level: TrustLevel | None = None,
        source: EpisodeSource | None = None,
        limit: int = 100,
    ) -> list[Episode]:
        """List stored episodes matching optional filters."""
        return self.backend.list_episodes(
            scope=scope,
            undreamed_only=undreamed_only,
            trust_level=trust_level,
            source=source,
            limit=limit,
        )

    # --- Derived virtual filesystem & search ---

    def fetch(
        self,
        path: str,
        scope: Scope,
        *,
        include_archived: bool = False,
    ) -> DerivedFile:
        """Read a derived memory file within *scope* (archived hidden by default)."""
        return self.vfs.read(path, scope, include_archived=include_archived)

    def add(
        self,
        path: str,
        content: str,
        scope: Scope,
        *,
        summary: str = "",
        title: str = "",
        kind: FileKind = "note",
        pinned: bool = False,
        elevated: bool = False,
        actor: str = "agent",
        reason: str = "add",
    ) -> DerivedFile:
        """Create or overwrite a derived memory file."""
        saved = self.vfs.write(
            path,
            content,
            scope,
            summary=summary,
            title=title,
            kind=kind,
            pinned=pinned,
            actor=actor,
            reason=reason,
            elevated=elevated,
        )
        if self.embedder is not None and saved.kind != "index":
            embed_text = f"{saved.title}\n{saved.summary}\n{saved.content}".strip()
            self._index_embedding(
                "derived",
                saved.path,
                f"{saved.scope_tier}:{saved.owner_id}",
                embed_text,
            )
        return saved

    def update(
        self,
        path: str,
        scope: Scope,
        *,
        content: str | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
        summary: str | None = None,
        elevated: bool = False,
        actor: str = "agent",
        reason: str = "update",
    ) -> DerivedFile:
        """Update a derived file either via full replacement or unique span patch."""
        if content is not None:
            existing = self.backend.get_file(normalize_path(path))
            saved = self.vfs.write(
                path,
                content,
                scope,
                summary=summary if summary is not None else (existing.summary if existing else ""),
                title=existing.title if existing else "",
                kind=existing.kind if existing else "note",
                pinned=existing.pinned if existing else False,
                actor=actor,
                reason=reason,
                elevated=elevated,
            )
        elif old_text is not None and new_text is not None:
            saved = self.vfs.patch(
                path,
                old_text,
                new_text,
                scope,
                summary=summary,
                actor=actor,
                reason=reason,
                elevated=elevated,
            )
        else:
            raise ValueError("Provide either 'content' or both 'old_text' and 'new_text'")
        if self.embedder is not None and saved.kind != "index":
            embed_text = f"{saved.title}\n{saved.summary}\n{saved.content}".strip()
            self._index_embedding(
                "derived",
                saved.path,
                f"{saved.scope_tier}:{saved.owner_id}",
                embed_text,
            )
        return saved

    def delete(
        self,
        path: str,
        scope: Scope,
        *,
        reason: str = "",
        elevated: bool = False,
        force: bool = False,
        actor: str = "agent",
    ) -> bool:
        """Archive a derived file, or stage for approval when governance requires it."""
        norm = normalize_path(path)
        tier, owner_id = classify_path(norm)
        if not self.vfs.can_write(norm, scope, elevated=elevated):
            # Trigger the exact ACL exception via VirtualFS.
            return self.vfs.delete(norm, scope, actor=actor, reason=reason, elevated=elevated)
        if self.config.dreaming.require_approval_for_deletes and not force:
            mutation = self.backend.create_pending_mutation(
                PendingMutation(
                    action="delete_file",
                    target=norm,
                    scope_tier=tier,
                    owner_id=owner_id,
                    payload={"path": norm, "reason": reason or "delete"},
                    reason=reason or "delete requested",
                    actor=actor,
                )
            )
            raise ApprovalRequiredError(
                mutation.id,
                f"Deletion of {norm!r} requires approval before archiving.",
            )
        return self.vfs.delete(
            norm, scope, actor=actor, reason=reason or "delete", elevated=elevated
        )

    def list_files(
        self,
        scope: Scope,
        *,
        status: FileStatus | None = "active",
    ) -> list[DerivedFile]:
        """List derived files visible to *scope*."""
        prefixes = scope.readable_prefixes(
            strict_org_user_isolation=self.config.security.strict_org_user_isolation
        )
        return self.backend.list_files(prefixes=prefixes, status=status)

    def tree(self, scope: Scope) -> str:
        """Render the current memory.md virtual-filesystem index for *scope*."""
        return self.vfs.render_memory_index(scope, use_cache=False)

    def revisions(self, path: str, scope: Scope, *, limit: int = 20) -> list[FileRevision]:
        """Return immutable version history for *path*."""
        return self.vfs.list_revisions(path, scope, limit=limit)

    def rollback(
        self,
        path: str,
        version: int,
        scope: Scope,
        *,
        elevated: bool = True,
        actor: str = "admin",
        reason: str = "rollback",
    ) -> DerivedFile:
        """Restore *path* to an earlier revision version and refresh its embedding."""
        restored = self.vfs.rollback(
            path, version, scope, actor=actor, reason=reason, elevated=elevated
        )
        self._index_derived_file(restored)
        return restored

    def _semantic_search(
        self,
        query: str,
        scope: Scope,
        *,
        layer: SearchLayer | str,
        limit: int,
        after_dt: datetime | None,
        before_dt: datetime | None,
    ) -> list[SearchHit]:
        if self.embedder is None or layer == "recipe":
            return []
        cache_key = " ".join(query.split())
        q_vec = self._query_embed_cache.get(cache_key)
        if q_vec is None:
            try:
                q_vecs = self.embedder.embed([query])
            except LLMClientError as exc:
                logger.warning("Optional semantic search skipped: %s", exc)
                return []
            if not q_vecs or not q_vecs[0]:
                return []
            q_vec = q_vecs[0]
            self._query_embed_cache.set(cache_key, q_vec)
        min_score = (
            self.config.embedder.min_semantic_score if self.config.embedder is not None else 0.45
        )
        max_chars = self.config.security.search_max_snippet_chars
        strict_iso = self.config.security.strict_org_user_isolation
        terms = _extract_query_terms(query)
        candidates: list[SearchHit] = []

        if layer in {"all", "derived"}:
            prefixes = scope.readable_prefixes(strict_org_user_isolation=strict_iso)
            derived_scopes = _allowed_derived_owner_scopes(scope, strict_iso=strict_iso)
            for target, _owner_scope, vec in self.backend.list_embeddings(
                "derived", owner_scopes=derived_scopes
            ):
                if not any(target.startswith(p) for p in prefixes):
                    continue
                sim = cosine_similarity(q_vec, vec)
                if sim < min_score:
                    continue
                file = self.backend.get_file(target)
                if file is None or file.status != "active" or file.kind == "index":
                    continue
                if after_dt is not None and file.updated_at < after_dt:
                    continue
                if before_dt is not None and file.updated_at >= before_dt:
                    continue
                cand_text = f"{file.title} {file.summary} {file.content}"
                matched_terms, missing_terms = _term_coverage(cand_text, terms)
                snippet = file.summary or file.content
                if len(snippet) > max_chars:
                    snippet = snippet[: max(0, max_chars - 16)].rstrip() + "... [truncated]"
                candidates.append(
                    SearchHit(
                        layer="derived",
                        target=file.path,
                        title=file.title or file.path,
                        snippet=snippet,
                        score=sim,
                        metadata={
                            "kind": file.kind,
                            "scope_tier": file.scope_tier,
                            "updated_at": file.updated_at.isoformat(),
                            "match_mode": "semantic",
                            "cosine": round(sim, 4),
                            "matched_terms": matched_terms,
                            "missing_terms": missing_terms,
                            "semantic": True,
                        },
                    )
                )

        if layer in {"all", "episodic"}:
            episodic_scopes = _allowed_episodic_owner_scopes(scope, strict_iso=strict_iso)
            scored_ep: list[tuple[float, str]] = []
            for target, _owner_scope, vec in self.backend.list_embeddings(
                "episodic", owner_scopes=episodic_scopes
            ):
                sim = cosine_similarity(q_vec, vec)
                if sim >= min_score:
                    scored_ep.append((sim, target))
            scored_ep.sort(key=lambda item: item[0], reverse=True)

            max_hydrate = max(limit * 4, 24)
            ep_cache: dict[str, Episode | None] = {}
            seen_ep_targets: set[tuple[str, int | None]] = set()
            for sim, target in scored_ep:
                if len(seen_ep_targets) >= max_hydrate:
                    break
                ep_id, seq_start, seq_end = _parse_chunk_target(target)
                dedup_key = (ep_id, seq_start)
                if dedup_key in seen_ep_targets:
                    continue
                if ep_id not in ep_cache:
                    ep_cache[ep_id] = self.backend.get_episode(ep_id)
                ep = ep_cache[ep_id]
                if ep is None or not _episode_visible_to_scope(
                    ep, scope, strict_org_user_isolation=strict_iso
                ):
                    continue
                if after_dt is not None and ep.created_at < after_dt:
                    continue
                if before_dt is not None and ep.created_at >= before_dt:
                    continue
                seen_ep_targets.add(dedup_key)
                if seq_start is not None and seq_end is not None:
                    win_events = [
                        ev
                        for ev in ep.events
                        if seq_start <= ev.seq <= seq_end and ev.surface and ev.content.strip()
                    ]
                    sid = ep.scope.session_id or ep.id[:8]
                    date_hdr = ep.created_at.strftime("%Y-%m-%d %H:%M UTC")
                    lines = [f"[{sid} | {date_hdr}]"]
                    lines.extend(f"[{ev.role}] {ev.content.strip()}" for ev in win_events)
                    snippet = "\n".join(lines)
                    if len(snippet) > max_chars:
                        snippet = snippet[: max(0, max_chars - 16)].rstrip() + "... [truncated]"
                    window_seqs = [ev.seq for ev in win_events]
                else:
                    snippet = _episode_surface_text(ep, max_chars)
                    window_seqs = [ev.seq for ev in ep.events if ev.surface]
                matched_terms, missing_terms = _term_coverage(snippet, terms)
                candidates.append(
                    SearchHit(
                        layer="episodic",
                        target=target,
                        title="episode",
                        snippet=snippet,
                        score=sim,
                        metadata={
                            "episode_id": ep.id,
                            "session_id": ep.scope.session_id,
                            "source": ep.source,
                            "trust_level": ep.trust_level,
                            "created_at": ep.created_at.isoformat(),
                            "matched_seq": seq_start,
                            "window_seqs": window_seqs,
                            "match_mode": "semantic",
                            "cosine": round(sim, 4),
                            "matched_terms": matched_terms,
                            "missing_terms": missing_terms,
                            "semantic": True,
                        },
                    )
                )

        candidates.sort(key=lambda h: h.score, reverse=True)
        return candidates[: max(limit * 2, 10)]

    @staticmethod
    def _hit_fusion_key(hit: SearchHit) -> str:
        if hit.layer == "episodic":
            ep_id = str(hit.metadata.get("episode_id") or hit.target.split("#", 1)[0])
            seq = hit.metadata.get("matched_seq")
            return f"episodic:{ep_id}:{seq}" if seq is not None else f"episodic:{ep_id}"
        return f"{hit.layer}:{hit.target}"

    @staticmethod
    def _normalize_layer_hits(hits: list[SearchHit]) -> list[SearchHit]:
        normalized: list[SearchHit] = []
        for idx, hit in enumerate(hits):
            boost = 1.25 if hit.metadata.get("match_mode") == "and" else 1.0
            norm_score = (1.0 / (1.0 + idx)) * boost
            normalized.append(hit.model_copy(update={"score": norm_score}))
        return normalized

    @staticmethod
    def _merge_with_derived_quota(
        derived_hits: list[SearchHit],
        other_hits: list[SearchHit],
        limit: int,
    ) -> list[SearchHit]:
        if not derived_hits:
            return other_hits[:limit]
        if not other_hits:
            return derived_hits[:limit]
        if limit >= 4:
            derived_quota = min(len(derived_hits), max(2, limit // 3))
        else:
            derived_quota = min(len(derived_hits), math.ceil(limit / 2))
        other_quota = min(len(other_hits), max(1, limit - derived_quota))
        merged = derived_hits[:derived_quota] + other_hits[:other_quota]
        leftovers = derived_hits[derived_quota:] + other_hits[other_quota:]
        leftovers.sort(key=lambda h: h.score, reverse=True)
        merged.extend(leftovers[: max(0, limit - len(merged))])
        merged.sort(key=lambda h: h.score, reverse=True)
        return merged[:limit]

    def search(
        self,
        query: str,
        scope: Scope,
        *,
        layer: SearchLayer | str = "all",
        limit: int = 5,
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 1,
    ) -> list[SearchHit]:
        """Zero-LLM FTS5 search with layer normalization and opt-in weighted hybrid RRF."""
        after_dt = parse_time_bound(after)
        before_dt = parse_time_bound(before)
        strict_iso = self.config.security.strict_org_user_isolation
        search_chars = self.config.security.search_max_snippet_chars
        derived_hits: list[SearchHit] = []
        recipe_hits: list[SearchHit] = []
        episodic_hits: list[SearchHit] = []
        if layer in {"all", "derived"}:
            derived_hits = self.backend.search_files_fts(
                query,
                prefixes=scope.readable_prefixes(strict_org_user_isolation=strict_iso),
                limit=limit,
                max_snippet_chars=search_chars,
                after=after_dt,
                before=before_dt,
            )
        if layer in {"all", "recipe"}:
            tiers = ("global", "org") if scope.org_id else ("global",)
            owners = ("global", scope.org_id) if scope.org_id else ("global",)
            recipe_hits = self.backend.search_recipes_fts(
                query,
                scope_tiers=tiers,
                owner_ids=owners,
                status="active",
                limit=limit,
            )
        if layer in {"all", "episodic"}:
            episodic_hits = self.backend.search_episodes_fts(
                query,
                scope=scope,
                limit=limit,
                max_snippet_chars=search_chars,
                after=after_dt,
                before=before_dt,
                context_window=context_window,
                strict_org_user_isolation=strict_iso,
            )

        if layer == "all":
            norm_derived = self._normalize_layer_hits(derived_hits)
            norm_other = sorted(
                self._normalize_layer_hits(episodic_hits)
                + self._normalize_layer_hits(recipe_hits),
                key=lambda h: h.score,
                reverse=True,
            )
            lexical = self._merge_with_derived_quota(norm_derived, norm_other, max(limit * 2, 10))
        else:
            lexical = sorted(
                derived_hits + recipe_hits + episodic_hits,
                key=lambda h: h.score,
                reverse=True,
            )

        if self.embedder is None or layer == "recipe":
            return lexical[:limit]

        semantic = self._semantic_search(
            query,
            scope,
            layer=layer,
            limit=limit,
            after_dt=after_dt,
            before_dt=before_dt,
        )
        if not semantic:
            return lexical[:limit]

        emb_cfg = self.config.embedder
        w_fts = emb_cfg.fts_rrf_weight if emb_cfg is not None else 1.0
        w_sem = emb_cfg.semantic_rrf_weight if emb_cfg is not None else 0.55

        fused_scores: dict[str, float] = {}
        fused_hits: dict[str, SearchHit] = {}
        for rank, hit in enumerate(lexical, start=1):
            key = self._hit_fusion_key(hit)
            fused_scores[key] = fused_scores.get(key, 0.0) + (w_fts / (_RRF_K + rank))
            if key not in fused_hits:
                fused_hits[key] = hit
        for rank, hit in enumerate(semantic, start=1):
            key = self._hit_fusion_key(hit)
            fused_scores[key] = fused_scores.get(key, 0.0) + (w_sem / (_RRF_K + rank))
            if key not in fused_hits:
                fused_hits[key] = hit
        ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)[:limit]
        return [
            fused_hits[key].model_copy(update={"score": score}) for key, score in ordered
        ]

    def recall(
        self,
        query: str,
        scope: Scope,
        *,
        limit: int = 8,
        max_chars: int = 3000,
        layer: SearchLayer | str = "all",
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 0,
    ) -> str:
        """Single-pass compact memory recall block with line-level distilled fact scoring."""
        hits = self.search(
            query,
            scope,
            layer=layer,
            limit=limit,
            after=after,
            before=before,
            context_window=context_window,
        )
        if not hits:
            return ""
        ordered = sorted(hits, key=lambda h: (0 if h.layer == "derived" else 1, -h.score))
        scan_enabled = self.config.security.enable_threat_scan
        q_terms = _extract_query_terms(query)
        header = (
            "RECALLED MEMORY (verify exact subject/person and dates; never attribute one "
            "person's fact to another; if the asked subject or fact is absent, state it is "
            "not mentioned):"
        )
        lines: list[str] = [header]
        used = len(header) + 1
        budget = max(256, max_chars)
        ep_bullet_cap = max(240, min(600, budget // max(1, min(len(ordered), 5))))

        for hit in ordered:
            if hit.layer == "derived":
                d_file = self.backend.get_file(hit.target)
                if d_file is not None and d_file.status == "active" and d_file.content.strip():
                    raw_lines = [
                        " ".join(ln.strip().split())
                        for ln in d_file.content.splitlines()
                        if ln.strip() and not ln.strip().startswith("#")
                    ]
                    if raw_lines:
                        scored_lines: list[tuple[int, int, str]] = []
                        for idx, ln in enumerate(raw_lines):
                            m_t, _miss_t = _term_coverage(ln, q_terms)
                            scored_lines.append((len(m_t), -idx, ln))
                        scored_lines.sort(reverse=True)
                        # Keep matching lines; if none matched lexically, take the leading lines.
                        matched_only = [sl for sl in scored_lines if sl[0] > 0]
                        chosen = (matched_only or scored_lines)[:6]
                        # Restore document order among chosen lines.
                        chosen.sort(key=lambda sl: -sl[1])
                        added_any = False
                        for _mcount, _neg_idx, ln in chosen:
                            ln_txt = ln[:260].rstrip() + "..." if len(ln) > 260 else ln
                            bullet = f"- [{hit.target}] {ln_txt}"
                            if used + len(bullet) + 1 > budget:
                                break
                            lines.append(bullet)
                            used += len(bullet) + 1
                            added_any = True
                        if added_any:
                            continue
            snippet = hit.snippet.strip()
            if scan_enabled and hit.layer == "episodic" and snippet:
                match = self.scanner.scan(snippet, scope="context")
                if match is not None:
                    snippet = f"[REDACTED POTENTIAL PROMPT INJECTION: {match.pattern_id}]"
            compact = " ".join(snippet.split())
            if len(compact) > ep_bullet_cap:
                compact = compact[: ep_bullet_cap - 3].rstrip() + "..."
            missing = hit.metadata.get("missing_terms") or []
            miss_note = (
                f" (missing: {', '.join(str(t) for t in missing[:4])})" if missing else ""
            )
            if hit.layer == "derived":
                tag = hit.target
            elif hit.layer == "recipe":
                tag = f"recipe:{hit.target}"
            else:
                tag = str(hit.metadata.get("created_at") or "")[:10] or "episode"
            bullet = f"- [{tag}] {compact}{miss_note}"
            if used + len(bullet) + 1 > budget:
                if len(lines) == 1:
                    avail = max(40, budget - used - 4)
                    lines.append(bullet[:avail].rstrip() + "...")
                break
            lines.append(bullet)
            used += len(bullet) + 1

        return build_memory_context_block("\n".join(lines))

    # --- Procedural recipes ---

    def register_recipe_verifier(self, verifier: RecipeVerifier) -> None:
        """Register a domain-specific recipe verification callback."""
        self.recipes.register_verifier(verifier)

    def propose_recipe(self, recipe: Recipe) -> Recipe:
        """Validate and store a concise procedural recipe as a draft."""
        return self.recipes.propose(recipe)

    def verify_recipe(
        self,
        slug: str,
        *,
        scope_tier: Literal["global", "org"] = "global",
        owner_id: str = "global",
    ) -> tuple[bool, str, Recipe]:
        """Verify a recipe against static contract checks and custom verifiers."""
        return self.recipes.verify(slug, scope_tier=scope_tier, owner_id=owner_id)

    def activate_recipe(
        self,
        slug: str,
        *,
        scope_tier: Literal["global", "org"] = "global",
        owner_id: str = "global",
    ) -> Recipe:
        """Promote a verified recipe to active status."""
        return self.recipes.activate(slug, scope_tier=scope_tier, owner_id=owner_id)

    def retire_recipe(
        self,
        slug: str,
        *,
        scope_tier: Literal["global", "org"] = "global",
        owner_id: str = "global",
        reason: str = "",
    ) -> Recipe:
        """Retire a recipe so it is removed from Turn-1 menus."""
        return self.recipes.retire(
            slug, scope_tier=scope_tier, owner_id=owner_id, reason=reason
        )

    def load_recipe(self, slug: str, scope: Scope) -> str:
        """O(1) lazy-pull lookup of an active recipe visible to *scope*."""
        return self.recipes.load_recipe(slug, scope)

    def list_recipes(
        self,
        scope: Scope | None = None,
        *,
        status: RecipeStatus | None = None,
    ) -> list[Recipe]:
        """List recipes optionally filtered by *scope* and lifecycle *status*."""
        if scope is None:
            return self.backend.list_recipes(status=status)
        tiers = ("global", "org") if scope.org_id else ("global",)
        owners = ("global", scope.org_id) if scope.org_id else ("global",)
        return self.backend.list_recipes(scope_tiers=tiers, owner_ids=owners, status=status)

    # --- Offline dreaming & governance ---

    def dream(
        self,
        *,
        scope: Scope | None = None,
        dry_run: bool = False,
        now: datetime | None = None,
    ) -> DreamReport:
        """Run the 6-stage offline dreaming pipeline."""
        return self.dream_engine.run(scope=scope, dry_run=dry_run, now=now)

    def wait_for_dream(self, timeout: float | None = None) -> DreamReport | None:
        """Wait for any queued or running background AutoDreamer pass to complete."""
        if self._auto_dreamer is None:
            return None
        return self._auto_dreamer.wait_for_idle(timeout=timeout)

    @property
    def last_dream_report(self) -> DreamReport | None:
        """Most recent DreamReport produced by the background AutoDreamer, if any."""
        return self._auto_dreamer.last_report if self._auto_dreamer is not None else None

    def list_pending(
        self,
        *,
        status: MutationStatus | None = "pending",
        action: MutationAction | None = None,
    ) -> list[PendingMutation]:
        """List staged governance mutations."""
        return self.backend.list_pending_mutations(status=status, action=action)

    def approve(self, mutation_id: str) -> PendingMutation:
        """Approve and execute a staged governance mutation."""
        mutation = self.backend.get_pending_mutation(mutation_id)
        if mutation is None:
            raise DreamMemError(f"Pending mutation not found: {mutation_id}")
        if mutation.status != "pending":
            raise DreamMemError(
                f"Mutation {mutation_id} is already {mutation.status}"
            )
        if mutation.action == "delete_file":
            path = str(mutation.payload.get("path") or mutation.target)
            reason = str(mutation.payload.get("reason") or mutation.reason)
            self.backend.delete_file(path, actor="admin", reason=f"approved:{mutation_id}:{reason}")
            self._index_cache.invalidate_prefix("index:")
        elif mutation.action == "promote_recipe":
            refined_payload = mutation.payload.get("recipe")
            if isinstance(refined_payload, dict):
                refined = Recipe.model_validate(refined_payload)
                self.recipes.apply_and_activate(refined)
            else:
                slug = str(mutation.payload.get("slug") or mutation.target)
                scope_tier = str(mutation.payload.get("scope_tier") or mutation.scope_tier)
                owner_id = str(mutation.payload.get("owner_id") or mutation.owner_id)
                self.recipes.activate(slug, scope_tier=scope_tier, owner_id=owner_id)
        elif mutation.action == "update_file":
            raw_path = str(mutation.payload.get("path") or mutation.target)
            norm = normalize_path(raw_path)
            tier, owner_id = classify_path(norm)
            raw_kind = str(mutation.payload.get("kind") or "note")
            kind = cast(FileKind, raw_kind if raw_kind in _VALID_FILE_KINDS else "note")
            admin_scope = scope_for_owner(tier, owner_id)
            saved = self.vfs.write(
                norm,
                str(mutation.payload.get("content") or ""),
                admin_scope,
                title=str(mutation.payload.get("title") or ""),
                summary=str(mutation.payload.get("summary") or ""),
                kind=kind,
                actor="admin",
                reason=f"approved:{mutation_id}",
                elevated=True,
            )
            self._index_derived_file(saved)
        elif mutation.action == "update_global":
            raw_path = str(mutation.payload.get("path") or mutation.target)
            norm = normalize_path(raw_path)
            tier, owner_id = classify_path(norm)
            if tier not in {"global", "org"}:
                raise InvalidPathError(f"Expected global/org path, got {norm!r}")
            raw_kind = str(mutation.payload.get("kind") or "note")
            kind = cast(FileKind, raw_kind if raw_kind in _VALID_FILE_KINDS else "note")
            admin_scope = scope_for_owner(tier, owner_id)
            saved = self.vfs.write(
                norm,
                str(mutation.payload.get("content") or ""),
                admin_scope,
                title=str(mutation.payload.get("title") or ""),
                summary=str(mutation.payload.get("summary") or ""),
                kind=kind,
                actor="admin",
                reason=f"approved:{mutation_id}",
                elevated=True,
            )
            self._index_derived_file(saved)
        return self.backend.resolve_pending_mutation(mutation_id, "approved", utc_now())

    def reject(self, mutation_id: str) -> PendingMutation:
        """Reject a staged governance mutation without applying it."""
        mutation = self.backend.get_pending_mutation(mutation_id)
        if mutation is None:
            raise DreamMemError(f"Pending mutation not found: {mutation_id}")
        if mutation.status != "pending":
            raise DreamMemError(
                f"Mutation {mutation_id} is already {mutation.status}"
            )
        return self.backend.resolve_pending_mutation(mutation_id, "rejected", utc_now())

    # --- OpenAI-compatible tool helpers ---

    def get_tool_schemas(
        self,
        *,
        include_writes: bool = True,
        include_recipes: bool = True,
    ) -> list[dict[str, Any]]:
        """Return OpenAI function-calling schemas for dream-mem tools."""
        return get_tool_schemas(include_writes=include_writes, include_recipes=include_recipes)

    def handle_tool_call(
        self,
        name: str,
        args: dict[str, Any] | str,
        scope: Scope,
    ) -> str:
        """Execute a dream-mem tool call and return a JSON string."""
        return self._dispatcher.handle_tool_call(name, args, scope)


class AsyncDreamMem:
    """Async facade wrapping DreamMem operations via asyncio.to_thread."""

    def __init__(
        self,
        config: DreamMemConfig | None = None,
        *,
        backend: StorageBackend | None = None,
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
        verifiers: list[RecipeVerifier] | None = None,
    ) -> None:
        self._sync = DreamMem(
            config, backend=backend, llm=llm, embedder=embedder, verifiers=verifiers
        )

    @classmethod
    def from_config(
        cls,
        config_dict: dict[str, Any],
        *,
        backend: StorageBackend | None = None,
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
        verifiers: list[RecipeVerifier] | None = None,
    ) -> AsyncDreamMem:
        """Construct an AsyncDreamMem instance from a plain dictionary."""
        return cls(
            DreamMemConfig.from_dict(config_dict),
            backend=backend,
            llm=llm,
            embedder=embedder,
            verifiers=verifiers,
        )

    @classmethod
    def from_env(
        cls,
        *,
        db_path: str | Path | None = None,
        verifiers: list[RecipeVerifier] | None = None,
    ) -> AsyncDreamMem:
        """Construct an AsyncDreamMem instance from environment variables."""
        return cls(_build_config_from_env(db_path=db_path), verifiers=verifiers)

    def session(
        self,
        *,
        user_id: str | None = None,
        org_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        freeze: bool = True,
        include_memory_index: bool = True,
        include_recipes: bool = True,
        include_writes: bool = True,
    ) -> AsyncMemorySession:
        """Create an ergonomic AsyncMemorySession wrapper."""
        return AsyncMemorySession(
            self,
            user_id=user_id,
            org_id=org_id,
            agent_id=agent_id,
            session_id=session_id,
            freeze=freeze,
            include_memory_index=include_memory_index,
            include_recipes=include_recipes,
            include_writes=include_writes,
        )

    async def unfreeze_session(self, session_id: str) -> None:
        await asyncio.to_thread(self._sync.unfreeze_session, session_id)

    async def __aenter__(self) -> AsyncDreamMem:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await asyncio.to_thread(self._sync.close)

    async def build_turn_context(
        self,
        scope: Scope,
        *,
        session_id: str | None = None,
        freeze: bool = True,
        include_memory_index: bool = True,
        include_recipes: bool = True,
    ) -> str:
        return await asyncio.to_thread(
            self._sync.build_turn_context,
            scope,
            session_id=session_id,
            freeze=freeze,
            include_memory_index=include_memory_index,
            include_recipes=include_recipes,
        )

    def scrubber(self) -> StreamingContextScrubber:
        return self._sync.scrubber()

    def scrub_output(self, text: str) -> str:
        return self._sync.scrub_output(text)

    async def log_episode(self, episode: Episode) -> Episode:
        return await asyncio.to_thread(self._sync.log_episode, episode)

    async def log_turn(
        self,
        scope: Scope,
        user_message: str,
        assistant_message: str,
        *,
        tool_calls: list[dict[str, Any]] | None = None,
        status: EpisodeStatus = "success",
        verified: bool = False,
        rejected: bool = False,
        feedback_note: str | None = None,
        source: EpisodeSource = "interactive",
        parent_session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Episode:
        return await asyncio.to_thread(
            self._sync.log_turn,
            scope,
            user_message,
            assistant_message,
            tool_calls=tool_calls,
            status=status,
            verified=verified,
            rejected=rejected,
            feedback_note=feedback_note,
            source=source,
            parent_session_id=parent_session_id,
            metadata=metadata,
        )

    async def fetch(
        self,
        path: str,
        scope: Scope,
        *,
        include_archived: bool = False,
    ) -> DerivedFile:
        return await asyncio.to_thread(
            self._sync.fetch, path, scope, include_archived=include_archived
        )

    async def add(
        self,
        path: str,
        content: str,
        scope: Scope,
        *,
        summary: str = "",
        title: str = "",
        kind: FileKind = "note",
        pinned: bool = False,
        elevated: bool = False,
    ) -> DerivedFile:
        return await asyncio.to_thread(
            self._sync.add,
            path,
            content,
            scope,
            summary=summary,
            title=title,
            kind=kind,
            pinned=pinned,
            elevated=elevated,
        )

    async def update(
        self,
        path: str,
        scope: Scope,
        *,
        content: str | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
        summary: str | None = None,
        elevated: bool = False,
    ) -> DerivedFile:
        return await asyncio.to_thread(
            self._sync.update,
            path,
            scope,
            content=content,
            old_text=old_text,
            new_text=new_text,
            summary=summary,
            elevated=elevated,
        )

    async def delete(
        self,
        path: str,
        scope: Scope,
        *,
        reason: str = "",
        elevated: bool = False,
        force: bool = False,
    ) -> bool:
        return await asyncio.to_thread(
            self._sync.delete,
            path,
            scope,
            reason=reason,
            elevated=elevated,
            force=force,
        )

    async def search(
        self,
        query: str,
        scope: Scope,
        *,
        layer: SearchLayer | str = "all",
        limit: int = 5,
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 1,
    ) -> list[SearchHit]:
        return await asyncio.to_thread(
            self._sync.search,
            query,
            scope,
            layer=layer,
            limit=limit,
            after=after,
            before=before,
            context_window=context_window,
        )

    async def recall(
        self,
        query: str,
        scope: Scope,
        *,
        limit: int = 8,
        max_chars: int = 3000,
        layer: SearchLayer | str = "all",
        after: str | datetime | None = None,
        before: str | datetime | None = None,
        context_window: int = 0,
    ) -> str:
        return await asyncio.to_thread(
            self._sync.recall,
            query,
            scope,
            limit=limit,
            max_chars=max_chars,
            layer=layer,
            after=after,
            before=before,
            context_window=context_window,
        )

    async def read_episode_window(
        self,
        episode_id: str,
        *,
        scope: Scope,
        around_seq: int | None = None,
        window: int = 3,
    ) -> list[EpisodeEvent]:
        return await asyncio.to_thread(
            self._sync.read_episode_window,
            episode_id,
            scope=scope,
            around_seq=around_seq,
            window=window,
        )

    async def wait_for_dream(self, timeout: float | None = None) -> DreamReport | None:
        return await asyncio.to_thread(self._sync.wait_for_dream, timeout=timeout)

    async def load_recipe(self, slug: str, scope: Scope) -> str:
        return await asyncio.to_thread(self._sync.load_recipe, slug, scope)

    async def dream(
        self,
        *,
        scope: Scope | None = None,
        dry_run: bool = False,
        now: datetime | None = None,
    ) -> DreamReport:
        return await asyncio.to_thread(self._sync.dream, scope=scope, dry_run=dry_run, now=now)

    async def list_pending(
        self,
        *,
        status: MutationStatus | None = "pending",
        action: MutationAction | None = None,
    ) -> list[PendingMutation]:
        return await asyncio.to_thread(self._sync.list_pending, status=status, action=action)

    async def approve(self, mutation_id: str) -> PendingMutation:
        return await asyncio.to_thread(self._sync.approve, mutation_id)

    async def reject(self, mutation_id: str) -> PendingMutation:
        return await asyncio.to_thread(self._sync.reject, mutation_id)

    def get_tool_schemas(
        self,
        *,
        include_writes: bool = True,
        include_recipes: bool = True,
    ) -> list[dict[str, Any]]:
        return self._sync.get_tool_schemas(
            include_writes=include_writes, include_recipes=include_recipes
        )

    async def handle_tool_call(
        self,
        name: str,
        args: dict[str, Any] | str,
        scope: Scope,
    ) -> str:
        return await asyncio.to_thread(self._sync.handle_tool_call, name, args, scope)
