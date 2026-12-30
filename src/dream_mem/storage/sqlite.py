"""Zero-config built-in SQLite + FTS5 storage backend for dream-mem."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import struct
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

from dream_mem.exceptions import StorageError
from dream_mem.models import (
    DerivedFile,
    DreamReport,
    Episode,
    EpisodeEvent,
    EpisodeSource,
    EpisodeStatus,
    EventRole,
    EventType,
    FileKind,
    FileRevision,
    FileStatus,
    MemoryTier,
    MutationAction,
    MutationStatus,
    PendingMutation,
    Recipe,
    RecipeStatus,
    Scope,
    SearchHit,
    TrustLevel,
    new_id,
    utc_now,
)

_DEMOTED_SOURCES: frozenset[str] = frozenset({"cron", "subagent"})
_DEMOTION_FACTOR = 0.25
_AND_BOOST_FACTOR = 1.25
_MAX_FTS_TOKENS = 16
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_RELATIVE_BOUND_RE = re.compile(r"^(\d+)\s*(m|h|d|w)$", re.IGNORECASE)
_RELATIVE_UNIT_SECONDS: dict[str, int] = {
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 604800,
}
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "said",
        "say",
        "she",
        "that",
        "the",
        "their",
        "them",
        "there",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    org_id TEXT,
    user_id TEXT,
    agent_id TEXT,
    session_id TEXT,
    parent_session_id TEXT,
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    trust_level TEXT NOT NULL,
    feedback_note TEXT,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    dreamed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_episodes_dreamed ON episodes(dreamed_at);
CREATE INDEX IF NOT EXISTS idx_episodes_tenant ON episodes(org_id, user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_episodes_trust ON episodes(trust_level, dreamed_at);
CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id);
CREATE INDEX IF NOT EXISTS idx_episodes_parent_session
    ON episodes(parent_session_id) WHERE parent_session_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS episode_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    event_type TEXT NOT NULL,
    surface INTEGER NOT NULL,
    content TEXT NOT NULL,
    tool_name TEXT,
    tool_args_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(episode_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_events_episode ON episode_events(episode_id, seq);

CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    content,
    tool_name,
    content='episode_events',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS episodes_fts_ai AFTER INSERT ON episode_events BEGIN
    INSERT INTO episodes_fts(rowid, content, tool_name)
    VALUES (new.id, new.content, coalesce(new.tool_name, ''));
END;

CREATE TRIGGER IF NOT EXISTS episodes_fts_ad AFTER DELETE ON episode_events BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, content, tool_name)
    VALUES ('delete', old.id, old.content, coalesce(old.tool_name, ''));
END;

CREATE TRIGGER IF NOT EXISTS episodes_fts_au AFTER UPDATE ON episode_events BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, content, tool_name)
    VALUES ('delete', old.id, old.content, coalesce(old.tool_name, ''));
    INSERT INTO episodes_fts(rowid, content, tool_name)
    VALUES (new.id, new.content, coalesce(new.tool_name, ''));
END;

CREATE TABLE IF NOT EXISTS derived_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    scope_tier TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    version INTEGER NOT NULL DEFAULT 1,
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_derived_status ON derived_files(status, kind);

CREATE VIRTUAL TABLE IF NOT EXISTS derived_fts USING fts5(
    path,
    title,
    summary,
    content,
    content='derived_files',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS derived_fts_ai AFTER INSERT ON derived_files BEGIN
    INSERT INTO derived_fts(rowid, path, title, summary, content)
    VALUES (new.id, new.path, new.title, new.summary, new.content);
END;

CREATE TRIGGER IF NOT EXISTS derived_fts_ad AFTER DELETE ON derived_files BEGIN
    INSERT INTO derived_fts(derived_fts, rowid, path, title, summary, content)
    VALUES ('delete', old.id, old.path, old.title, old.summary, old.content);
END;

CREATE TRIGGER IF NOT EXISTS derived_fts_au AFTER UPDATE ON derived_files BEGIN
    INSERT INTO derived_fts(derived_fts, rowid, path, title, summary, content)
    VALUES ('delete', old.id, old.path, old.title, old.summary, old.content);
    INSERT INTO derived_fts(rowid, path, title, summary, content)
    VALUES (new.id, new.path, new.title, new.summary, new.content);
END;

CREATE TABLE IF NOT EXISTS file_revisions (
    revision_id TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    version INTEGER NOT NULL,
    content TEXT NOT NULL,
    summary TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(path, version)
);
CREATE INDEX IF NOT EXISTS idx_revisions_path ON file_revisions(path, version DESC);

CREATE TABLE IF NOT EXISTS recipes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL,
    scope_tier TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    scope_line TEXT NOT NULL,
    prose_body TEXT NOT NULL,
    required_tools_json TEXT NOT NULL,
    applicable_when_json TEXT NOT NULL,
    not_applicable_when_json TEXT NOT NULL,
    status TEXT NOT NULL,
    version INTEGER NOT NULL,
    source_episode_ids_json TEXT NOT NULL,
    verification_notes TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    usage_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(scope_tier, owner_id, slug)
);
CREATE INDEX IF NOT EXISTS idx_recipes_status ON recipes(status, scope_tier, owner_id);

CREATE VIRTUAL TABLE IF NOT EXISTS recipes_fts USING fts5(
    slug,
    scope_line,
    prose_body,
    content='recipes',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS recipes_fts_ai AFTER INSERT ON recipes BEGIN
    INSERT INTO recipes_fts(rowid, slug, scope_line, prose_body)
    VALUES (new.id, new.slug, new.scope_line, new.prose_body);
END;

CREATE TRIGGER IF NOT EXISTS recipes_fts_ad AFTER DELETE ON recipes BEGIN
    INSERT INTO recipes_fts(recipes_fts, rowid, slug, scope_line, prose_body)
    VALUES ('delete', old.id, old.slug, old.scope_line, old.prose_body);
END;

CREATE TRIGGER IF NOT EXISTS recipes_fts_au AFTER UPDATE ON recipes BEGIN
    INSERT INTO recipes_fts(recipes_fts, rowid, slug, scope_line, prose_body)
    VALUES ('delete', old.id, old.slug, old.scope_line, old.prose_body);
    INSERT INTO recipes_fts(rowid, slug, scope_line, prose_body)
    VALUES (new.id, new.slug, new.scope_line, new.prose_body);
END;

CREATE TABLE IF NOT EXISTS pending_mutations (
    id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    scope_tier TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    actor TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    resolved_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_pending_status ON pending_mutations(status, created_at);

CREATE TABLE IF NOT EXISTS dream_runs (
    run_id TEXT PRIMARY KEY,
    report_json TEXT NOT NULL,
    started_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_dream_runs_started ON dream_runs(started_at DESC);

CREATE TABLE IF NOT EXISTS embeddings (
    layer TEXT NOT NULL,
    target TEXT NOT NULL,
    owner_scope TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    vector_json TEXT NOT NULL DEFAULT '',
    vector_blob BLOB,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (layer, target)
);
CREATE INDEX IF NOT EXISTS idx_embeddings_layer ON embeddings(layer);
CREATE INDEX IF NOT EXISTS idx_embeddings_layer_owner ON embeddings(layer, owner_scope);
"""


def _to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


def _from_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def parse_time_bound(
    value: str | datetime | None,
    *,
    now: datetime | None = None,
) -> datetime | None:
    """Parse an ISO date/datetime or relative duration (e.g. '30m', '24h', '7d', '2w') to UTC."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    text = value.strip()
    if not text:
        return None
    rel = _RELATIVE_BOUND_RE.match(text)
    if rel:
        amount = int(rel.group(1))
        unit = rel.group(2).lower()
        ref = now if now is not None else utc_now()
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=UTC)
        return ref.astimezone(UTC) - timedelta(seconds=amount * _RELATIVE_UNIT_SECONDS[unit])
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid time bound {value!r}: expected ISO date/datetime (e.g. '2026-12-01') "
            "or relative duration (e.g. '30m', '24h', '7d', '2w')"
        ) from exc
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pack_vector_f32(vector: list[float]) -> bytes:
    if not vector:
        return b""
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack_vector_f32(blob: bytes | memoryview) -> list[float]:
    raw = bytes(blob)
    if not raw:
        return []
    if len(raw) % 4 != 0:
        raise StorageError(f"Corrupt float32 embedding BLOB length: {len(raw)}")
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def _extract_query_terms(query: str) -> list[str]:
    """Extract deduplicated non-stopword query terms (bounded to _MAX_FTS_TOKENS)."""
    raw_tokens: list[str] = []
    seen: set[str] = set()
    for match in _WORD_RE.finditer(query):
        tok = match.group(0)
        lowered = tok.lower()
        if lowered not in seen:
            seen.add(lowered)
            raw_tokens.append(tok)
    if not raw_tokens:
        return []
    filtered = [tok for tok in raw_tokens if tok.lower() not in _STOPWORDS]
    return (filtered if filtered else raw_tokens)[:_MAX_FTS_TOKENS]


def _term_coverage(text: str, terms: list[str]) -> tuple[list[str], list[str]]:
    """Classify query terms as matched or missing against *text* (light stem match)."""
    low = text.lower()
    matched: list[str] = []
    missing: list[str] = []
    for term in terms:
        tl = term.lower()
        stem = tl[:4] if len(tl) >= 5 else tl
        if tl in low or (len(stem) >= 4 and stem in low):
            matched.append(term)
        else:
            missing.append(term)
    return matched, missing


def _build_fts_queries(query: str) -> tuple[str, str]:
    """Return ``(and_query, or_query)`` with stopword filtering and safe FTS5 quoting."""
    chosen = _extract_query_terms(query)
    if not chosen:
        return "", ""
    quoted = [f'"{tok}"' for tok in chosen]
    and_query = " AND ".join(quoted) if len(quoted) > 1 else ""
    or_query = " OR ".join(quoted)
    return and_query, or_query


def _bm25_to_score(raw_bm25: float) -> float:
    """Convert SQLite FTS5 bm25() (more negative = better) into positive relevance."""
    return max(1e-6, -float(raw_bm25))


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 16)].rstrip() + "... [truncated]"


_PORTER_MIGRATION_SQL = {
    "episodes_fts": """
        DROP TRIGGER IF EXISTS episodes_fts_ai;
        DROP TRIGGER IF EXISTS episodes_fts_ad;
        DROP TRIGGER IF EXISTS episodes_fts_au;
        DROP TABLE IF EXISTS episodes_fts;
        CREATE VIRTUAL TABLE episodes_fts USING fts5(
            content,
            tool_name,
            content='episode_events',
            content_rowid='id',
            tokenize='porter unicode61'
        );
        CREATE TRIGGER episodes_fts_ai AFTER INSERT ON episode_events BEGIN
            INSERT INTO episodes_fts(rowid, content, tool_name)
            VALUES (new.id, new.content, coalesce(new.tool_name, ''));
        END;
        CREATE TRIGGER episodes_fts_ad AFTER DELETE ON episode_events BEGIN
            INSERT INTO episodes_fts(episodes_fts, rowid, content, tool_name)
            VALUES ('delete', old.id, old.content, coalesce(old.tool_name, ''));
        END;
        CREATE TRIGGER episodes_fts_au AFTER UPDATE ON episode_events BEGIN
            INSERT INTO episodes_fts(episodes_fts, rowid, content, tool_name)
            VALUES ('delete', old.id, old.content, coalesce(old.tool_name, ''));
            INSERT INTO episodes_fts(rowid, content, tool_name)
            VALUES (new.id, new.content, coalesce(new.tool_name, ''));
        END;
        INSERT INTO episodes_fts(episodes_fts) VALUES('rebuild');
    """,
    "derived_fts": """
        DROP TRIGGER IF EXISTS derived_fts_ai;
        DROP TRIGGER IF EXISTS derived_fts_ad;
        DROP TRIGGER IF EXISTS derived_fts_au;
        DROP TABLE IF EXISTS derived_fts;
        CREATE VIRTUAL TABLE derived_fts USING fts5(
            path,
            title,
            summary,
            content,
            content='derived_files',
            content_rowid='id',
            tokenize='porter unicode61'
        );
        CREATE TRIGGER derived_fts_ai AFTER INSERT ON derived_files BEGIN
            INSERT INTO derived_fts(rowid, path, title, summary, content)
            VALUES (new.id, new.path, new.title, new.summary, new.content);
        END;
        CREATE TRIGGER derived_fts_ad AFTER DELETE ON derived_files BEGIN
            INSERT INTO derived_fts(derived_fts, rowid, path, title, summary, content)
            VALUES ('delete', old.id, old.path, old.title, old.summary, old.content);
        END;
        CREATE TRIGGER derived_fts_au AFTER UPDATE ON derived_files BEGIN
            INSERT INTO derived_fts(derived_fts, rowid, path, title, summary, content)
            VALUES ('delete', old.id, old.path, old.title, old.summary, old.content);
            INSERT INTO derived_fts(rowid, path, title, summary, content)
            VALUES (new.id, new.path, new.title, new.summary, new.content);
        END;
        INSERT INTO derived_fts(derived_fts) VALUES('rebuild');
    """,
    "recipes_fts": """
        DROP TRIGGER IF EXISTS recipes_fts_ai;
        DROP TRIGGER IF EXISTS recipes_fts_ad;
        DROP TRIGGER IF EXISTS recipes_fts_au;
        DROP TABLE IF EXISTS recipes_fts;
        CREATE VIRTUAL TABLE recipes_fts USING fts5(
            slug,
            scope_line,
            prose_body,
            content='recipes',
            content_rowid='id',
            tokenize='porter unicode61'
        );
        CREATE TRIGGER recipes_fts_ai AFTER INSERT ON recipes BEGIN
            INSERT INTO recipes_fts(rowid, slug, scope_line, prose_body)
            VALUES (new.id, new.slug, new.scope_line, new.prose_body);
        END;
        CREATE TRIGGER recipes_fts_ad AFTER DELETE ON recipes BEGIN
            INSERT INTO recipes_fts(recipes_fts, rowid, slug, scope_line, prose_body)
            VALUES ('delete', old.id, old.slug, old.scope_line, old.prose_body);
        END;
        CREATE TRIGGER recipes_fts_au AFTER UPDATE ON recipes BEGIN
            INSERT INTO recipes_fts(recipes_fts, rowid, slug, scope_line, prose_body)
            VALUES ('delete', old.id, old.slug, old.scope_line, old.prose_body);
            INSERT INTO recipes_fts(rowid, slug, scope_line, prose_body)
            VALUES (new.id, new.slug, new.scope_line, new.prose_body);
        END;
        INSERT INTO recipes_fts(recipes_fts) VALUES('rebuild');
    """,
}


class SQLiteBackend:
    """Single-file SQLite + FTS5 persistence backend using Python's stdlib sqlite3."""

    def __init__(self, db_path: Path | str = Path(".dream-mem/memory.db")) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._read_local = threading.local()
        self._read_conns: list[sqlite3.Connection] = []
        self._read_conns_lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_fts_to_porter()
            self._migrate_embeddings_to_blob()
            self._conn.commit()

    def _migrate_embeddings_to_blob(self) -> None:
        """Upgrade legacy JSON-text embeddings to compact little-endian float32 BLOBs."""
        cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(embeddings)").fetchall()
        }
        if "vector_blob" not in cols:
            self._conn.execute("ALTER TABLE embeddings ADD COLUMN vector_blob BLOB;")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_embeddings_layer_owner "
            "ON embeddings(layer, owner_scope);"
        )
        legacy_rows = self._conn.execute(
            "SELECT layer, target, vector_json FROM embeddings "
            "WHERE vector_blob IS NULL AND vector_json != ''"
        ).fetchall()
        for row in legacy_rows:
            vec = [float(v) for v in json.loads(row["vector_json"])]
            self._conn.execute(
                "UPDATE embeddings SET vector_blob = ?, vector_json = '' "
                "WHERE layer = ? AND target = ?",
                (_pack_vector_f32(vec), row["layer"], row["target"]),
            )

    def _migrate_fts_to_porter(self) -> None:
        """Upgrade pre-v0.3 unicode61 FTS5 virtual tables to porter unicode61 in place."""
        for table_name, rebuild_sql in _PORTER_MIGRATION_SQL.items():
            row = self._conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table_name,),
            ).fetchone()
            if row is None or not row["sql"]:
                continue
            if "porter" not in str(row["sql"]).lower():
                self._conn.executescript(rebuild_sql)

    def _read_conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._read_local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                f"file:{self.db_path.as_posix()}?mode=ro",
                uri=True,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000;")
            self._read_local.conn = conn
            with self._read_conns_lock:
                if self._closed:
                    conn.close()
                    raise StorageError("SQLiteBackend connection is already closed")
                self._read_conns.append(conn)
        return conn

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            with self._lock:
                self._ensure_open()
                yield self._conn
            return
        self._ensure_open()
        yield self._read_conn()

    def __enter__(self) -> SQLiteBackend:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the writer and all thread-local read-only SQLite connections (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with self._read_conns_lock:
                conns = list(self._read_conns)
                self._read_conns.clear()
            for rconn in conns:
                rconn.close()
            self._conn.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise StorageError("SQLiteBackend connection is already closed")

    # --- Episodic layer ---

    def append_episode(self, episode: Episode) -> Episode:
        with self._lock:
            self._ensure_open()
            try:
                self._conn.execute(
                    """
                    INSERT INTO episodes (
                        id, org_id, user_id, agent_id, session_id, parent_session_id,
                        source, status, trust_level, feedback_note, metadata_json,
                        created_at, dreamed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        episode.id,
                        episode.scope.org_id,
                        episode.scope.user_id,
                        episode.scope.agent_id,
                        episode.scope.session_id,
                        episode.parent_session_id,
                        episode.source,
                        episode.status,
                        episode.trust_level,
                        episode.feedback_note,
                        json.dumps(episode.metadata, ensure_ascii=False),
                        _to_iso(episode.created_at),
                        _to_iso(episode.dreamed_at),
                    ),
                )
                for ev in episode.events:
                    self._conn.execute(
                        """
                        INSERT INTO episode_events (
                            episode_id, seq, role, event_type, surface,
                            content, tool_name, tool_args_json, error, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            episode.id,
                            ev.seq,
                            ev.role,
                            ev.event_type,
                            1 if ev.surface else 0,
                            ev.content,
                            ev.tool_name,
                            json.dumps(ev.tool_args, ensure_ascii=False)
                            if ev.tool_args is not None
                            else None,
                            ev.error,
                            _to_iso(ev.created_at),
                        ),
                    )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise StorageError(f"Failed to append episode {episode.id}: {exc}") from exc
        return episode

    def _row_to_episode(self, row: sqlite3.Row, events: list[EpisodeEvent]) -> Episode:
        return Episode(
            id=row["id"],
            scope=Scope(
                org_id=row["org_id"],
                user_id=row["user_id"],
                agent_id=row["agent_id"],
                session_id=row["session_id"],
            ),
            source=cast(EpisodeSource, row["source"]),
            parent_session_id=row["parent_session_id"],
            status=cast(EpisodeStatus, row["status"]),
            trust_level=cast(TrustLevel, row["trust_level"]),
            feedback_note=row["feedback_note"],
            events=events,
            metadata=json.loads(row["metadata_json"]),
            created_at=_from_iso(row["created_at"]) or utc_now(),
            dreamed_at=_from_iso(row["dreamed_at"]),
        )

    def _load_events(self, conn: sqlite3.Connection, episode_id: str) -> list[EpisodeEvent]:
        rows = conn.execute(
            "SELECT * FROM episode_events WHERE episode_id = ? ORDER BY seq ASC",
            (episode_id,),
        ).fetchall()
        return [
            EpisodeEvent(
                seq=r["seq"],
                role=cast(EventRole, r["role"]),
                event_type=cast(EventType, r["event_type"]),
                surface=bool(r["surface"]),
                content=r["content"],
                tool_name=r["tool_name"],
                tool_args=json.loads(r["tool_args_json"]) if r["tool_args_json"] else None,
                error=r["error"],
                created_at=_from_iso(r["created_at"]) or utc_now(),
            )
            for r in rows
        ]

    def get_episode(self, episode_id: str) -> Episode | None:
        with self._reader() as conn:
            row = conn.execute(
                "SELECT * FROM episodes WHERE id = ?", (episode_id,)
            ).fetchone()
            if row is None:
                return None
            return self._row_to_episode(row, self._load_events(conn, episode_id))

    def list_episodes(
        self,
        *,
        scope: Scope | None = None,
        undreamed_only: bool = False,
        trust_level: TrustLevel | None = None,
        source: EpisodeSource | None = None,
        limit: int = 100,
    ) -> list[Episode]:
        clauses: list[str] = []
        params: list[Any] = []
        if undreamed_only:
            clauses.append("dreamed_at IS NULL")
        if trust_level is not None:
            clauses.append("trust_level = ?")
            params.append(trust_level)
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        if scope is not None:
            if scope.org_id is not None:
                clauses.append("org_id = ?")
                params.append(scope.org_id)
            if scope.user_id is not None:
                clauses.append("user_id = ?")
                params.append(scope.user_id)
            if scope.agent_id is not None:
                clauses.append("agent_id = ?")
                params.append(scope.agent_id)
            if scope.session_id is not None:
                clauses.append("session_id = ?")
                params.append(scope.session_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM episodes {where} ORDER BY created_at ASC LIMIT ?"
        params.append(limit)
        with self._reader() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_episode(row, self._load_events(conn, row["id"])) for row in rows]

    def mark_episodes_dreamed(self, episode_ids: list[str], dreamed_at: datetime) -> int:
        if not episode_ids:
            return 0
        iso = _to_iso(dreamed_at)
        placeholders = ", ".join("?" for _ in episode_ids)
        with self._lock:
            self._ensure_open()
            cursor = self._conn.execute(
                f"UPDATE episodes SET dreamed_at = ? WHERE id IN ({placeholders})",
                [iso, *episode_ids],
            )
            self._conn.commit()
            return int(cursor.rowcount)

    def _resolve_root_session(self, session_id: str | None, parent_map: dict[str, str]) -> str:
        if not session_id:
            return ""
        cur = session_id
        visited: set[str] = set()
        while cur in parent_map and cur not in visited:
            visited.add(cur)
            parent = parent_map[cur]
            if not parent:
                break
            cur = parent
        return cur

    def _hydrate_episode_window(
        self,
        conn: sqlite3.Connection,
        episode_id: str,
        matched_seq: int,
        context_window: int,
        max_snippet_chars: int,
    ) -> tuple[str, list[int]]:
        if context_window <= 0:
            row = conn.execute(
                "SELECT role, content, tool_name FROM episode_events "
                "WHERE episode_id = ? AND seq = ?",
                (episode_id, matched_seq),
            ).fetchone()
            if row is None:
                return "", [matched_seq]
            raw = row["content"] or row["tool_name"] or ""
            return _truncate(raw, max_snippet_chars), [matched_seq]
        lo = matched_seq - context_window
        hi = matched_seq + context_window
        rows = conn.execute(
            """
            SELECT seq, role, surface, content, tool_name
            FROM episode_events
            WHERE episode_id = ? AND seq BETWEEN ? AND ?
            ORDER BY seq ASC
            """,
            (episode_id, lo, hi),
        ).fetchall()
        selected = [
            r for r in rows if bool(r["surface"]) or int(r["seq"]) == matched_seq
        ]
        if not selected:
            selected = list(rows)
        entries: list[tuple[int, str]] = []
        matched_idx = -1
        for r in selected:
            body = (r["content"] or r["tool_name"] or "").strip()
            if not body:
                continue
            seq_val = int(r["seq"])
            if seq_val == matched_seq:
                matched_idx = len(entries)
            entries.append((seq_val, f"[{r['role']}] {body}"))
        if not entries:
            return "", [matched_seq]

        # Preserve matched_seq intact first so verbose preceding neighbors never clip it away.
        if matched_idx >= 0:
            m_seq, m_raw = entries[matched_idx]
            m_line = _truncate(m_raw, max_snippet_chars)
            remaining = max_snippet_chars - len(m_line) - 1
            neighbors = [i for i in range(len(entries)) if i != matched_idx]
            if remaining > 80 and neighbors:
                per_neighbor = max(80, remaining // len(neighbors))
                rendered: list[str] = []
                seqs: list[int] = []
                for idx, (seq_val, raw_line) in enumerate(entries):
                    seqs.append(seq_val)
                    rendered.append(
                        m_line if idx == matched_idx else _truncate(raw_line, per_neighbor)
                    )
                return _truncate("\n".join(rendered), max_snippet_chars), seqs
            return m_line, [m_seq]

        seqs = [seq_val for seq_val, _ in entries]
        lines = [raw_line for _, raw_line in entries]
        return _truncate("\n".join(lines), max_snippet_chars), seqs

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
        and_query, or_query = _build_fts_queries(query)
        terms = _extract_query_terms(query)
        if not or_query:
            return []
        base_clauses: list[str] = []
        base_params: list[Any] = []
        # Strict tenant isolation: never surface another user's or org's episodes.
        if scope.org_id is not None:
            if strict_org_user_isolation:
                base_clauses.append("e.org_id = ?")
            else:
                base_clauses.append("(e.org_id IS NULL OR e.org_id = ?)")
            base_params.append(scope.org_id)
        else:
            base_clauses.append("e.org_id IS NULL")
        if scope.user_id is not None:
            base_clauses.append("(e.user_id IS NULL OR e.user_id = ?)")
            base_params.append(scope.user_id)
        else:
            base_clauses.append("e.user_id IS NULL")
        if after is not None:
            base_clauses.append("e.created_at >= ?")
            base_params.append(_to_iso(after))
        if before is not None:
            base_clauses.append("e.created_at < ?")
            base_params.append(_to_iso(before))

        scan_limit = max(limit * 8, 40)
        where_extra = " AND ".join(base_clauses)
        sql = f"""
            SELECT
                ev.episode_id,
                ev.seq,
                ev.role,
                ev.content,
                ev.tool_name,
                e.source,
                e.session_id,
                e.parent_session_id,
                e.trust_level,
                e.created_at,
                bm25(episodes_fts) AS rank
            FROM episodes_fts
            JOIN episode_events ev ON ev.id = episodes_fts.rowid
            JOIN episodes e ON e.id = ev.episode_id
            WHERE episodes_fts MATCH ? AND {where_extra}
            ORDER BY rank ASC
            LIMIT ?
        """
        passes: list[tuple[str, str, float]] = []
        if and_query:
            passes.append(("and", and_query, _AND_BOOST_FACTOR))
        passes.append(("or_fallback", or_query, 1.0))

        best_by_lineage: dict[str, tuple[float, str, sqlite3.Row]] = {}
        parent_map: dict[str, str] = {}
        with self._reader() as conn:
            pass_rows: list[tuple[str, float, list[sqlite3.Row]]] = []
            pending_parents: set[str] = set()
            for mode_name, fts_expr, boost in passes:
                rows = conn.execute(sql, [fts_expr, *base_params, scan_limit]).fetchall()
                pass_rows.append((mode_name, boost, rows))
                for row in rows:
                    sid = row["session_id"]
                    psid = row["parent_session_id"]
                    if sid and psid:
                        parent_map[sid] = psid
                        if psid not in parent_map:
                            pending_parents.add(psid)
                distinct_sids = {r["session_id"] or r["episode_id"] for r in rows}
                if len(distinct_sids) >= limit and not pending_parents:
                    break

            # Resolve ancestor session links lazily only for matched rows that have parents.
            for _hop in range(8):
                if not pending_parents:
                    break
                to_fetch = sorted(pending_parents)
                pending_parents.clear()
                placeholders = ", ".join("?" for _ in to_fetch)
                anc_rows = conn.execute(
                    f"SELECT DISTINCT session_id, parent_session_id FROM episodes "
                    f"WHERE session_id IN ({placeholders}) AND parent_session_id IS NOT NULL",
                    to_fetch,
                ).fetchall()
                for ar in anc_rows:
                    asid = ar["session_id"]
                    apsid = ar["parent_session_id"]
                    if asid and apsid and asid not in parent_map:
                        parent_map[asid] = apsid
                        if apsid not in parent_map:
                            pending_parents.add(apsid)

            for mode_name, boost, rows in pass_rows:
                for row in rows:
                    score = _bm25_to_score(row["rank"]) * boost
                    if row["source"] in _DEMOTED_SOURCES:
                        score *= _DEMOTION_FACTOR
                    root = self._resolve_root_session(row["session_id"], parent_map)
                    lineage_key = root or row["episode_id"]
                    existing = best_by_lineage.get(lineage_key)
                    if existing is None or score > existing[0]:
                        best_by_lineage[lineage_key] = (score, mode_name, row)
                if len(best_by_lineage) >= limit:
                    break

            if len(best_by_lineage) > 1:
                chrono_keys = sorted(
                    best_by_lineage.keys(),
                    key=lambda k: str(best_by_lineage[k][2]["created_at"] or ""),
                )
                denom = len(chrono_keys) - 1
                for rank_idx, lk in enumerate(chrono_keys):
                    sc_val, mode_val, r_val = best_by_lineage[lk]
                    best_by_lineage[lk] = (
                        sc_val * (1.0 + 0.06 * (rank_idx / denom)),
                        mode_val,
                        r_val,
                    )

            top_entries = sorted(
                best_by_lineage.items(), key=lambda item: item[1][0], reverse=True
            )[:limit]
            hits: list[SearchHit] = []
            for lineage_key, (score, mode_name, row) in top_entries:
                matched_seq = int(row["seq"])
                snippet, window_seqs = self._hydrate_episode_window(
                    conn, row["episode_id"], matched_seq, context_window, max_snippet_chars
                )
                matched_terms, missing_terms = _term_coverage(snippet, terms)
                hits.append(
                    SearchHit(
                        layer="episodic",
                        target=f"{row['episode_id']}#seq={matched_seq}",
                        title=row["tool_name"] or f"{row['role']} message",
                        snippet=snippet,
                        score=score,
                        metadata={
                            "episode_id": row["episode_id"],
                            "session_id": row["session_id"],
                            "lineage_root": lineage_key,
                            "source": row["source"],
                            "trust_level": row["trust_level"],
                            "created_at": row["created_at"],
                            "matched_seq": matched_seq,
                            "window_seqs": window_seqs,
                            "match_mode": mode_name,
                            "matched_terms": matched_terms,
                            "missing_terms": missing_terms,
                            "raw_bm25": score,
                        },
                    )
                )
        return hits

    # --- Derived virtual filesystem ---

    def _row_to_file(self, row: sqlite3.Row) -> DerivedFile:
        return DerivedFile(
            path=row["path"],
            scope_tier=cast(MemoryTier, row["scope_tier"]),
            owner_id=row["owner_id"],
            kind=cast(FileKind, row["kind"]),
            title=row["title"],
            summary=row["summary"],
            content=row["content"],
            content_hash=row["content_hash"],
            pinned=bool(row["pinned"]),
            status=cast(FileStatus, row["status"]),
            version=row["version"],
            access_count=row["access_count"],
            last_accessed_at=_from_iso(row["last_accessed_at"]),
            created_at=_from_iso(row["created_at"]) or utc_now(),
            updated_at=_from_iso(row["updated_at"]) or utc_now(),
        )

    def get_file(self, path: str) -> DerivedFile | None:
        with self._reader() as conn:
            row = conn.execute(
                "SELECT * FROM derived_files WHERE path = ?", (path,)
            ).fetchone()
            return self._row_to_file(row) if row is not None else None

    def put_file(
        self,
        file: DerivedFile,
        *,
        actor: str = "agent",
        reason: str = "write",
        preserve_updated_at: bool = False,
    ) -> DerivedFile:
        now = utc_now()
        digest = file.content_hash or _content_hash(file.content)
        with self._lock:
            self._ensure_open()
            existing = self._conn.execute(
                "SELECT version, created_at, updated_at, access_count, last_accessed_at "
                "FROM derived_files WHERE path = ?",
                (file.path,),
            ).fetchone()
            try:
                if existing is None:
                    version = 1
                    created_at = file.created_at or now
                    updated_at_iso = _to_iso(now)
                    self._conn.execute(
                        """
                        INSERT INTO derived_files (
                            path, scope_tier, owner_id, kind, title, summary, content,
                            content_hash, pinned, status, version, access_count,
                            last_accessed_at, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            file.path,
                            file.scope_tier,
                            file.owner_id,
                            file.kind,
                            file.title,
                            file.summary,
                            file.content,
                            digest,
                            1 if file.pinned else 0,
                            file.status,
                            version,
                            file.access_count,
                            _to_iso(file.last_accessed_at),
                            _to_iso(created_at),
                            updated_at_iso,
                        ),
                    )
                else:
                    version = int(existing["version"]) + 1
                    created_at = _from_iso(existing["created_at"]) or now
                    updated_at_iso = (
                        existing["updated_at"] if preserve_updated_at else _to_iso(now)
                    )
                    self._conn.execute(
                        """
                        UPDATE derived_files SET
                            scope_tier = ?, owner_id = ?, kind = ?, title = ?, summary = ?,
                            content = ?, content_hash = ?, pinned = ?, status = ?,
                            version = ?, updated_at = ?
                        WHERE path = ?
                        """,
                        (
                            file.scope_tier,
                            file.owner_id,
                            file.kind,
                            file.title,
                            file.summary,
                            file.content,
                            digest,
                            1 if file.pinned else 0,
                            file.status,
                            version,
                            updated_at_iso,
                            file.path,
                        ),
                    )
                self._conn.execute(
                    """
                    INSERT INTO file_revisions (
                        revision_id, path, version, content, summary, actor, reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (new_id(), file.path, version, file.content, file.summary, actor, reason,
                     _to_iso(now)),
                )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise StorageError(f"Failed to write file {file.path}: {exc}") from exc
            row = self._conn.execute(
                "SELECT * FROM derived_files WHERE path = ?", (file.path,)
            ).fetchone()
            return self._row_to_file(row)

    def list_files(
        self,
        *,
        prefixes: tuple[str, ...] | None = None,
        status: FileStatus | None = None,
        kind: FileKind | None = None,
    ) -> list[DerivedFile]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if prefixes is not None:
            if not prefixes:
                return []
            prefix_clauses = ["path LIKE ?" for _ in prefixes]
            clauses.append(f"({' OR '.join(prefix_clauses)})")
            params.extend(f"{prefix}%" for prefix in prefixes)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM derived_files {where} ORDER BY path ASC"
        with self._reader() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_file(row) for row in rows]

    def delete_file(self, path: str, *, actor: str = "agent", reason: str = "archive") -> bool:
        existing = self.get_file(path)
        if existing is None or existing.status == "archived":
            return False
        archived = existing.model_copy(update={"status": "archived"})
        self.put_file(archived, actor=actor, reason=reason)
        self.delete_embedding("derived", path)
        return True

    def list_revisions(self, path: str, *, limit: int = 20) -> list[FileRevision]:
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT * FROM file_revisions WHERE path = ? ORDER BY version DESC LIMIT ?",
                (path, limit),
            ).fetchall()
        return [
            FileRevision(
                revision_id=r["revision_id"],
                path=r["path"],
                version=r["version"],
                content=r["content"],
                summary=r["summary"],
                actor=r["actor"],
                reason=r["reason"],
                created_at=_from_iso(r["created_at"]) or utc_now(),
            )
            for r in rows
        ]

    def restore_revision(
        self,
        path: str,
        version: int,
        *,
        actor: str = "admin",
        reason: str = "rollback",
    ) -> DerivedFile:
        with self._lock:
            self._ensure_open()
            rev_row = self._conn.execute(
                "SELECT * FROM file_revisions WHERE path = ? AND version = ?",
                (path, version),
            ).fetchone()
            if rev_row is None:
                raise StorageError(f"Revision v{version} not found for {path}")
            current = self.get_file(path)
            if current is None:
                raise StorageError(f"Derived file not found: {path}")
        restored = current.model_copy(
            update={
                "content": rev_row["content"],
                "summary": rev_row["summary"],
                "content_hash": _content_hash(rev_row["content"]),
                "status": "active",
            }
        )
        return self.put_file(restored, actor=actor, reason=f"{reason} (from v{version})")

    def record_file_access(self, path: str, accessed_at: datetime) -> None:
        with self._lock:
            self._ensure_open()
            self._conn.execute(
                """
                UPDATE derived_files
                SET access_count = access_count + 1, last_accessed_at = ?
                WHERE path = ?
                """,
                (_to_iso(accessed_at), path),
            )
            self._conn.commit()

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
        and_query, or_query = _build_fts_queries(query)
        terms = _extract_query_terms(query)
        if not or_query or not prefixes:
            return []
        prefix_sql = " OR ".join("d.path LIKE ?" for _ in prefixes)
        extra_clauses = [f"({prefix_sql})"]
        base_params: list[Any] = [f"{p}%" for p in prefixes]
        if after is not None:
            extra_clauses.append("d.updated_at >= ?")
            base_params.append(_to_iso(after))
        if before is not None:
            extra_clauses.append("d.updated_at < ?")
            base_params.append(_to_iso(before))
        where_extra = " AND ".join(extra_clauses)
        scan_limit = max(limit * 4, 20)
        sql = f"""
            SELECT d.path, d.title, d.summary, d.content, d.kind, d.scope_tier, d.updated_at,
                   snippet(derived_fts, 3, '', '', ' ... ', 40) AS body_snip,
                   bm25(derived_fts) AS rank
            FROM derived_fts
            JOIN derived_files d ON d.id = derived_fts.rowid
            WHERE derived_fts MATCH ?
              AND d.status = 'active'
              AND d.kind != 'index'
              AND {where_extra}
            ORDER BY rank ASC
            LIMIT ?
        """
        # Restrict match to title/summary/content so /users/<user_id>/ path prefixes
        # never cause every file owned by a user to match queries mentioning their name.
        passes: list[tuple[str, str, float]] = []
        if and_query:
            passes.append(("and", f"{{title summary content}} : ({and_query})", _AND_BOOST_FACTOR))
        passes.append(("or_fallback", f"{{title summary content}} : ({or_query})", 1.0))

        best_by_path: dict[str, SearchHit] = {}
        with self._reader() as conn:
            for mode_name, fts_expr, boost in passes:
                rows = conn.execute(sql, [fts_expr, *base_params, scan_limit]).fetchall()
                for row in rows:
                    score = _bm25_to_score(row["rank"]) * boost
                    path = row["path"]
                    existing = best_by_path.get(path)
                    if existing is None or score > existing.score:
                        snip_parts: list[str] = []
                        summary = str(row["summary"] or "").strip()
                        body_snip = str(row["body_snip"] or "").strip()
                        if summary:
                            snip_parts.append(summary)
                        if body_snip and body_snip not in summary:
                            snip_parts.append(body_snip)
                        elif not snip_parts:
                            snip_parts.append(str(row["content"] or ""))
                        snippet = _truncate("\n".join(snip_parts), max_snippet_chars)
                        matched_terms, missing_terms = _term_coverage(
                            f"{row['title']} {summary} {row['content']}", terms
                        )
                        best_by_path[path] = SearchHit(
                            layer="derived",
                            target=path,
                            title=row["title"] or path,
                            snippet=snippet,
                            score=score,
                            metadata={
                                "kind": row["kind"],
                                "scope_tier": row["scope_tier"],
                                "updated_at": row["updated_at"],
                                "match_mode": mode_name,
                                "matched_terms": matched_terms,
                                "missing_terms": missing_terms,
                                "raw_bm25": score,
                            },
                        )
                if len(best_by_path) >= limit:
                    break
        return sorted(best_by_path.values(), key=lambda h: h.score, reverse=True)[:limit]

    # --- Procedural recipes ---

    def _row_to_recipe(self, row: sqlite3.Row) -> Recipe:
        return Recipe(
            slug=row["slug"],
            scope_tier=cast(Literal["global", "org"], row["scope_tier"]),
            owner_id=row["owner_id"],
            scope_line=row["scope_line"],
            prose_body=row["prose_body"],
            required_tools=json.loads(row["required_tools_json"]),
            applicable_when=json.loads(row["applicable_when_json"]),
            not_applicable_when=json.loads(row["not_applicable_when_json"]),
            status=cast(RecipeStatus, row["status"]),
            version=row["version"],
            source_episode_ids=json.loads(row["source_episode_ids_json"]),
            verification_notes=row["verification_notes"],
            pinned=bool(row["pinned"]),
            usage_count=row["usage_count"],
            last_used_at=_from_iso(row["last_used_at"]),
            created_at=_from_iso(row["created_at"]) or utc_now(),
            updated_at=_from_iso(row["updated_at"]) or utc_now(),
        )

    def get_recipe(
        self,
        slug: str,
        *,
        scope_tier: str = "global",
        owner_id: str = "global",
    ) -> Recipe | None:
        with self._reader() as conn:
            row = conn.execute(
                "SELECT * FROM recipes WHERE scope_tier = ? AND owner_id = ? AND slug = ?",
                (scope_tier, owner_id, slug),
            ).fetchone()
            return self._row_to_recipe(row) if row is not None else None

    def upsert_recipe(self, recipe: Recipe) -> Recipe:
        now = utc_now()
        with self._lock:
            self._ensure_open()
            existing = self._conn.execute(
                "SELECT version, usage_count, last_used_at, created_at "
                "FROM recipes WHERE scope_tier = ? AND owner_id = ? AND slug = ?",
                (recipe.scope_tier, recipe.owner_id, recipe.slug),
            ).fetchone()
            try:
                if existing is None:
                    self._conn.execute(
                        """
                        INSERT INTO recipes (
                            slug, scope_tier, owner_id, scope_line, prose_body,
                            required_tools_json, applicable_when_json, not_applicable_when_json,
                            status, version, source_episode_ids_json, verification_notes,
                            pinned, usage_count, last_used_at, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            recipe.slug,
                            recipe.scope_tier,
                            recipe.owner_id,
                            recipe.scope_line,
                            recipe.prose_body,
                            json.dumps(recipe.required_tools, ensure_ascii=False),
                            json.dumps(recipe.applicable_when, ensure_ascii=False),
                            json.dumps(recipe.not_applicable_when, ensure_ascii=False),
                            recipe.status,
                            1,
                            json.dumps(recipe.source_episode_ids, ensure_ascii=False),
                            recipe.verification_notes,
                            1 if recipe.pinned else 0,
                            recipe.usage_count,
                            _to_iso(recipe.last_used_at),
                            _to_iso(recipe.created_at or now),
                            _to_iso(now),
                        ),
                    )
                else:
                    version = int(existing["version"]) + 1
                    self._conn.execute(
                        """
                        UPDATE recipes SET
                            scope_line = ?, prose_body = ?, required_tools_json = ?,
                            applicable_when_json = ?, not_applicable_when_json = ?,
                            status = ?, version = ?, source_episode_ids_json = ?,
                            verification_notes = ?, pinned = ?, updated_at = ?
                        WHERE scope_tier = ? AND owner_id = ? AND slug = ?
                        """,
                        (
                            recipe.scope_line,
                            recipe.prose_body,
                            json.dumps(recipe.required_tools, ensure_ascii=False),
                            json.dumps(recipe.applicable_when, ensure_ascii=False),
                            json.dumps(recipe.not_applicable_when, ensure_ascii=False),
                            recipe.status,
                            version,
                            json.dumps(recipe.source_episode_ids, ensure_ascii=False),
                            recipe.verification_notes,
                            1 if recipe.pinned else 0,
                            _to_iso(now),
                            recipe.scope_tier,
                            recipe.owner_id,
                            recipe.slug,
                        ),
                    )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise StorageError(f"Failed to upsert recipe {recipe.slug}: {exc}") from exc
            row = self._conn.execute(
                "SELECT * FROM recipes WHERE scope_tier = ? AND owner_id = ? AND slug = ?",
                (recipe.scope_tier, recipe.owner_id, recipe.slug),
            ).fetchone()
            return self._row_to_recipe(row)

    def list_recipes(
        self,
        *,
        scope_tiers: tuple[str, ...] | None = None,
        owner_ids: tuple[str, ...] | None = None,
        status: RecipeStatus | None = None,
    ) -> list[Recipe]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if scope_tiers is not None:
            if not scope_tiers:
                return []
            placeholders = ", ".join("?" for _ in scope_tiers)
            clauses.append(f"scope_tier IN ({placeholders})")
            params.extend(scope_tiers)
        if owner_ids is not None:
            if not owner_ids:
                return []
            placeholders = ", ".join("?" for _ in owner_ids)
            clauses.append(f"owner_id IN ({placeholders})")
            params.extend(owner_ids)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM recipes {where} ORDER BY scope_tier ASC, slug ASC"
        with self._reader() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_recipe(row) for row in rows]

    def record_recipe_usage(
        self,
        slug: str,
        *,
        scope_tier: str = "global",
        owner_id: str = "global",
        used_at: datetime,
    ) -> None:
        with self._lock:
            self._ensure_open()
            self._conn.execute(
                """
                UPDATE recipes
                SET usage_count = usage_count + 1, last_used_at = ?
                WHERE scope_tier = ? AND owner_id = ? AND slug = ?
                """,
                (_to_iso(used_at), scope_tier, owner_id, slug),
            )
            self._conn.commit()

    def search_recipes_fts(
        self,
        query: str,
        *,
        scope_tiers: tuple[str, ...],
        owner_ids: tuple[str, ...],
        status: RecipeStatus = "active",
        limit: int = 5,
    ) -> list[SearchHit]:
        and_query, or_query = _build_fts_queries(query)
        if not or_query or not scope_tiers or not owner_ids:
            return []
        tier_ph = ", ".join("?" for _ in scope_tiers)
        owner_ph = ", ".join("?" for _ in owner_ids)
        base_params: list[Any] = [status, *scope_tiers, *owner_ids, limit]
        sql = f"""
            SELECT r.slug, r.scope_tier, r.owner_id, r.scope_line,
                   bm25(recipes_fts) AS rank
            FROM recipes_fts
            JOIN recipes r ON r.id = recipes_fts.rowid
            WHERE recipes_fts MATCH ?
              AND r.status = ?
              AND r.scope_tier IN ({tier_ph})
              AND r.owner_id IN ({owner_ph})
            ORDER BY rank ASC
            LIMIT ?
        """
        passes: list[tuple[str, float]] = []
        if and_query:
            passes.append((and_query, _AND_BOOST_FACTOR))
        passes.append((or_query, 1.0))

        best_by_slug: dict[tuple[str, str, str], SearchHit] = {}
        with self._reader() as conn:
            for fts_expr, boost in passes:
                rows = conn.execute(sql, [fts_expr, *base_params]).fetchall()
                for row in rows:
                    score = _bm25_to_score(row["rank"]) * boost
                    key = (row["scope_tier"], row["owner_id"], row["slug"])
                    existing = best_by_slug.get(key)
                    if existing is None or score > existing.score:
                        best_by_slug[key] = SearchHit(
                            layer="recipe",
                            target=row["slug"],
                            title=row["slug"],
                            snippet=row["scope_line"],
                            score=score,
                            metadata={"scope_tier": row["scope_tier"], "owner_id": row["owner_id"]},
                        )
                if len(best_by_slug) >= limit:
                    break
        return sorted(best_by_slug.values(), key=lambda h: h.score, reverse=True)[:limit]

    # --- Optional embedding storage ---

    def upsert_embedding(
        self,
        layer: Literal["derived", "episodic"],
        target: str,
        owner_scope: str,
        content_hash: str,
        vector: list[float],
    ) -> None:
        now_iso = _to_iso(utc_now())
        blob = _pack_vector_f32(vector)
        with self._lock:
            self._ensure_open()
            self._conn.execute(
                """
                INSERT INTO embeddings (layer, target, owner_scope, content_hash,
                                        vector_json, vector_blob, updated_at)
                VALUES (?, ?, ?, ?, '', ?, ?)
                ON CONFLICT(layer, target) DO UPDATE SET
                    owner_scope = excluded.owner_scope,
                    content_hash = excluded.content_hash,
                    vector_json = '',
                    vector_blob = excluded.vector_blob,
                    updated_at = excluded.updated_at
                """,
                (layer, target, owner_scope, content_hash, blob, now_iso),
            )
            self._conn.commit()

    def delete_embedding(
        self,
        layer: Literal["derived", "episodic"],
        target: str,
    ) -> None:
        with self._lock:
            self._ensure_open()
            self._conn.execute(
                "DELETE FROM embeddings WHERE layer = ? AND target = ?",
                (layer, target),
            )
            self._conn.commit()

    def list_embeddings(
        self,
        layer: Literal["derived", "episodic"],
        *,
        owner_scopes: tuple[str, ...] | None = None,
    ) -> list[tuple[str, str, list[float]]]:
        with self._reader() as conn:
            if owner_scopes is not None:
                if not owner_scopes:
                    return []
                placeholders = ", ".join("?" for _ in owner_scopes)
                rows = conn.execute(
                    f"SELECT target, owner_scope, vector_blob, vector_json FROM embeddings "
                    f"WHERE layer = ? AND owner_scope IN ({placeholders})",
                    [layer, *owner_scopes],
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT target, owner_scope, vector_blob, vector_json FROM embeddings "
                    "WHERE layer = ?",
                    (layer,),
                ).fetchall()
        out: list[tuple[str, str, list[float]]] = []
        for r in rows:
            blob = r["vector_blob"]
            if blob is not None and len(blob) > 0:
                vec = _unpack_vector_f32(blob)
            elif r["vector_json"]:
                vec = [float(v) for v in json.loads(r["vector_json"])]
            else:
                vec = []
            out.append((r["target"], r["owner_scope"], vec))
        return out

    # --- Governance & audit ---

    def _row_to_mutation(self, row: sqlite3.Row) -> PendingMutation:
        return PendingMutation(
            id=row["id"],
            action=cast(MutationAction, row["action"]),
            target=row["target"],
            scope_tier=cast(MemoryTier, row["scope_tier"]),
            owner_id=row["owner_id"],
            payload=json.loads(row["payload_json"]),
            reason=row["reason"],
            actor=row["actor"],
            status=cast(MutationStatus, row["status"]),
            created_at=_from_iso(row["created_at"]) or utc_now(),
            resolved_at=_from_iso(row["resolved_at"]),
        )

    def create_pending_mutation(self, mutation: PendingMutation) -> PendingMutation:
        with self._lock:
            self._ensure_open()
            self._conn.execute(
                """
                INSERT INTO pending_mutations (
                    id, action, target, scope_tier, owner_id, payload_json,
                    reason, actor, status, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mutation.id,
                    mutation.action,
                    mutation.target,
                    mutation.scope_tier,
                    mutation.owner_id,
                    json.dumps(mutation.payload, ensure_ascii=False),
                    mutation.reason,
                    mutation.actor,
                    mutation.status,
                    _to_iso(mutation.created_at),
                    _to_iso(mutation.resolved_at),
                ),
            )
            self._conn.commit()
        return mutation

    def get_pending_mutation(self, mutation_id: str) -> PendingMutation | None:
        with self._reader() as conn:
            row = conn.execute(
                "SELECT * FROM pending_mutations WHERE id = ?", (mutation_id,)
            ).fetchone()
            return self._row_to_mutation(row) if row is not None else None

    def list_pending_mutations(
        self,
        *,
        status: MutationStatus | None = None,
        action: MutationAction | None = None,
    ) -> list[PendingMutation]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if action is not None:
            clauses.append("action = ?")
            params.append(action)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM pending_mutations {where} ORDER BY created_at ASC"
        with self._reader() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_mutation(row) for row in rows]

    def resolve_pending_mutation(
        self,
        mutation_id: str,
        status: MutationStatus,
        resolved_at: datetime,
    ) -> PendingMutation:
        with self._lock:
            self._ensure_open()
            cursor = self._conn.execute(
                "UPDATE pending_mutations SET status = ?, resolved_at = ? WHERE id = ?",
                (status, _to_iso(resolved_at), mutation_id),
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                raise StorageError(f"Pending mutation not found: {mutation_id}")
            row = self._conn.execute(
                "SELECT * FROM pending_mutations WHERE id = ?", (mutation_id,)
            ).fetchone()
            return self._row_to_mutation(row)

    def record_dream_run(self, report: DreamReport) -> None:
        with self._lock:
            self._ensure_open()
            self._conn.execute(
                "INSERT INTO dream_runs (run_id, report_json, started_at) VALUES (?, ?, ?)",
                (report.run_id, report.model_dump_json(), _to_iso(report.started_at)),
            )
            self._conn.commit()

    def list_dream_runs(self, *, limit: int = 20) -> list[DreamReport]:
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT report_json FROM dream_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [DreamReport.model_validate_json(row["report_json"]) for row in rows]
