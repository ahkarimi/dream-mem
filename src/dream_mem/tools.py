"""OpenAI-compatible tool schemas and dispatcher for dream-mem agents."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

from dream_mem.exceptions import (
    ApprovalRequiredError,
    DreamMemError,
    InvalidPathError,
    PatchError,
    ScopeViolationError,
    ThreatBlockedError,
)
from dream_mem.models import FileKind, Scope, SearchLayer

if TYPE_CHECKING:
    from dream_mem.client import DreamMem

_VALID_FILE_KINDS: frozenset[str] = frozenset({"note", "profile", "rule", "skill"})
_VALID_LAYERS: frozenset[str] = frozenset({"all", "derived", "episodic", "recipe"})


def get_tool_schemas(
    *,
    include_writes: bool = True,
    include_recipes: bool = True,
) -> list[dict[str, Any]]:
    """Return OpenAI function-calling tool schemas for dream-mem operations."""
    schemas: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "fetch_memory",
                "description": (
                    "Read a specific derived memory file by its canonical virtual path "
                    "(e.g. '/users/alice/preferences.md' or '/global/rules.md')."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Virtual path from the MEMORY INDEX or search results.",
                        }
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_memory",
                "description": (
                    "Full-text search across scoped derived memory files, active recipes, "
                    "and episodic session history (zero LLM calls). For 'how many' counting "
                    "questions across sessions, pass limit=10 with concrete item/synonym "
                    "keywords."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search keywords.",
                        },
                        "layer": {
                            "type": "string",
                            "enum": ["all", "derived", "episodic", "recipe"],
                            "default": "all",
                            "description": "Memory layer to search.",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "default": 5,
                            "description": "Maximum number of results to return.",
                        },
                        "after": {
                            "type": "string",
                            "description": (
                                "Optional lower time bound (ISO date like '2026-12-01' "
                                "or relative duration like '24h', '7d', '2w')."
                            ),
                        },
                        "before": {
                            "type": "string",
                            "description": (
                                "Optional exclusive upper time bound (ISO date or relative "
                                "duration like '7d')."
                            ),
                        },
                        "context_window": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 10,
                            "default": 1,
                            "description": (
                                "Neighboring events included around each matched episodic event."
                            ),
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_episode",
                "description": (
                    "Read additional neighboring turns around a matched event in an episode "
                    "to verify full context, timestamps, and speaker attribution."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "episode_id": {
                            "type": "string",
                            "description": "Episode ID returned by search_memory.",
                        },
                        "around_seq": {
                            "type": "integer",
                            "description": "Optional matched event sequence number to center on.",
                        },
                        "window": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 12,
                            "default": 4,
                            "description": "Number of neighboring events on each side.",
                        },
                    },
                    "required": ["episode_id"],
                },
            },
        },
    ]

    if include_recipes:
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": "load_recipe",
                    "description": (
                        "Load a concise verified procedural recipe by ID from AVAILABLE RECIPES. "
                        "Call ONLY when one recipe clearly covers the entire user request."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "recipe_id": {
                                "type": "string",
                                "description": "Exact slug listed in AVAILABLE RECIPES.",
                            }
                        },
                        "required": ["recipe_id"],
                    },
                },
            }
        )

    if include_writes:
        schemas.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "add_memory",
                        "description": (
                            "Save a durable fact, preference, or rule immediately under the "
                            "caller's /users/<id>/ or /agents/<id>/ prefix."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "Canonical path, e.g. '/users/alice/style.md'.",
                                },
                                "content": {
                                    "type": "string",
                                    "description": "Markdown content to persist.",
                                },
                                "summary": {
                                    "type": "string",
                                    "description": "Short one-line summary for memory.md.",
                                },
                                "kind": {
                                    "type": "string",
                                    "enum": ["note", "profile", "rule", "skill"],
                                    "default": "note",
                                },
                            },
                            "required": ["path", "content", "summary"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "update_memory",
                        "description": (
                            "Update an existing derived memory file either by replacing its full "
                            "content or by patching one unique span (old_text -> new_text)."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                                "old_text": {"type": "string"},
                                "new_text": {"type": "string"},
                                "summary": {"type": "string"},
                            },
                            "required": ["path"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "delete_memory",
                        "description": (
                            "Archive a derived memory file (or stage it for human approval "
                            "when governance requires approval for deletes)."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "reason": {"type": "string", "default": ""},
                            },
                            "required": ["path"],
                        },
                    },
                },
            ]
        )

    return schemas


def _json_ok(**payload: Any) -> str:
    return json.dumps({"ok": True, **payload}, ensure_ascii=False)


def _json_err(code: str, message: str, **extra: Any) -> str:
    return json.dumps({"ok": False, "code": code, "error": message, **extra}, ensure_ascii=False)


class ToolDispatcher:
    """Executes model tool calls safely against a DreamMem instance."""

    def __init__(self, mem: DreamMem) -> None:
        self._mem = mem

    def handle_tool_call(
        self,
        name: str,
        args: dict[str, Any] | str,
        scope: Scope,
    ) -> str:
        """Dispatch a tool call and return a JSON-encoded string result."""
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError as exc:
                return _json_err("invalid_args", f"Invalid JSON tool arguments: {exc}")
        else:
            parsed = args
        if not isinstance(parsed, dict):
            return _json_err("invalid_args", "Tool arguments must be a JSON object")

        try:
            if name == "fetch_memory":
                path = str(parsed.get("path") or "")
                file = self._mem.fetch(path, scope)
                return _json_ok(
                    path=file.path,
                    title=file.title,
                    summary=file.summary,
                    version=file.version,
                    status=file.status,
                    content=file.content,
                )

            if name == "load_recipe":
                recipe_id = str(parsed.get("recipe_id") or "")
                text = self._mem.load_recipe(recipe_id, scope)
                if text.startswith("Error:"):
                    return _json_err("not_found", text)
                return _json_ok(recipe_id=recipe_id, content=text)

            if name == "search_memory":
                query = str(parsed.get("query") or "")
                layer_raw = str(parsed.get("layer") or "all").strip().lower()
                if layer_raw not in _VALID_LAYERS:
                    return _json_err("invalid_args", f"Invalid layer: {layer_raw!r}")
                limit_raw = parsed.get("limit", 5)
                limit = max(1, min(20, int(limit_raw)))
                raw_after = parsed.get("after")
                raw_before = parsed.get("before")
                raw_window = parsed.get("context_window", 1)
                context_window = max(0, min(10, int(raw_window)))
                hits = self._mem.search(
                    query,
                    scope,
                    layer=cast(SearchLayer | str, layer_raw),
                    limit=limit,
                    after=str(raw_after) if raw_after is not None else None,
                    before=str(raw_before) if raw_before is not None else None,
                    context_window=context_window,
                )
                hits_out: list[dict[str, Any]] = []
                scan_enabled = self._mem.config.security.enable_threat_scan
                for h in hits:
                    snippet = h.snippet
                    threat_redacted = False
                    if scan_enabled and h.layer == "episodic" and snippet:
                        match = self._mem.scanner.scan(snippet, scope="context")
                        if match is not None:
                            snippet = (
                                f"[REDACTED POTENTIAL PROMPT INJECTION: {match.pattern_id}]"
                            )
                            threat_redacted = True
                    entry: dict[str, Any] = {
                        "layer": h.layer,
                        "target": h.target,
                        "snippet": snippet,
                    }
                    if h.title and h.title not in {
                        "episode",
                        "user message",
                        "assistant message",
                        "tool message",
                        "system message",
                        h.target,
                    }:
                        entry["title"] = h.title
                    for meta_key in (
                        "created_at",
                        "updated_at",
                        "episode_id",
                        "matched_seq",
                        "match_mode",
                    ):
                        if meta_key in h.metadata and h.metadata[meta_key] is not None:
                            entry[meta_key] = h.metadata[meta_key]
                    missing = h.metadata.get("missing_terms")
                    if missing:
                        entry["missing_terms"] = missing
                    if threat_redacted:
                        entry["threat_redacted"] = True
                    hits_out.append(entry)
                return _json_ok(hits=hits_out)

            if name == "read_episode":
                ep_id = str(parsed.get("episode_id") or "")
                raw_around = parsed.get("around_seq")
                raw_window = parsed.get("window", 4)
                window = max(1, min(12, int(raw_window)))
                events = self._mem.read_episode_window(
                    ep_id,
                    scope=scope,
                    around_seq=int(raw_around) if raw_around is not None else None,
                    window=window,
                )
                ep = self._mem.get_episode(ep_id)
                scan_enabled = self._mem.config.security.enable_threat_scan
                out_events: list[dict[str, Any]] = []
                for ev in events:
                    content = ev.content
                    redacted = False
                    if scan_enabled and content:
                        match = self._mem.scanner.scan(content, scope="context")
                        if match is not None:
                            content = (
                                f"[REDACTED POTENTIAL PROMPT INJECTION: {match.pattern_id}]"
                            )
                            redacted = True
                    ev_entry: dict[str, Any] = {
                        "seq": ev.seq,
                        "role": ev.role,
                        "content": content,
                    }
                    if redacted:
                        ev_entry["threat_redacted"] = True
                    out_events.append(ev_entry)
                return _json_ok(
                    episode_id=ep_id,
                    created_at=ep.created_at.isoformat() if ep is not None else None,
                    events=out_events,
                )

            if name == "add_memory":
                path = str(parsed.get("path") or "")
                content = str(parsed.get("content") or "")
                summary = str(parsed.get("summary") or "")
                raw_kind = str(parsed.get("kind") or "note").strip().lower()
                kind = cast(FileKind, raw_kind if raw_kind in _VALID_FILE_KINDS else "note")
                saved = self._mem.add(path, content, scope, summary=summary, kind=kind)
                return _json_ok(path=saved.path, version=saved.version, summary=saved.summary)

            if name == "update_memory":
                path = str(parsed.get("path") or "")
                raw_content = parsed.get("content")
                raw_old_text = parsed.get("old_text")
                raw_new_text = parsed.get("new_text")
                raw_summary = parsed.get("summary")
                saved = self._mem.update(
                    path,
                    scope,
                    content=str(raw_content) if raw_content is not None else None,
                    old_text=str(raw_old_text) if raw_old_text is not None else None,
                    new_text=str(raw_new_text) if raw_new_text is not None else None,
                    summary=str(raw_summary) if raw_summary is not None else None,
                )
                return _json_ok(path=saved.path, version=saved.version, summary=saved.summary)

            if name == "delete_memory":
                path = str(parsed.get("path") or "")
                reason = str(parsed.get("reason") or "")
                removed = self._mem.delete(path, scope, reason=reason)
                return _json_ok(path=path, archived=removed)

            return _json_err("unknown_tool", f"Unknown dream-mem tool: {name!r}")

        except ApprovalRequiredError as exc:
            return _json_err("approval_required", exc.detail, mutation_id=exc.mutation_id)
        except ThreatBlockedError as exc:
            return _json_err("threat_blocked", exc.detail, pattern_id=exc.pattern_id)
        except ScopeViolationError as exc:
            return _json_err("scope_violation", str(exc))
        except InvalidPathError as exc:
            return _json_err("invalid_path", str(exc))
        except PatchError as exc:
            return _json_err(exc.failure_class, exc.detail)
        except FileNotFoundError as exc:
            return _json_err("not_found", str(exc))
        except DreamMemError as exc:
            return _json_err("dream_mem_error", str(exc))
        except (TypeError, ValueError) as exc:
            return _json_err("invalid_args", str(exc))
