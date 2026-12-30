"""6-stage offline dreaming pipeline (MemCurrent consolidation + governance)."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from typing import Literal, cast

from dream_mem.config import DreamMemConfig
from dream_mem.dreaming.maintenance import run_deterministic_maintenance
from dream_mem.dreaming.prompts import (
    CONSOLIDATION_SPLIT_SYSTEM_PROMPT,
    FACT_EXTRACTION_SYSTEM_PROMPT,
    RECIPE_DISTILLATION_SYSTEM_PROMPT,
)
from dream_mem.exceptions import (
    DreamMemError,
    InvalidPathError,
    LLMClientError,
    PatchError,
    RecipeValidationError,
    ScopeViolationError,
    ThreatBlockedError,
)
from dream_mem.llm.base import LLMClient, LLMMessage, parse_json_object
from dream_mem.models import (
    DerivedFile,
    DreamReport,
    Episode,
    FileKind,
    PendingMutation,
    Recipe,
    Scope,
    utc_now,
)
from dream_mem.recipes import RecipeManager
from dream_mem.security.redactor import SecretRedactor
from dream_mem.security.threats import ThreatScanner
from dream_mem.storage.base import StorageBackend
from dream_mem.vfs import VirtualFS, classify_path, normalize_path, scope_for_owner

_VALID_FILE_KINDS: frozenset[str] = frozenset({"note", "profile", "rule", "skill"})


def _tool_signature(episode: Episode) -> tuple[str, ...]:
    tools = sorted(
        {
            ev.tool_name.strip()
            for ev in episode.events
            if ev.event_type == "tool_call" and ev.tool_name and ev.tool_name.strip()
        }
    )
    return tuple(tools) if tools else ("__no_tools__",)


def _merge_append_content(existing: str, addition: str) -> str:
    existing_lines = {line.strip() for line in existing.splitlines() if line.strip()}
    new_lines = [
        line
        for line in addition.splitlines()
        if not line.strip() or line.strip() not in existing_lines
    ]
    cleaned_add = "\n".join(new_lines).strip()
    if not cleaned_add:
        return existing
    if not existing.strip():
        return cleaned_add
    return existing.rstrip() + "\n" + cleaned_add


class DreamEngine:
    """Runs asynchronous offline consolidation from episodic traces into derived memory."""

    def __init__(
        self,
        backend: StorageBackend,
        vfs: VirtualFS,
        recipes: RecipeManager,
        config: DreamMemConfig,
        *,
        llm: LLMClient | None = None,
        scanner: ThreatScanner | None = None,
        redactor: SecretRedactor | None = None,
        on_file_written: Callable[[DerivedFile], None] | None = None,
    ) -> None:
        self._backend = backend
        self._vfs = vfs
        self._recipes = recipes
        self._config = config
        self._llm = llm
        self._scanner = scanner or ThreatScanner()
        self._redactor = redactor or SecretRedactor()
        self._on_file_written = on_file_written
        self._run_lock = threading.Lock()

    def _split_episode_role_budgeted(self, episode: Episode) -> list[str]:
        """Preserve 100% of user turns verbatim while capping verbose assistant replies."""
        max_assistant = self._config.dreaming.dream_max_assistant_chars
        max_chunk = self._config.dreaming.dream_chunk_chars
        ts = episode.created_at.strftime("%Y-%m-%d %H:%M UTC")
        header = (
            f"Episode {episode.id} [timestamp={ts}, source={episode.source}, "
            f"status={episode.status}, trust={episode.trust_level}]"
        )
        blocks: list[str] = []
        if episode.feedback_note:
            blocks.append(f"  feedback: {self._redact(episode.feedback_note)}")
        for ev in episode.events:
            if ev.event_type == "tool_call" and ev.tool_name:
                args = self._redact(json.dumps(ev.tool_args or {}, ensure_ascii=False))
                blocks.append(f"  tool_call: {ev.tool_name}({args[:400]})")
            elif ev.event_type == "tool_result":
                tag = f"ERROR: {ev.error}" if ev.error else ev.content
                blocks.append(
                    f"  tool_result({ev.tool_name or 'tool'}): {self._redact(tag)[:400]}"
                )
            else:
                text = self._redact(ev.content).strip()
                if not text:
                    continue
                if ev.role == "user":
                    if len(text) > max_chunk - 300:
                        step = max(200, max_chunk - 500)
                        for start in range(0, len(text), step):
                            part = start // step + 1
                            blocks.append(f"  user (part {part}): {text[start : start + step]}")
                    else:
                        blocks.append(f"  user: {text}")
                else:
                    if len(text) > max_assistant:
                        head = int(max_assistant * 0.7)
                        tail = max(0, max_assistant - head)
                        text = text[:head].rstrip() + " ... " + text[-tail:].lstrip()
                    blocks.append(f"  {ev.role}: {text}")

        if not blocks:
            return []

        chunks: list[str] = []
        cur: list[str] = []
        cur_len = len(header) + 2
        idx = 0
        while idx < len(blocks):
            blk = blocks[idx]
            if cur and cur_len + len(blk) + 1 > max_chunk:
                chunks.append(f"{header} [chunk {len(chunks) + 1}]\n" + "\n".join(cur))
                overlap_blk = cur[-1]
                cur = [overlap_blk] if len(overlap_blk) < max_chunk // 3 else []
                cur_len = len(header) + 2 + sum(len(x) + 1 for x in cur)
                continue
            cur.append(blk)
            cur_len += len(blk) + 1
            idx += 1
        if cur:
            suffix = f" [chunk {len(chunks) + 1}]" if chunks else ""
            chunks.append(f"{header}{suffix}\n" + "\n".join(cur))
        return chunks

    def _notify_file_written(self, file: DerivedFile) -> None:
        if self._on_file_written is not None:
            self._on_file_written(file)

    def _format_episode_for_llm(self, episode: Episode, *, max_chars: int = 3200) -> str:
        ts = episode.created_at.strftime("%Y-%m-%d %H:%M UTC")
        lines: list[str] = [
            f"Episode {episode.id} [timestamp={ts}, source={episode.source}, "
            f"status={episode.status}, trust={episode.trust_level}]"
        ]
        if episode.feedback_note:
            note = self._redact(episode.feedback_note)
            lines.append(f"  feedback: {note}")
        for ev in episode.events:
            if ev.event_type == "tool_call" and ev.tool_name:
                args = self._redact(json.dumps(ev.tool_args or {}, ensure_ascii=False))
                lines.append(f"  tool_call: {ev.tool_name}({args[:400]})")
            elif ev.event_type == "tool_result":
                tag = f"ERROR: {ev.error}" if ev.error else ev.content
                lines.append(f"  tool_result({ev.tool_name or 'tool'}): {self._redact(tag)[:400]}")
            else:
                lines.append(f"  {ev.role}: {self._redact(ev.content)[:600]}")
        rendered = "\n".join(lines)
        return rendered[:max_chars]

    def _redact(self, text: str) -> str:
        if self._config.security.enable_secret_redaction:
            return self._redactor.redact_text(text)
        return text

    def _stage_mutation(
        self,
        report: DreamReport,
        mutation: PendingMutation,
        *,
        dry_run: bool,
    ) -> None:
        report.mutations_staged += 1
        if not dry_run:
            self._backend.create_pending_mutation(mutation)

    def _run_stage1_facts(
        self,
        episodes: list[Episode],
        report: DreamReport,
        *,
        dry_run: bool,
        touched_scopes: set[tuple[str | None, str | None]],
    ) -> tuple[list[str], set[str]]:
        """Extract durable per-user facts with D4 role-budgeted chunking and failure tracking."""
        assert self._llm is not None
        new_oversized: list[str] = []
        failed_episode_ids: set[str] = set()
        grouped: dict[tuple[str | None, str | None], list[Episode]] = defaultdict(list)
        for ep in episodes:
            grouped[(ep.scope.org_id, ep.scope.user_id)].append(ep)

        strict_iso = self._config.security.strict_org_user_isolation
        batch_max = self._config.dreaming.dream_batch_max_chars
        max_file = self._config.dreaming.max_file_chars
        existing_budget = self._config.dreaming.dream_existing_memory_max_chars

        for (org_id, user_id), group in grouped.items():
            if not user_id:
                continue
            scope = Scope(org_id=org_id, user_id=user_id)
            if strict_iso and org_id:
                user_prefixes: tuple[str, ...] = (f"/tenants/{org_id}/users/{user_id}/",)
                allowed_owner_ids = {f"{org_id}/{user_id}"}
                path_hint = f"/tenants/{org_id}/users/{user_id}/"
            elif org_id:
                user_prefixes = (f"/tenants/{org_id}/users/{user_id}/", f"/users/{user_id}/")
                allowed_owner_ids = {f"{org_id}/{user_id}", user_id}
                path_hint = f"/users/{user_id}/"
            else:
                user_prefixes = (f"/users/{user_id}/",)
                allowed_owner_ids = {user_id}
                path_hint = f"/users/{user_id}/"

            chunk_pairs: list[tuple[str, str]] = []
            for ep in group:
                for ch in self._split_episode_role_budgeted(ep):
                    chunk_pairs.append((ep.id, ch))
            if not chunk_pairs:
                continue

            batches: list[list[tuple[str, str]]] = []
            cur_batch: list[tuple[str, str]] = []
            cur_len = 0
            for pair in chunk_pairs:
                plen = len(pair[1])
                if cur_batch and cur_len + plen > batch_max:
                    batches.append(cur_batch)
                    cur_batch = []
                    cur_len = 0
                cur_batch.append(pair)
                cur_len += plen
            if cur_batch:
                batches.append(cur_batch)

            for batch in batches:
                batch_ep_ids = {eid for eid, _ in batch}
                existing_files = [
                    f
                    for f in self._backend.list_files(prefixes=user_prefixes, status="active")
                    if f.kind != "index"
                ]
                existing_files.sort(
                    key=lambda f: (not f.pinned, -f.updated_at.timestamp(), f.path)
                )
                existing_blocks: list[str] = []
                overflow_lines: list[str] = []
                used_existing = 0
                overflow_budget = max(500, existing_budget // 5)
                full_budget = max(500, existing_budget - overflow_budget)
                used_overflow = 0
                for f in existing_files:
                    if len(f.content) > max_file:
                        body = f.content[:max_file] + "\n... [oversized file truncated]"
                    else:
                        body = f.content
                    block = f"### {f.path}\nSummary: {f.summary}\n{body}"
                    if used_existing + len(block) <= full_budget or not existing_blocks:
                        if used_existing + len(block) <= existing_budget or not existing_blocks:
                            existing_blocks.append(block)
                            used_existing += len(block) + 2
                            continue
                    hint = f"- {f.path} — {(f.summary or f.title).strip()[:120]}"
                    if used_overflow + len(hint) <= overflow_budget:
                        overflow_lines.append(hint)
                        used_overflow += len(hint) + 1
                if overflow_lines:
                    existing_blocks.append(
                        "### Other existing files (titles/summaries only):\n"
                        + "\n".join(overflow_lines)
                    )
                existing_text = "\n\n".join(existing_blocks) or "(none)"
                episodes_text = "\n\n".join(ch for _, ch in batch)
                user_prompt = (
                    f"USER_ID: {user_id}\n"
                    f"ORG_ID: {org_id or '(none)'}\n"
                    f"USER_PATH_PREFIX: {path_hint}\n\n"
                    f"EXISTING USER MEMORY:\n{existing_text}\n\n"
                    f"NEW EPISODES:\n{episodes_text}"
                )
                try:
                    response = self._llm.complete(
                        [
                            LLMMessage(role="system", content=FACT_EXTRACTION_SYSTEM_PROMPT),
                            LLMMessage(role="user", content=user_prompt),
                        ],
                        json_mode=True,
                    )
                    report.prompt_tokens += response.prompt_tokens
                    report.completion_tokens += response.completion_tokens
                    payload = parse_json_object(response.content)
                except LLMClientError as exc:
                    report.warnings.append(f"Stage 1 failed for user={user_id}: {exc}")
                    failed_episode_ids.update(batch_ep_ids)
                    continue

                ops = payload.get("operations")
                if not isinstance(ops, list):
                    report.warnings.append(
                        f"Stage 1 returned non-list operations for user={user_id}"
                    )
                    failed_episode_ids.update(batch_ep_ids)
                    continue

                for op in ops:
                    if not isinstance(op, dict):
                        continue
                    action = str(op.get("action") or "upsert").strip().lower()
                    raw_path = str(op.get("path") or "").strip()
                    reason = str(op.get("reason") or "dream_fact_extraction").strip()
                    try:
                        norm_path = normalize_path(raw_path)
                        tier, owner_id = classify_path(norm_path)
                    except InvalidPathError as exc:
                        report.warnings.append(
                            f"Stage 1 skipped invalid path {raw_path!r}: {exc}"
                        )
                        continue

                    if action == "delete":
                        needs_approval = (
                            self._config.dreaming.require_approval_for_deletes
                            or tier in {"global", "org"}
                        )
                        if needs_approval:
                            self._stage_mutation(
                                report,
                                PendingMutation(
                                    action="delete_file",
                                    target=norm_path,
                                    scope_tier=tier,
                                    owner_id=owner_id,
                                    payload={"path": norm_path, "reason": reason},
                                    reason=reason,
                                    actor="dreamer",
                                ),
                                dry_run=dry_run,
                            )
                        elif not dry_run:
                            self._vfs.delete(norm_path, scope, actor="dreamer", reason=reason)
                        continue

                    if action == "patch":
                        old_text = str(op.get("old_text") or "")
                        new_text = str(op.get("new_text") or "")
                        summary_opt = (
                            str(op.get("summary")).strip() if op.get("summary") else None
                        )
                        if tier in {"global", "org"}:
                            report.warnings.append(
                                f"Stage 1 skipped patch on privileged path {norm_path!r}"
                            )
                            continue
                        if tier == "user" and owner_id not in allowed_owner_ids:
                            report.warnings.append(
                                f"Stage 1 blocked cross-user patch {norm_path!r} "
                                f"from user={user_id}"
                            )
                            continue
                        if dry_run:
                            if self._config.security.enable_threat_scan and new_text:
                                try:
                                    self._scanner.assert_safe(new_text, scope="strict")
                                except ThreatBlockedError as exc:
                                    report.warnings.append(
                                        f"Stage 1 dry-run blocked threat on {norm_path}: {exc}"
                                    )
                                    continue
                            report.conflicts_resolved += 1
                            report.facts_upserted += 1
                            touched_scopes.add((org_id, user_id))
                            continue
                        try:
                            saved = self._vfs.patch(
                                norm_path,
                                old_text,
                                new_text,
                                scope,
                                summary=summary_opt,
                                actor="dreamer",
                                reason=reason,
                            )
                            self._notify_file_written(saved)
                            report.conflicts_resolved += 1
                            report.facts_upserted += 1
                            touched_scopes.add((org_id, user_id))
                            if len(saved.content) > max_file:
                                new_oversized.append(saved.path)
                        except PatchError as exc:
                            if (
                                exc.failure_class in {"no_match", "ambiguous"}
                                and new_text.strip()
                                and not dry_run
                            ):
                                existing_p = self._backend.get_file(norm_path)
                                if existing_p is not None and existing_p.status == "active":
                                    merged = _merge_append_content(
                                        existing_p.content,
                                        f"- [Updated] {new_text.strip()}",
                                    )
                                    if merged != existing_p.content:
                                        try:
                                            saved = self._vfs.write(
                                                norm_path,
                                                merged,
                                                scope,
                                                summary=summary_opt or existing_p.summary,
                                                title=existing_p.title,
                                                kind=existing_p.kind,
                                                actor="dreamer",
                                                reason=f"{reason} (patch fallback append)",
                                            )
                                            self._notify_file_written(saved)
                                            report.conflicts_resolved += 1
                                            report.facts_upserted += 1
                                            touched_scopes.add((org_id, user_id))
                                            if len(saved.content) > max_file:
                                                new_oversized.append(saved.path)
                                            continue
                                        except (
                                            ThreatBlockedError,
                                            ScopeViolationError,
                                            InvalidPathError,
                                        ) as fb_exc:
                                            report.warnings.append(
                                                f"Stage 1 patch fallback failed on {norm_path!r}: "
                                                f"{fb_exc}"
                                            )
                                            continue
                            report.warnings.append(
                                f"Stage 1 patch failed on {norm_path!r}: {exc}"
                            )
                        except (
                            FileNotFoundError,
                            ThreatBlockedError,
                            ScopeViolationError,
                            InvalidPathError,
                        ) as exc:
                            report.warnings.append(
                                f"Stage 1 patch failed on {norm_path!r}: {exc}"
                            )
                        continue

                    content = str(op.get("content") or "").strip()
                    if not content:
                        continue
                    summary = str(op.get("summary") or "").strip()
                    title = str(op.get("title") or "").strip()
                    raw_kind = str(op.get("kind") or "note").strip().lower()
                    kind = cast(FileKind, raw_kind if raw_kind in _VALID_FILE_KINDS else "note")

                    if tier in {"global", "org"}:
                        self._stage_mutation(
                            report,
                            PendingMutation(
                                action="update_global",
                                target=norm_path,
                                scope_tier=tier,
                                owner_id=owner_id,
                                payload={
                                    "path": norm_path,
                                    "title": title,
                                    "summary": summary,
                                    "content": content,
                                    "kind": kind,
                                    "reason": reason,
                                },
                                reason=reason,
                                actor="dreamer",
                            ),
                            dry_run=dry_run,
                        )
                        continue

                    if tier == "user" and owner_id not in allowed_owner_ids:
                        report.warnings.append(
                            f"Stage 1 blocked cross-user write {norm_path!r} from user={user_id}"
                        )
                        continue

                    existing = self._backend.get_file(norm_path)
                    is_active_existing = existing is not None and existing.status == "active"
                    if action == "append" and is_active_existing and existing is not None:
                        merged = _merge_append_content(existing.content, content)
                        if merged == existing.content:
                            continue
                        content = merged
                        summary = summary or existing.summary
                        title = title or existing.title
                        kind = existing.kind
                    elif (
                        action == "upsert"
                        and is_active_existing
                        and existing is not None
                        and self._config.dreaming.require_approval_for_deletes
                        and len(existing.content)
                        >= self._config.dreaming.shrink_guard_min_chars
                        and len(content)
                        < len(existing.content) * self._config.dreaming.shrink_guard_ratio
                    ):
                        self._stage_mutation(
                            report,
                            PendingMutation(
                                action="update_file",
                                target=norm_path,
                                scope_tier=tier,
                                owner_id=owner_id,
                                payload={
                                    "path": norm_path,
                                    "title": title or existing.title,
                                    "summary": summary or existing.summary,
                                    "content": content,
                                    "kind": kind,
                                    "reason": reason,
                                    "previous_len": len(existing.content),
                                    "new_len": len(content),
                                },
                                reason=(
                                    f"Shrink guard triggered ({len(existing.content)} -> "
                                    f"{len(content)} chars): {reason}"
                                ),
                                actor="dreamer",
                            ),
                            dry_run=dry_run,
                        )
                        continue

                    if existing is not None:
                        report.conflicts_resolved += 1

                    if dry_run:
                        if self._config.security.enable_threat_scan:
                            try:
                                self._scanner.assert_safe(content, scope="strict")
                            except ThreatBlockedError as exc:
                                report.warnings.append(
                                    f"Stage 1 dry-run blocked threat on {norm_path}: {exc}"
                                )
                                continue
                        report.facts_upserted += 1
                        touched_scopes.add((org_id, user_id))
                        continue

                    try:
                        saved = self._vfs.write(
                            norm_path,
                            content,
                            scope,
                            summary=summary,
                            title=title,
                            kind=kind,
                            actor="dreamer",
                            reason=reason,
                        )
                        self._notify_file_written(saved)
                        report.facts_upserted += 1
                        touched_scopes.add((org_id, user_id))
                        if len(saved.content) > max_file:
                            new_oversized.append(saved.path)
                    except (ThreatBlockedError, ScopeViolationError, InvalidPathError) as exc:
                        report.warnings.append(f"Stage 1 rejected write {norm_path!r}: {exc}")

        return new_oversized, failed_episode_ids

    def _run_stage2_recipes(
        self,
        episodes: list[Episode],
        report: DreamReport,
        *,
        dry_run: bool,
    ) -> None:
        """Distill verified trajectories per org & tool signature into concise recipes."""
        assert self._llm is not None
        verified = [ep for ep in episodes if ep.trust_level == "verified"]
        min_eps = self._config.dreaming.min_episodes_for_recipe
        if len(verified) < min_eps:
            return
        contrastive = [
            ep for ep in episodes if ep.trust_level == "rejected" or ep.status == "error"
        ]
        # Never mix trajectories across orgs when distilling procedural recipes.
        verified_by_org: dict[str | None, list[Episode]] = defaultdict(list)
        for ep in verified:
            verified_by_org[ep.scope.org_id].append(ep)

        clusters: list[tuple[str | None, tuple[str, ...], list[Episode]]] = []
        for org_id, org_eps in sorted(verified_by_org.items(), key=lambda p: p[0] or ""):
            by_sig: dict[tuple[str, ...], list[Episode]] = defaultdict(list)
            for ep in org_eps:
                by_sig[_tool_signature(ep)].append(ep)
            org_clusters = [
                (org_id, sig, group)
                for sig, group in sorted(by_sig.items())
                if len(group) >= min_eps
            ]
            if not org_clusters and len(org_eps) >= min_eps:
                org_clusters = [(org_id, ("__mixed__",), org_eps)]
            clusters.extend(org_clusters)

        if not clusters:
            return

        for cluster_org, sig, cluster_eps in clusters:
            inferred_tier: Literal["global", "org"] = (
                "org" if cluster_org is not None else "global"
            )
            inferred_owner = cluster_org if cluster_org is not None else "global"
            existing_active = self._backend.list_recipes(
                scope_tiers=(inferred_tier,),
                owner_ids=(inferred_owner,),
                status="active",
            )
            existing_summary = "\n".join(
                f"- {r.slug}: {r.scope_line}" for r in existing_active
            ) or "(none)"

            org_contrastive = [ep for ep in contrastive if ep.scope.org_id == cluster_org]
            sig_tools = set(sig) - {"__no_tools__", "__mixed__"}
            if sig_tools:
                matched_contrastive = [
                    ep for ep in org_contrastive if set(_tool_signature(ep)) & sig_tools
                ]
                cluster_contrastive = (
                    matched_contrastive[:10] if matched_contrastive else org_contrastive[:10]
                )
            else:
                cluster_contrastive = org_contrastive[:10]

            verified_text = "\n\n".join(self._format_episode_for_llm(ep) for ep in cluster_eps)
            contrastive_text = "\n\n".join(
                self._format_episode_for_llm(ep) for ep in cluster_contrastive
            ) or "(none)"
            user_prompt = (
                f"TOOL SIGNATURE CLUSTER: {', '.join(sig)}\n\n"
                f"EXISTING ACTIVE RECIPES (reuse slug only to refine):\n{existing_summary}\n\n"
                f"VERIFIED SUCCESSFUL EPISODES:\n{verified_text}\n\n"
                f"CONTRASTIVE FAILED/REJECTED EPISODES:\n{contrastive_text}"
            )
            try:
                response = self._llm.complete(
                    [
                        LLMMessage(role="system", content=RECIPE_DISTILLATION_SYSTEM_PROMPT),
                        LLMMessage(role="user", content=user_prompt),
                    ],
                    json_mode=True,
                )
                report.prompt_tokens += response.prompt_tokens
                report.completion_tokens += response.completion_tokens
                payload = parse_json_object(response.content)
            except LLMClientError as exc:
                report.warnings.append(f"Stage 2 recipe distillation failed for {sig}: {exc}")
                continue

            candidates = payload.get("recipes")
            if not isinstance(candidates, list):
                report.warnings.append(f"Stage 2 returned non-list recipes payload for {sig}")
                continue

            verified_ids = {ep.id for ep in cluster_eps}
            for item in candidates:
                if not isinstance(item, dict):
                    continue
                try:
                    raw_source_ids = item.get("source_episode_ids") or []
                    filtered_ids = [
                        str(eid) for eid in raw_source_ids if str(eid) in verified_ids
                    ] or [ep.id for ep in cluster_eps[:3]]
                    recipe = Recipe(
                        slug=str(item.get("slug") or "").strip().lower(),
                        scope_tier=inferred_tier,
                        owner_id=inferred_owner,
                        scope_line=str(item.get("scope_line") or "").strip(),
                        prose_body=str(item.get("prose_body") or "").strip(),
                        required_tools=[
                            str(t).strip()
                            for t in (item.get("required_tools") or [])
                            if str(t).strip()
                        ],
                        applicable_when=[
                            str(a).strip()
                            for a in (item.get("applicable_when") or [])
                            if str(a).strip()
                        ],
                        not_applicable_when=[
                            str(g).strip()
                            for g in (item.get("not_applicable_when") or [])
                            if str(g).strip()
                        ],
                        source_episode_ids=filtered_ids,
                    )
                except Exception as exc:
                    report.warnings.append(f"Stage 2 skipped malformed recipe candidate: {exc}")
                    continue

                if dry_run:
                    try:
                        self._recipes.validate_static(recipe, existing_active=existing_active)
                    except (RecipeValidationError, ThreatBlockedError) as exc:
                        report.warnings.append(f"Stage 2 dry-run rejected {recipe.slug!r}: {exc}")
                        continue
                    report.recipes_drafted += 1
                    continue

                existing_row = self._backend.get_recipe(
                    recipe.slug, scope_tier=recipe.scope_tier, owner_id=recipe.owner_id
                )
                # Live-safe active recipe refinement: NEVER demote the live active row to draft!
                if existing_row is not None and existing_row.status == "active":
                    try:
                        ok, note, clean_cand = self._recipes.verify_candidate(recipe)
                    except ThreatBlockedError as exc:
                        report.warnings.append(
                            f"Stage 2 rejected refinement for {recipe.slug!r}: {exc}"
                        )
                        continue
                    report.recipes_drafted += 1
                    if ok:
                        report.recipes_verified += 1
                        if self._config.dreaming.auto_approve_verified_recipes:
                            self._recipes.apply_and_activate(clean_cand)
                            report.recipes_activated += 1
                            existing_active = self._backend.list_recipes(
                                scope_tiers=(inferred_tier,),
                                owner_ids=(inferred_owner,),
                                status="active",
                            )
                            continue
                    else:
                        report.warnings.append(
                            f"Stage 2 refinement {recipe.slug!r} failed verifier: {note}"
                        )
                    self._stage_mutation(
                        report,
                        PendingMutation(
                            action="promote_recipe",
                            target=clean_cand.slug,
                            scope_tier=cast(Literal["global", "org"], clean_cand.scope_tier),
                            owner_id=clean_cand.owner_id,
                            payload={
                                "slug": clean_cand.slug,
                                "scope_tier": clean_cand.scope_tier,
                                "owner_id": clean_cand.owner_id,
                                "verified": ok,
                                "recipe": clean_cand.model_dump(mode="json"),
                            },
                            reason=f"Refinement of active recipe: {note}",
                            actor="dreamer",
                        ),
                        dry_run=dry_run,
                    )
                    continue

                try:
                    draft = self._recipes.propose(recipe)
                    report.recipes_drafted += 1
                except (RecipeValidationError, ThreatBlockedError) as exc:
                    report.warnings.append(f"Stage 2 rejected recipe {recipe.slug!r}: {exc}")
                    continue

                ok, note, verified_recipe = self._recipes.verify(
                    draft.slug,
                    scope_tier=draft.scope_tier,
                    owner_id=draft.owner_id,
                )
                if ok:
                    report.recipes_verified += 1
                    if self._config.dreaming.auto_approve_verified_recipes:
                        self._recipes.activate(
                            verified_recipe.slug,
                            scope_tier=verified_recipe.scope_tier,
                            owner_id=verified_recipe.owner_id,
                        )
                        report.recipes_activated += 1
                        existing_active = self._backend.list_recipes(
                            scope_tiers=(inferred_tier,),
                            owner_ids=(inferred_owner,),
                            status="active",
                        )
                        continue
                else:
                    report.warnings.append(
                        f"Stage 2 recipe {draft.slug!r} failed verifier: {note}"
                    )

                self._stage_mutation(
                    report,
                    PendingMutation(
                        action="promote_recipe",
                        target=draft.slug,
                        scope_tier=cast(Literal["global", "org"], draft.scope_tier),
                        owner_id=draft.owner_id,
                        payload={
                            "slug": draft.slug,
                            "scope_tier": draft.scope_tier,
                            "owner_id": draft.owner_id,
                            "verified": ok,
                        },
                        reason=note,
                        actor="dreamer",
                    ),
                    dry_run=dry_run,
                )

    def _run_stage3_split_oversized(
        self,
        oversized_paths: list[str],
        report: DreamReport,
        *,
        dry_run: bool,
        touched_scopes: set[tuple[str | None, str | None]],
    ) -> None:
        """Split oversized derived memory files into focused child files."""
        assert self._llm is not None
        seen: set[str] = set()
        for path in oversized_paths:
            if path in seen:
                continue
            seen.add(path)
            existing = self._backend.get_file(path)
            if existing is None or existing.status != "active":
                continue
            parent_prefix = path.rsplit("/", 1)[0] + "/"
            user_prompt = (
                f"OVERSIZED FILE PATH: {path}\n"
                f"REQUIRED PARENT PREFIX: {parent_prefix}\n"
                f"MAX_FILE_CHARS: {self._config.dreaming.max_file_chars}\n\n"
                f"CONTENT:\n{self._redact(existing.content)}"
            )
            try:
                response = self._llm.complete(
                    [
                        LLMMessage(role="system", content=CONSOLIDATION_SPLIT_SYSTEM_PROMPT),
                        LLMMessage(role="user", content=user_prompt),
                    ],
                    json_mode=True,
                )
                report.prompt_tokens += response.prompt_tokens
                report.completion_tokens += response.completion_tokens
                payload = parse_json_object(response.content)
            except LLMClientError as exc:
                report.warnings.append(f"Stage 3 split failed for {path}: {exc}")
                continue

            child_specs = payload.get("files")
            if not isinstance(child_specs, list) or not child_specs:
                continue

            scope = scope_for_owner(existing.scope_tier, existing.owner_id)
            elevated = existing.scope_tier in {"global", "org"}
            written_children = 0
            for child in child_specs:
                if not isinstance(child, dict):
                    continue
                raw_child_path = str(child.get("path") or "").strip()
                try:
                    norm_child = normalize_path(raw_child_path)
                except InvalidPathError:
                    report.warnings.append(f"Stage 3 skipped invalid split path {raw_child_path!r}")
                    continue
                if not norm_child.startswith(parent_prefix) or norm_child == path:
                    report.warnings.append(
                        f"Stage 3 skipped out-of-prefix split path {norm_child!r}"
                    )
                    continue
                child_content = str(child.get("content") or "").strip()
                if not child_content:
                    continue
                child_summary = str(child.get("summary") or "").strip()
                child_title = str(child.get("title") or "").strip()
                raw_kind = str(child.get("kind") or existing.kind).strip().lower()
                kind = cast(FileKind, raw_kind if raw_kind in _VALID_FILE_KINDS else existing.kind)
                if not dry_run:
                    try:
                        saved = self._vfs.write(
                            norm_child,
                            child_content,
                            scope,
                            summary=child_summary,
                            title=child_title,
                            kind=kind,
                            actor="dreamer",
                            reason=f"split_from:{path}",
                            elevated=elevated,
                        )
                        self._notify_file_written(saved)
                        written_children += 1
                    except DreamMemError as exc:
                        report.warnings.append(f"Stage 3 rejected child {norm_child!r}: {exc}")
                else:
                    written_children += 1

            if written_children > 0:
                report.files_split += 1
                touched_scopes.add((scope.org_id, scope.user_id))

                if payload.get("archive_original", True):
                    if self._config.dreaming.require_approval_for_deletes or elevated:
                        self._stage_mutation(
                            report,
                            PendingMutation(
                                action="delete_file",
                                target=path,
                                scope_tier=existing.scope_tier,
                                owner_id=existing.owner_id,
                                payload={"path": path, "reason": "split_into_child_files"},
                                reason=f"Replaced by {written_children} split files",
                                actor="dreamer",
                            ),
                            dry_run=dry_run,
                        )
                    elif not dry_run:
                        self._vfs.delete(path, scope, actor="dreamer", reason="split_replaced")

    def run(
        self,
        *,
        scope: Scope | None = None,
        dry_run: bool = False,
        now: datetime | None = None,
    ) -> DreamReport:
        """Execute all 6 dreaming stages safely (serialized via dream mutex)."""
        with self._run_lock:
            report = DreamReport(dry_run=dry_run, started_at=now or utc_now())
            touched_scopes: set[tuple[str | None, str | None]] = set()

            # Stage 0: Deterministic zero-LLM maintenance curator.
            maint = run_deterministic_maintenance(
                self._backend,
                self._config.dreaming,
                now=now,
                dry_run=dry_run,
            )
            report.files_marked_stale = maint.files_marked_stale
            report.files_archived = maint.files_archived
            report.recipes_retired = maint.recipes_retired
            if not dry_run and (
                maint.files_marked_stale or maint.files_archived or maint.recipes_retired
            ):
                self._vfs._cache.invalidate_prefix("index:")
                self._recipes._cache.invalidate_prefix("recipes:")
            oversized_paths = list(maint.oversized_paths)

            if self._llm is None:
                episodes = self._backend.list_episodes(
                    scope=scope,
                    undreamed_only=True,
                    limit=self._config.dreaming.batch_size,
                )
                report.episodes_scanned = len(episodes)
                if episodes:
                    report.warnings.append(
                        "No LLMClient configured; skipped LLM Stages 1-3 "
                        f"({len(episodes)} undreamed episodes retained for next run)."
                    )
            else:
                # Drain undreamed episodes across pages, never marking failed episodes dreamed.
                seen_ids: set[str] = set()
                max_pages = 1 if dry_run else 25
                for _page in range(max_pages):
                    episodes = self._backend.list_episodes(
                        scope=scope,
                        undreamed_only=True,
                        limit=self._config.dreaming.batch_size,
                    )
                    if not episodes:
                        break
                    fresh = [ep for ep in episodes if ep.id not in seen_ids]
                    if not fresh:
                        break
                    seen_ids.update(ep.id for ep in fresh)
                    report.episodes_scanned += len(fresh)

                    new_oversized, failed_ids = self._run_stage1_facts(
                        fresh,
                        report,
                        dry_run=dry_run,
                        touched_scopes=touched_scopes,
                    )
                    oversized_paths.extend(new_oversized)

                    self._run_stage2_recipes(fresh, report, dry_run=dry_run)

                    if not dry_run:
                        succeeded = [ep.id for ep in fresh if ep.id not in failed_ids]
                        if succeeded:
                            self._backend.mark_episodes_dreamed(succeeded, utc_now())
                        if not succeeded:
                            break
                    if len(fresh) < self._config.dreaming.batch_size:
                        break

                # Stage 3: Split oversized derived files.
                if oversized_paths:
                    self._run_stage3_split_oversized(
                        oversized_paths,
                        report,
                        dry_run=dry_run,
                        touched_scopes=touched_scopes,
                    )

            # Stage 4: Governance accounting (already recorded on report.mutations_staged).
            # Stage 5: Regenerate deterministic memory.md indexes and persist audit report.
            if not dry_run:
                if not touched_scopes and scope is not None:
                    touched_scopes.add((scope.org_id, scope.user_id))
                if not touched_scopes:
                    touched_scopes.add((None, None))
                for org_id, user_id in sorted(
                    touched_scopes, key=lambda p: (p[0] or "", p[1] or "")
                ):
                    rebuilt = self._vfs.rebuild_index(Scope(org_id=org_id, user_id=user_id))
                    if rebuilt is not None:
                        report.indexes_rebuilt += 1

            report.finished_at = utc_now()
            if not dry_run:
                self._backend.record_dream_run(report)
            return report
