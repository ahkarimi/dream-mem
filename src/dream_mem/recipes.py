"""Concise procedural recipes with static contract checks, verification, and lazy-pull menu."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from dream_mem.config import DreamingConfig, SecurityConfig
from dream_mem.exceptions import RecipeValidationError
from dream_mem.models import Recipe, Scope, utc_now
from dream_mem.security.redactor import SecretRedactor
from dream_mem.security.threats import ThreatScanner
from dream_mem.storage.base import StorageBackend
from dream_mem.storage.cache import TTLCache

RecipeVerifier = Callable[[Recipe], tuple[bool, str]]

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def token_jaccard(a: str, b: str) -> float:
    """Compute case-insensitive Unicode word-set Jaccard similarity."""
    set_a = {tok.lower() for tok in _WORD_RE.findall(a)}
    set_b = {tok.lower() for tok in _WORD_RE.findall(b)}
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def _looks_like_json_blob(text: str) -> bool:
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        parsed = json.loads(stripped)
        return isinstance(parsed, dict)
    except json.JSONDecodeError:
        return False


def format_recipe_prose(recipe: Recipe) -> str:
    """Render an active recipe as concise prose with explicit negative guards."""
    lines: list[str] = [f"RECIPE: {recipe.slug}", recipe.prose_body.strip()]
    if recipe.required_tools:
        lines.append(f"Tools: {', '.join(recipe.required_tools)}")
    if recipe.not_applicable_when:
        lines.append("Guards (do NOT use when): " + "; ".join(recipe.not_applicable_when))
    return "\n".join(lines)


class RecipeManager:
    """Manages concise procedural recipes: validation, verification, caching, and lazy-pull."""

    def __init__(
        self,
        backend: StorageBackend,
        cache: TTLCache[str, list[Recipe]],
        dreaming_config: DreamingConfig,
        security_config: SecurityConfig,
        *,
        verifiers: list[RecipeVerifier] | None = None,
        scanner: ThreatScanner | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self._backend = backend
        self._cache = cache
        self._dreaming = dreaming_config
        self._security = security_config
        self._verifiers: list[RecipeVerifier] = list(verifiers or [])
        self._scanner = scanner or ThreatScanner()
        self._redactor = redactor or SecretRedactor()

    def register_verifier(self, verifier: RecipeVerifier) -> None:
        """Attach an additional verification gate run before recipe promotion."""
        self._verifiers.append(verifier)

    def _scope_filters(self, scope: Scope) -> tuple[tuple[str, ...], tuple[str, ...]]:
        tiers: list[str] = ["global"]
        owners: list[str] = ["global"]
        if scope.org_id:
            tiers.append("org")
            owners.append(scope.org_id)
        return tuple(tiers), tuple(owners)

    def validate_static(
        self,
        recipe: Recipe,
        *,
        existing_active: list[Recipe] | None = None,
    ) -> None:
        """Enforce kebab-case slug, safety scan, concise prose caps, guards, and overlap."""
        if not SLUG_RE.match(recipe.slug):
            raise RecipeValidationError(
                f"Invalid recipe slug {recipe.slug!r}: must be lowercase kebab-case"
            )
        scope_line = recipe.scope_line.strip()
        prose_body = recipe.prose_body.strip()
        if not scope_line:
            raise RecipeValidationError(f"Recipe {recipe.slug!r} must have a non-empty scope_line")
        if not prose_body:
            raise RecipeValidationError(f"Recipe {recipe.slug!r} must have a non-empty prose_body")
        if len(scope_line) > self._dreaming.recipe_max_scope_chars:
            max_scope = self._dreaming.recipe_max_scope_chars
            raise RecipeValidationError(
                f"Recipe {recipe.slug!r} scope_line exceeds {max_scope} chars "
                f"(got {len(scope_line)})"
            )
        if len(prose_body) > self._dreaming.recipe_max_prose_chars:
            max_prose = self._dreaming.recipe_max_prose_chars
            raise RecipeValidationError(
                f"Recipe {recipe.slug!r} prose_body exceeds {max_prose} chars "
                f"(got {len(prose_body)}). Keep recipes concise (3-6 steps + guards)."
            )
        if _looks_like_json_blob(prose_body):
            raise RecipeValidationError(
                f"Recipe {recipe.slug!r} prose_body must be concise prose, not a raw JSON object"
            )
        guards = [g.strip() for g in recipe.not_applicable_when if g.strip()]
        if not guards:
            raise RecipeValidationError(
                f"Recipe {recipe.slug!r} must declare at least one not_applicable_when guard"
            )
        if self._security.enable_threat_scan:
            for field_text in (scope_line, prose_body, *recipe.applicable_when, *guards):
                self._scanner.assert_safe(field_text, scope="strict")

        active_pool = (
            existing_active
            if existing_active is not None
            else self._backend.list_recipes(
                scope_tiers=(recipe.scope_tier,),
                owner_ids=(recipe.owner_id,),
                status="active",
            )
        )
        candidate_text = f"{scope_line} {' '.join(recipe.applicable_when)}"
        for other in active_pool:
            if other.slug == recipe.slug and other.owner_id == recipe.owner_id:
                continue
            other_text = f"{other.scope_line} {' '.join(other.applicable_when)}"
            similarity = token_jaccard(candidate_text, other_text)
            if similarity >= self._dreaming.recipe_overlap_jaccard_threshold:
                raise RecipeValidationError(
                    f"Recipe {recipe.slug!r} overlaps too closely with active recipe "
                    f"{other.slug!r} (Jaccard={similarity:.2f} >= "
                    f"{self._dreaming.recipe_overlap_jaccard_threshold:.2f})"
                )

    def _sanitize(self, recipe: Recipe) -> Recipe:
        if not self._security.enable_secret_redaction:
            return recipe
        return recipe.model_copy(
            update={
                "scope_line": self._redactor.redact_text(recipe.scope_line.strip()),
                "prose_body": self._redactor.redact_text(recipe.prose_body.strip()),
                "applicable_when": [
                    self._redactor.redact_text(item.strip())
                    for item in recipe.applicable_when
                    if item.strip()
                ],
                "not_applicable_when": [
                    self._redactor.redact_text(item.strip())
                    for item in recipe.not_applicable_when
                    if item.strip()
                ],
            }
        )

    def propose(self, recipe: Recipe) -> Recipe:
        """Sanitize, validate, and store a recipe as a draft (never auto-activates)."""
        clean = self._sanitize(recipe)
        self.validate_static(clean)
        draft = clean.model_copy(update={"status": "draft"})
        saved = self._backend.upsert_recipe(draft)
        self._cache.invalidate_prefix("recipes:")
        return saved

    def verify_candidate(self, recipe: Recipe) -> tuple[bool, str, Recipe]:
        """Sanitize and verify *recipe* in memory without mutating the database."""
        clean = self._sanitize(recipe)
        try:
            self.validate_static(clean)
        except RecipeValidationError as exc:
            return False, f"FAIL: {exc}", clean
        notes: list[str] = ["static=ok"]
        for verifier in self._verifiers:
            ok, msg = verifier(clean)
            if not ok:
                return False, f"FAIL: {msg}", clean
            notes.append(msg or "ok")
        return True, "PASS: " + "; ".join(notes), clean.model_copy(
            update={"verification_notes": "PASS: " + "; ".join(notes)}
        )

    def apply_and_activate(self, recipe: Recipe) -> Recipe:
        """Apply a verified recipe candidate (e.g. an approved active refinement) as active."""
        clean = self._sanitize(recipe)
        self.validate_static(clean)
        active = self._backend.upsert_recipe(clean.model_copy(update={"status": "active"}))
        self._cache.invalidate_prefix("recipes:")
        return active

    def verify(
        self,
        slug: str,
        *,
        scope_tier: str = "global",
        owner_id: str = "global",
    ) -> tuple[bool, str, Recipe]:
        """Run static contract checks plus all custom verifiers on a stored recipe."""
        recipe = self._backend.get_recipe(slug, scope_tier=scope_tier, owner_id=owner_id)
        if recipe is None:
            raise RecipeValidationError(f"Recipe not found: {scope_tier}/{owner_id}/{slug}")
        try:
            self.validate_static(recipe)
        except RecipeValidationError as exc:
            updated = self._backend.upsert_recipe(
                recipe.model_copy(update={"verification_notes": f"FAIL: {exc}"})
            )
            return False, str(exc), updated

        notes: list[str] = ["static=ok"]
        for verifier in self._verifiers:
            ok, msg = verifier(recipe)
            if not ok:
                note = f"FAIL: {msg}"
                updated = self._backend.upsert_recipe(
                    recipe.model_copy(update={"verification_notes": note})
                )
                return False, msg, updated
            notes.append(msg or "ok")

        next_status = "active" if recipe.status == "active" else "verified"
        updated = self._backend.upsert_recipe(
            recipe.model_copy(
                update={
                    "status": next_status,
                    "verification_notes": "PASS: " + "; ".join(notes),
                }
            )
        )
        self._cache.invalidate_prefix("recipes:")
        return True, updated.verification_notes, updated

    def activate(
        self,
        slug: str,
        *,
        scope_tier: str = "global",
        owner_id: str = "global",
    ) -> Recipe:
        """Promote a verified recipe to active status so it appears in Turn-1 menus."""
        recipe = self._backend.get_recipe(slug, scope_tier=scope_tier, owner_id=owner_id)
        if recipe is None:
            raise RecipeValidationError(f"Recipe not found: {scope_tier}/{owner_id}/{slug}")
        if recipe.status == "active":
            return recipe
        if recipe.status != "verified":
            ok, note, recipe = self.verify(slug, scope_tier=scope_tier, owner_id=owner_id)
            if not ok:
                raise RecipeValidationError(f"Cannot activate unverified recipe {slug!r}: {note}")
        active = self._backend.upsert_recipe(recipe.model_copy(update={"status": "active"}))
        self._cache.invalidate_prefix("recipes:")
        return active

    def retire(
        self,
        slug: str,
        *,
        scope_tier: str = "global",
        owner_id: str = "global",
        reason: str = "",
    ) -> Recipe:
        """Retire a recipe so it is removed from Turn-1 menus and load_recipe()."""
        recipe = self._backend.get_recipe(slug, scope_tier=scope_tier, owner_id=owner_id)
        if recipe is None:
            raise RecipeValidationError(f"Recipe not found: {scope_tier}/{owner_id}/{slug}")
        note = f"RETIRED: {reason}" if reason else recipe.verification_notes
        retired = self._backend.upsert_recipe(
            recipe.model_copy(update={"status": "retired", "verification_notes": note})
        )
        self._cache.invalidate_prefix("recipes:")
        return retired

    def get_active_for_scope(self, scope: Scope) -> list[Recipe]:
        """Return cached active recipes visible to *scope* (global + matching org)."""
        cache_key = f"recipes:org={scope.org_id or ''}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        tiers, owners = self._scope_filters(scope)
        items = self._backend.list_recipes(scope_tiers=tiers, owner_ids=owners, status="active")
        # Filter strictly so global recipes match only owner_id='global' and org matches org_id.
        visible = [
            r
            for r in items
            if (r.scope_tier == "global" and r.owner_id == "global")
            or (r.scope_tier == "org" and scope.org_id is not None and r.owner_id == scope.org_id)
        ]
        # Deterministic ordering; org-specific recipe shadows a global one with the same slug.
        by_slug: dict[str, Recipe] = {}
        for item in visible:
            if item.slug not in by_slug or item.scope_tier == "org":
                by_slug[item.slug] = item
        result = [by_slug[slug] for slug in sorted(by_slug)]
        self._cache.set(cache_key, result)
        return result

    def load_recipe(self, slug: str, scope: Scope) -> str:
        """O(1) exact lookup of an active recipe visible to *scope*."""
        key = slug.strip().lower()
        active_map = {r.slug: r for r in self.get_active_for_scope(scope)}
        recipe = active_map.get(key)
        if recipe is None:
            valid = ", ".join(sorted(active_map)) or "(none)"
            return f"Error: unknown or inactive recipe_id {slug!r}. Valid IDs: {valid}."
        self._backend.record_recipe_usage(
            recipe.slug,
            scope_tier=recipe.scope_tier,
            owner_id=recipe.owner_id,
            used_at=utc_now(),
        )
        return format_recipe_prose(recipe)

    def render_recipe_menu(self, scope: Scope) -> str:
        """Render the compact Turn-1 lazy-pull recipe menu for *scope*."""
        active = self.get_active_for_scope(scope)
        if not active:
            return ""
        lines: list[str] = [
            "AVAILABLE RECIPES (call load_recipe(recipe_id) ONLY if one clearly covers the "
            "entire request):"
        ]
        total_chars = len(lines[0])
        budget = self._security.menu_max_chars
        for recipe in active:
            entry = f"- {recipe.slug}: {' '.join(recipe.scope_line.split())}"
            if total_chars + len(entry) + 32 > budget:
                lines.append(f"- ... ({len(active) - (len(lines) - 1)} more; use search_memory)")
                break
            lines.append(entry)
            total_chars += len(entry) + 1
        lines.append("END AVAILABLE RECIPES")
        return "\n".join(lines)
