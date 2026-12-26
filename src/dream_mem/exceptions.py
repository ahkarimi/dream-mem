"""Typed exception hierarchy for dream-mem."""

from __future__ import annotations


class DreamMemError(Exception):
    """Base exception for all dream-mem errors."""


class ScopeViolationError(DreamMemError):
    """Raised when an operation attempts unauthorized cross-tenant access or spoofing."""


class InvalidPathError(DreamMemError):
    """Raised when a virtual-filesystem path is malformed or attempts traversal."""


class ThreatBlockedError(DreamMemError):
    """Raised when content triggers a prompt-injection or exfiltration threat pattern."""

    def __init__(self, pattern_id: str, detail: str) -> None:
        self.pattern_id = pattern_id
        self.detail = detail
        super().__init__(f"Content blocked by threat rule '{pattern_id}': {detail}")


class RecipeValidationError(DreamMemError):
    """Raised when a procedural recipe violates the concise prose contract or fails checks."""


class ApprovalRequiredError(DreamMemError):
    """Raised when a governed mutation has been staged in pending_mutations."""

    def __init__(self, mutation_id: str, detail: str) -> None:
        self.mutation_id = mutation_id
        self.detail = detail
        super().__init__(f"Approval required (mutation_id={mutation_id}): {detail}")


class PatchError(DreamMemError):
    """Raised when a targeted single-span patch cannot be applied cleanly."""

    def __init__(self, failure_class: str, detail: str) -> None:
        self.failure_class = failure_class
        self.detail = detail
        super().__init__(detail)


class LLMClientError(DreamMemError):
    """Raised when an LLM call fails or returns unparseable structured output."""


class StorageError(DreamMemError):
    """Raised when a storage backend operation fails."""
