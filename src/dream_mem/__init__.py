"""dream-mem: SQL-first, prefix-cache-safe agent memory with offline dreaming."""

from dream_mem.client import AsyncDreamMem, DreamMem
from dream_mem.config import (
    DreamingConfig,
    DreamMemConfig,
    EmbeddingConfig,
    LLMConfig,
    SecurityConfig,
    StorageConfig,
)
from dream_mem.dreaming import AutoDreamer
from dream_mem.exceptions import (
    ApprovalRequiredError,
    DreamMemError,
    InvalidPathError,
    LLMClientError,
    PatchError,
    RecipeValidationError,
    ScopeViolationError,
    StorageError,
    ThreatBlockedError,
)
from dream_mem.llm import (
    Embedder,
    LLMClient,
    LLMMessage,
    LLMResponse,
    OpenAICompatEmbedder,
    OpenAICompatLLM,
    cosine_similarity,
)
from dream_mem.models import (
    DerivedFile,
    DreamReport,
    Episode,
    EpisodeEvent,
    FileRevision,
    PendingMutation,
    Recipe,
    Scope,
    SearchHit,
)
from dream_mem.recipes import RecipeVerifier
from dream_mem.security import (
    SecretRedactor,
    StreamingContextScrubber,
    ThreatMatch,
    ThreatScanner,
    build_memory_context_block,
    fence_recalled_context,
)
from dream_mem.session import AsyncMemorySession, MemorySession
from dream_mem.storage import SQLiteBackend, StorageBackend, parse_time_bound

__version__ = "0.3.0"

__all__ = [
    "ApprovalRequiredError",
    "AsyncDreamMem",
    "AsyncMemorySession",
    "AutoDreamer",
    "DerivedFile",
    "DreamMem",
    "DreamMemConfig",
    "DreamMemError",
    "DreamReport",
    "DreamingConfig",
    "Embedder",
    "EmbeddingConfig",
    "Episode",
    "EpisodeEvent",
    "FileRevision",
    "InvalidPathError",
    "LLMClient",
    "LLMClientError",
    "LLMConfig",
    "LLMMessage",
    "LLMResponse",
    "MemorySession",
    "OpenAICompatEmbedder",
    "OpenAICompatLLM",
    "PatchError",
    "PendingMutation",
    "Recipe",
    "RecipeValidationError",
    "RecipeVerifier",
    "SQLiteBackend",
    "Scope",
    "ScopeViolationError",
    "SearchHit",
    "SecretRedactor",
    "SecurityConfig",
    "StorageBackend",
    "StorageConfig",
    "StorageError",
    "StreamingContextScrubber",
    "ThreatBlockedError",
    "ThreatMatch",
    "ThreatScanner",
    "__version__",
    "build_memory_context_block",
    "cosine_similarity",
    "fence_recalled_context",
    "parse_time_bound",
]
