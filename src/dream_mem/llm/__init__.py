"""LLM and optional embedding client seams."""

from dream_mem.llm.base import LLMClient, LLMMessage, LLMResponse, parse_json_object
from dream_mem.llm.embeddings import Embedder, OpenAICompatEmbedder, cosine_similarity
from dream_mem.llm.openai_compat import OpenAICompatLLM

__all__ = [
    "Embedder",
    "LLMClient",
    "LLMMessage",
    "LLMResponse",
    "OpenAICompatEmbedder",
    "OpenAICompatLLM",
    "cosine_similarity",
    "parse_json_object",
]
