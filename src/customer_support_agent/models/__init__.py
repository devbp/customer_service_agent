"""The project's models, one file per kind:

    config.py      every model name (chat, fallbacks, embeddings, re-rankers): change them here
    chat.py        the chat model and fallback middleware
    embeddings.py  local (Hugging Face) and online (OpenRouter) embeddings
    rerankers.py   local (Qwen3-Reranker) and online (chat model) re-rankers
"""

from .chat import fallback_middleware, make_chat_model
from .config import (
    CHAT_MODEL,
    FALLBACK_MODELS,
    LOCAL_EMBEDDING_MODEL,
    LOCAL_RERANK_MODEL,
    ONLINE_EMBEDDING_MODEL,
    ONLINE_RERANK_MODEL,
)
from .embeddings import LazyEmbeddings, OpenRouterEmbeddings, make_embeddings
from .rerankers import LLMReranker, Qwen3Reranker

__all__ = [
    "CHAT_MODEL",
    "FALLBACK_MODELS",
    "LOCAL_EMBEDDING_MODEL",
    "LOCAL_RERANK_MODEL",
    "ONLINE_EMBEDDING_MODEL",
    "ONLINE_RERANK_MODEL",
    "LLMReranker",
    "LazyEmbeddings",
    "OpenRouterEmbeddings",
    "Qwen3Reranker",
    "fallback_middleware",
    "make_chat_model",
    "make_embeddings",
]
