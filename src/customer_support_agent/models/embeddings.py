"""Embedding models for the knowledge base: local (Hugging Face) and online (OpenRouter).

    LazyEmbeddings(LOCAL_EMBEDDING_MODEL)          # loads the model on the first embed call
    OpenRouterEmbeddings(ONLINE_EMBEDDING_MODEL)   # OpenRouter's /embeddings API

Qwen3-Embedding models are instruction-aware: queries get a task instruction, passages are
embedded as they are.
"""

import os

import httpx
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from customer_support_agent.branding import about_product
from customer_support_agent.session_costs import record_cost

from .config import LOCAL_EMBEDDING_MODEL, OPENROUTER_EMBEDDINGS_URL

QUERY_INSTRUCTION = (
    f"Instruct: Given a customer's support question{about_product()}, "
    "retrieve FAQ passages that answer it\nQuery:"
)


def make_embeddings(model_name: str = LOCAL_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Local sentence-transformers embeddings, normalized for cosine similarity.
    Qwen3 embedding models get the task instruction on queries."""
    query_kwargs = {"normalize_embeddings": True}
    if "Qwen3-Embedding" in model_name:
        query_kwargs["prompt"] = QUERY_INSTRUCTION
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs=query_kwargs,
    )


class LazyEmbeddings(Embeddings):
    """Loads the local HuggingFace model on the first embed call, not at startup."""

    def __init__(self, model_name: str = LOCAL_EMBEDDING_MODEL):
        self.model_name = model_name
        self._model: Embeddings | None = None

    def _load(self) -> Embeddings:
        if self._model is None:
            self._model = make_embeddings(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._load().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._load().embed_query(text)


class OpenRouterEmbeddings(Embeddings):
    """Embeddings from OpenRouter's /embeddings API (OPENROUTER_API_KEY from .env)."""

    def __init__(self, model_name: str, batch_size: int = 64, timeout: float = 60):
        self.model_name = model_name
        self.batch_size = batch_size
        self.timeout = timeout

    def _embed(self, texts: list[str]) -> list[list[float]]:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Online embeddings need OPENROUTER_API_KEY in .env.")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            response = httpx.post(
                OPENROUTER_EMBEDDINGS_URL,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": self.model_name, "input": texts[start : start + self.batch_size]},
                timeout=self.timeout,
            )
            if response.status_code != 200:
                message = response.json().get("error", {}).get("message", response.text)[:300]
                raise RuntimeError(f"OpenRouter embeddings failed (HTTP {response.status_code}): {message}")
            body = response.json()
            usage = body.get("usage") or {}
            record_cost(self.model_name, usage.get("cost"), usage.get("prompt_tokens", 0))  # search cost of the session
            data = sorted(body["data"], key=lambda item: item["index"])
            vectors += [item["embedding"] for item in data]
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        prefix = QUERY_INSTRUCTION if "qwen3-embedding" in self.model_name.lower() else ""
        return self._embed([prefix + text])[0]
