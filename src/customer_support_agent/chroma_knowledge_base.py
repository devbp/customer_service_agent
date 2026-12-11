"""Vector knowledge base for the Lightify FAQ PDF, stored locally in Chroma.

Same interface as FAQKnowledgeBase (pgvector), but needs no database server:
Chroma persists to a folder on disk.

Build it (only if empty):  python -m uv run python -m customer_support_agent.chroma_knowledge_base
Force a rebuild:           ... -m customer_support_agent.chroma_knowledge_base --rebuild
(Use -m: running the file directly lets customer_support_agent.py shadow the package.)
Then search it:            ChromaFAQKnowledgeBase().search("How do I reset my gateway?")
"""

import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from customer_support_agent.knowledge_base import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_PDF,
    load_and_split_pdf,
    make_embeddings,
)

# <project root>/chroma_db  (gitignored)
DEFAULT_PERSIST_DIR = Path(__file__).resolve().parents[2] / "chroma_db"
DEFAULT_COLLECTION = "lightify_faqs"


class LazyEmbeddings(Embeddings):
    """Loads the HuggingFace model on the first embed call, not at startup.

    Checking whether the collection is empty needs no model, so startup stays fast;
    the model loads only when something is embedded (a build or the first search).
    """

    def __init__(self, model_name: str):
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


class ChromaFAQKnowledgeBase:
    """Loads the FAQ PDF, embeds the chunks, and stores/searches them in a local Chroma collection."""

    def __init__(
        self,
        persist_directory: Path | str = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ):
        self.collection_name = collection_name
        self.persist_directory = str(persist_directory)
        self.embeddings = LazyEmbeddings(embedding_model)
        self.store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
            # Embeddings are normalized, so cosine distance matches the pgvector setup.
            collection_metadata={"hnsw:space": "cosine"},
        )

    def is_empty(self) -> bool:
        """True if no vectors are stored yet (no model needed for this check)."""
        return not self.store.get(limit=1)["ids"]

    def ensure_built(self, pdf_path: Path = DEFAULT_PDF) -> int:
        """Embed the PDF only if the collection is empty. Returns the number of chunks
        embedded now (0 if the stored vectors were reused)."""
        return self.build(pdf_path) if self.is_empty() else 0

    def build(self, pdf_path: Path = DEFAULT_PDF) -> int:
        """Clear the collection and store embeddings for every chunk. Returns the chunk count."""
        chunks = load_and_split_pdf(pdf_path)
        # reset_collection() empties it, so re-running doesn't duplicate chunks.
        self.store.reset_collection()
        self.store.add_documents(chunks)
        return len(chunks)

    def search(self, query: str, k: int = 4) -> list[Document]:
        """Return the k chunks most similar to the query."""
        return self.store.similarity_search(query, k=k)


def main() -> None:
    kb = ChromaFAQKnowledgeBase()
    if "--rebuild" in sys.argv:
        count = kb.build()
    else:
        count = kb.ensure_built()
    if count:
        print(f"Stored {count} chunks in Chroma collection '{kb.collection_name}' at {kb.persist_directory}\n")
    else:
        print(f"Collection '{kb.collection_name}' already has vectors; skipped embedding "
              f"(use --rebuild to re-embed).\n")

    query = "How do I reset the LIGHTIFY gateway?"
    print(f"Test search: {query!r}")
    for doc in kb.search(query, k=2):
        page = doc.metadata.get("page", "?")
        print(f"\n--- page {page} ---\n{doc.page_content[:300]}")


if __name__ == "__main__":
    main()
