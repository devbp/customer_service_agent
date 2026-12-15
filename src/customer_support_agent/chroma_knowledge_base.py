"""Vector knowledge base for the Lightify FAQ PDF, stored locally in Chroma.

Chroma persists to a folder on disk (<project root>/chroma_db); no database server needed.

Build it (only if empty):  python -m uv run python -m customer_support_agent.chroma_knowledge_base
Force a rebuild:           ... -m customer_support_agent.chroma_knowledge_base --rebuild
Then search it:            ChromaFAQKnowledgeBase().search("How do I reset my gateway?")

Search is two-stage:
1. Vector search (Qwen/Qwen3-Embedding-0.6B) finds fetch_k candidate passages.
2. Qwen/Qwen3-Reranker-0.6B scores how well each one answers the question; the top k are kept.
Both models download on first use. Turn re-ranking off with
ChromaFAQKnowledgeBase(rerank_model=None) or search(..., rerank=False).

The collection records which embedding model built it; ensure_built() re-embeds the PDF
when the model changes (vectors from different models can't be compared).

More files (PDF, TXT, MD) can be appended with add_file() — the admin app's "Knowledge base"
view does this. They are saved in <project root>/knowledge_files and embedded without
rebuilding the rest; a rebuild re-embeds them along with the FAQ PDF.
"""

import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from customer_support_agent.reranker import DEFAULT_RERANK_MODEL, Qwen3Reranker

DEFAULT_PDF = Path(__file__).parent / "lightify_faqs.pdf"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# <project root>/chroma_db  (gitignored)
DEFAULT_PERSIST_DIR = PROJECT_ROOT / "chroma_db"
# Files added through the admin app (gitignored). Kept on disk so a rebuild re-embeds them.
DEFAULT_FILES_DIR = PROJECT_ROOT / "knowledge_files"
SUPPORTED_TYPES = (".pdf", ".txt", ".md")
DEFAULT_COLLECTION = "lightify_faqs"
# Candidates taken from the vector search before re-ranking. Re-ranking costs ~1s per
# candidate on CPU, so keep this small; the Qwen vector search already ranks well.
DEFAULT_FETCH_K = 8

# Local embedding model (downloaded once, runs on CPU). Produces 1024-dim vectors.
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
# Qwen3-Embedding is instruction-aware: queries get a task instruction, passages are
# embedded as they are.
QUERY_INSTRUCTION = (
    "Instruct: Given a customer's support question about LIGHTIFY smart lighting, "
    "retrieve FAQ passages that answer it\nQuery:"
)


def load_and_split_file(path: Path) -> list[Document]:
    """Read a PDF (one Document per page), TXT or MD file and split it into overlapping
    chunks. Every chunk's metadata["source"] is the file name."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif suffix in (".txt", ".md"):
        docs = [Document(page_content=path.read_text(encoding="utf-8", errors="replace"))]
    else:
        raise ValueError(f"Unsupported file type {suffix!r}; use one of {', '.join(SUPPORTED_TYPES)}.")
    for doc in docs:
        doc.metadata["source"] = path.name
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
    return [c for c in splitter.split_documents(docs) if c.page_content.strip()]


def load_and_split_pdf(pdf_path: Path = DEFAULT_PDF) -> list[Document]:
    """Read the PDF and split it into overlapping chunks."""
    return load_and_split_file(pdf_path)


def make_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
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
    """Loads the FAQ PDF, embeds the chunks, and stores/searches them in a local Chroma collection.

    The vector search compares the question and each passage as two separate vectors. The
    re-ranker reads the question and a passage together and judges whether the passage
    answers it: slower, so it runs only on the vector search's top candidates, but much
    better at putting the passage with the actual answer first. Off if rerank_model is None."""

    def __init__(
        self,
        persist_directory: Path | str = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        rerank_model: str | None = DEFAULT_RERANK_MODEL,
        fetch_k: int = DEFAULT_FETCH_K,
        files_directory: Path | str = DEFAULT_FILES_DIR,
    ):
        self.collection_name = collection_name
        self.files_directory = Path(files_directory)
        self.persist_directory = str(persist_directory)
        self.embedding_model = embedding_model
        self.embeddings = LazyEmbeddings(embedding_model)
        self.reranker = Qwen3Reranker(rerank_model) if rerank_model else None  # loads on first search
        self.fetch_k = fetch_k
        # Written after every change, so other processes (the chat app while the admin app
        # adds files) know to reload: Chroma keeps its search index in memory per process.
        self._version_file = Path(self.persist_directory) / ".kb_version"
        self._open_store()

    def _open_store(self) -> None:
        self._loaded_version = self._current_version()
        self.store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
            # Embeddings are normalized, so cosine distance is the right metric.
            # embedding_model is recorded so a model change triggers a rebuild.
            collection_metadata={"hnsw:space": "cosine", "embedding_model": self.embedding_model},
        )

    def _current_version(self) -> str:
        try:
            return self._version_file.read_text()
        except FileNotFoundError:
            return ""

    def _mark_changed(self) -> None:
        import time

        self._version_file.write_text(str(time.time_ns()))
        self._loaded_version = self._current_version()

    def _reload_if_changed(self) -> None:
        """Reopen the collection if another process changed it since we loaded it."""
        if self._current_version() != self._loaded_version:
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient.clear_system_cache()  # drop the stale in-memory index
            self._open_store()

    def is_empty(self) -> bool:
        """True if no vectors are stored yet (no model needed for this check)."""
        return not self.store.get(limit=1)["ids"]

    def built_with(self) -> str | None:
        """The embedding model the stored vectors were made with (None for older collections)."""
        return (self.store._collection.metadata or {}).get("embedding_model")

    def ensure_built(self, pdf_path: Path = DEFAULT_PDF) -> int:
        """Embed the PDF if the collection is empty or was built with another embedding
        model. Returns the number of chunks embedded now (0 if the stored vectors were reused)."""
        if self.is_empty() or self.built_with() != self.embedding_model:
            return self.build(pdf_path)
        return 0

    def added_files(self) -> list[Path]:
        """Files added with add_file(), kept in files_directory."""
        if not self.files_directory.is_dir():
            return []
        return sorted(p for p in self.files_directory.iterdir() if p.suffix.lower() in SUPPORTED_TYPES)

    def build(self, pdf_path: Path = DEFAULT_PDF) -> int:
        """Clear the collection and embed the FAQ PDF plus every added file.
        Returns the chunk count."""
        chunks = load_and_split_pdf(pdf_path)
        for path in self.added_files():
            chunks += load_and_split_file(path)
        # reset_collection() empties it, so re-running doesn't duplicate chunks.
        self.store.reset_collection()
        self.store.add_documents(chunks)
        self._mark_changed()
        return len(chunks)

    # --- Adding and removing files (used by the admin app) ---

    def sources(self) -> dict[str, int]:
        """Chunk count per file name in the collection."""
        self._reload_if_changed()
        counts: dict[str, int] = {}
        for meta in self.store.get(include=["metadatas"])["metadatas"]:
            name = Path(str((meta or {}).get("source", "unknown"))).name
            counts[name] = counts.get(name, 0) + 1
        return counts

    def _delete_source(self, name: str) -> int:
        ids = self.store.get(where={"source": name})["ids"]
        if ids:
            self.store.delete(ids=ids)
        return len(ids)

    def add_file(self, filename: str, data: bytes) -> int:
        """Save a PDF/TXT/MD file and append its chunks to the collection (no full rebuild).
        A file with the same name replaces the earlier one. Returns the chunks added."""
        name = Path(filename).name  # no directories from the uploaded name
        if Path(name).suffix.lower() not in SUPPORTED_TYPES:
            raise ValueError(f"Unsupported file type; use one of {', '.join(SUPPORTED_TYPES)}.")
        if name == DEFAULT_PDF.name:
            raise ValueError(f"{name} is the built-in FAQ; rename the file to add it.")
        self.files_directory.mkdir(parents=True, exist_ok=True)
        path = self.files_directory / name
        path.write_bytes(data)
        try:
            chunks = load_and_split_file(path)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        if not chunks:
            path.unlink(missing_ok=True)
            raise ValueError(f"No text found in {name} (a scanned PDF needs OCR first).")
        self._reload_if_changed()
        self._delete_source(name)  # replace an earlier upload of the same file
        self.store.add_documents(chunks)
        self._mark_changed()
        return len(chunks)

    def remove_file(self, name: str) -> int:
        """Delete an added file and its chunks. Returns the chunks removed."""
        path = self.files_directory / Path(name).name
        if path.parent != self.files_directory or not path.exists():
            raise ValueError(f"{name} is not an added file.")
        self._reload_if_changed()
        removed = self._delete_source(path.name)
        path.unlink()
        self._mark_changed()
        return removed

    def search(self, query: str, k: int = 4, rerank: bool = True) -> list[Document]:
        """Return the k chunks that best answer the query.

        Two stages: the vector search finds fetch_k candidates, then the Qwen3 re-ranker
        scores them and the top k are returned, each with metadata["rerank_score"]
        (0-1, the probability the passage answers the question). rerank=False (or no
        reranker) is plain vector search.
        """
        self._reload_if_changed()  # pick up files another process added or removed
        if not (rerank and self.reranker):
            return self.store.similarity_search(query, k=k)
        candidates = self.store.similarity_search(query, k=max(self.fetch_k, k))
        results = []
        for doc, score in self.reranker.rerank(query, candidates)[:k]:
            doc.metadata["rerank_score"] = round(score, 4)
            results.append(doc)
        return results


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
