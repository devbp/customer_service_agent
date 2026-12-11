"""Vector knowledge base for the Lightify FAQ PDF, stored in local Postgres (pgvector).

Build it once:   python -m uv run python src/customer_support_agent/knowledge_base.py
Then search it:  FAQKnowledgeBase().search("How do I reset my gateway?")
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_PDF = Path(__file__).parent / "lightify_faqs.pdf"
DEFAULT_TABLE = "lightify_faqs"
# Local sentence-transformers model (downloaded once, runs on CPU). Produces 768-dim vectors.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"


def load_and_split_pdf(pdf_path: Path = DEFAULT_PDF) -> list[Document]:
    """Read the PDF (one Document per page) and split it into overlapping chunks.

    Shared by every knowledge base backend so they all index identical chunks.
    """
    pages = PyPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )
    return splitter.split_documents(pages)


def make_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Local sentence-transformers embeddings, normalized for cosine similarity."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def _sqlalchemy_url(db_uri: str) -> str:
    """PGEngine uses SQLAlchemy, which needs the psycopg driver named in the URL."""
    if db_uri.startswith("postgresql://"):
        return "postgresql+psycopg://" + db_uri[len("postgresql://"):]
    return db_uri


class FAQKnowledgeBase:
    """Loads the FAQ PDF, splits it into chunks, embeds them, and stores/searches them in pgvector."""

    def __init__(
        self,
        db_uri: str | None = None,
        table_name: str = DEFAULT_TABLE,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ):
        self.table_name = table_name
        self.embeddings = make_embeddings(embedding_model)
        self.engine = PGEngine.from_connection_string(
            url=_sqlalchemy_url(db_uri or os.environ["DATABASE_URL"])
        )
        self._store: PGVectorStore | None = None

    @property
    def store(self) -> PGVectorStore:
        """The vector store for the table (the table must already exist; see build())."""
        if self._store is None:
            self._store = PGVectorStore.create_sync(
                engine=self.engine,
                embedding_service=self.embeddings,
                table_name=self.table_name,
            )
        return self._store

    def load_and_split(self, pdf_path: Path = DEFAULT_PDF) -> list[Document]:
        """Read the PDF (one Document per page) and split it into overlapping chunks."""
        return load_and_split_pdf(pdf_path)

    def build(self, pdf_path: Path = DEFAULT_PDF) -> int:
        """(Re)create the table and store embeddings for every chunk. Returns the chunk count."""
        chunks = self.load_and_split(pdf_path)
        vector_size = len(self.embeddings.embed_query("sample text"))
        # overwrite_existing=True drops the old table, so re-running doesn't duplicate rows.
        self.engine.init_vectorstore_table(
            table_name=self.table_name,
            vector_size=vector_size,
            overwrite_existing=True,
        )
        self._store = None  # table was recreated
        self.store.add_documents(chunks)
        return len(chunks)

    def search(self, query: str, k: int = 4) -> list[Document]:
        """Return the k chunks most similar to the query."""
        return self.store.similarity_search(query, k=k)


def main() -> None:
    kb = FAQKnowledgeBase()
    count = kb.build()
    print(f"Stored {count} chunks in table '{kb.table_name}'.\n")

    query = "How do I reset the LIGHTIFY gateway?"
    print(f"Test search: {query!r}")
    for doc in kb.search(query, k=2):
        page = doc.metadata.get("page", "?")
        print(f"\n--- page {page} ---\n{doc.page_content[:300]}")


if __name__ == "__main__":
    main()
