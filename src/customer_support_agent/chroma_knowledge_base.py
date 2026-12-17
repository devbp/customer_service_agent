"""Vector knowledge base of FAQs (a sample FAQ PDF plus added files and websites), in Chroma.

Chroma persists to a folder on disk (<project root>/chroma_db); no database server needed.

Two model modes, chosen in the admin app (saved in <project root>/kb_settings.json, so the
chat app follows the admin's choice on its next search):

- local:  Qwen3 embedding + Qwen3 re-ranker models on this computer (slow on CPU).
- online: Qwen3 embeddings through OpenRouter + a chat model on OpenRouter scoring the
          candidates (models.rerankers.LLMReranker). Needs OPENROUTER_API_KEY.

The models themselves are defined in the models package (names in models/config.py).

Vectors from different embedding models can't be compared, so each mode has its own Chroma
collection (faq_knowledge_base, faq_knowledge_base_online). sync() brings the active collection up to
date with the sources on disk: it embeds sources that are missing or changed and drops
removed ones, so switching modes only embeds what the other collection lacks.

Sync (only what's missing):  python -m uv run python -m customer_support_agent.chroma_knowledge_base
Force a full rebuild:        ... -m customer_support_agent.chroma_knowledge_base --rebuild
Then search it:              ChromaFAQKnowledgeBase().search("How do I reset my gateway?")

Search is two-stage: the vector search finds fetch_k candidate passages, then the re-ranker
scores them and the top k are kept. search(..., rerank=False) or rerank=False in the
constructor skips re-ranking.

Sources: the built-in FAQ PDF, files added with add_file() (saved in <project root>/
knowledge_files) and websites added with add_website() (page text saved in
knowledge_files/websites/<site>.json). Each chunk records its source's file time
(source_version), so sync() can tell when a file was replaced.
"""

import json
import re
import sys
import time
from pathlib import Path
from typing import Literal

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from customer_support_agent.models.config import (
    LOCAL_EMBEDDING_MODEL,
    LOCAL_RERANK_MODEL,
    ONLINE_EMBEDDING_MODEL,
    ONLINE_RERANK_MODEL,
)
from customer_support_agent.models.embeddings import LazyEmbeddings, OpenRouterEmbeddings
from customer_support_agent.models.rerankers import LLMReranker, Qwen3Reranker

DEFAULT_PDF = Path(__file__).parent / "sample_faqs.pdf"  # built-in sample FAQ; can be removed
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# <project root>/chroma_db  (gitignored)
DEFAULT_PERSIST_DIR = PROJECT_ROOT / "chroma_db"
# Files added through the admin app (gitignored). Kept on disk so a rebuild re-embeds them.
DEFAULT_FILES_DIR = PROJECT_ROOT / "knowledge_files"
# Which model mode is active (gitignored); written by the admin app.
SETTINGS_FILE = PROJECT_ROOT / "kb_settings.json"
SUPPORTED_TYPES = (".pdf", ".txt", ".md")
DEFAULT_COLLECTION = "faq_knowledge_base"
# Candidates taken from the vector search before re-ranking.
DEFAULT_FETCH_K = 8

Mode = Literal["local", "online"]
MODES: dict[str, dict] = {
    "local": {
        "label": "Local",
        "embedding_model": LOCAL_EMBEDDING_MODEL,  # runs on CPU
        "rerank_model": LOCAL_RERANK_MODEL,
        "collection_suffix": "",  # the original collection keeps its name
    },
    "online": {
        "label": "Online (OpenRouter)",
        "embedding_model": ONLINE_EMBEDDING_MODEL,
        "rerank_model": ONLINE_RERANK_MODEL,
        "collection_suffix": "_online",
        # The online re-ranker scores all candidates in one call, so it can look at more
        # of them (the local one scores each candidate separately: slower per candidate).
        "min_fetch_k": 16,
        # Passages the re-ranker scores below this are dropped (it scores 0-1: 1 answers the
        # question, 0.5 partly answers it). Measured on the evaluation goldens: the passage
        # that answers a question scores 0.7 or more; filler mostly 0-0.2. Local mode has no
        # cut-off: its re-ranker's scores are on another scale and haven't been measured.
        "min_rerank_score": 0.5,
    },
}
DEFAULT_MODE: Mode = "local"


# --- Mode setting (shared by the admin and chat apps through a small JSON file) ---


def read_settings(settings_file: Path = SETTINGS_FILE) -> dict:
    try:
        settings = json.loads(Path(settings_file).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


def save_setting(key: str, value, settings_file: Path = SETTINGS_FILE) -> None:
    """Change one setting, keeping the others."""
    settings = read_settings(settings_file)
    settings[key] = value
    Path(settings_file).write_text(json.dumps(settings), encoding="utf-8")


def read_mode(settings_file: Path = SETTINGS_FILE) -> Mode:
    mode = read_settings(settings_file).get("mode")
    return mode if mode in MODES else DEFAULT_MODE


def save_mode(mode: Mode, settings_file: Path = SETTINGS_FILE) -> None:
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; use one of {', '.join(MODES)}.")
    save_setting("mode", mode, settings_file)


def builtin_faq_enabled(settings_file: Path = SETTINGS_FILE) -> bool:
    """False once the admin removed the built-in sample FAQ PDF (the file itself stays)."""
    return read_settings(settings_file).get("builtin_faq", True) is not False


# --- Loading and splitting sources ---


def split_documents(docs: list[Document]) -> list[Document]:
    """Split Documents into overlapping chunks (the same for files and websites)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
    return [c for c in splitter.split_documents(docs) if c.page_content.strip()]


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
    return split_documents(docs)


def load_and_split_pdf(pdf_path: Path = DEFAULT_PDF) -> list[Document]:
    """Read the PDF and split it into overlapping chunks."""
    return load_and_split_file(pdf_path)


def website_file_name(site: str) -> str:
    """File name for a website's saved pages: 'help.example.com/docs' -> 'help.example.com_docs.json'."""
    return re.sub(r"[^A-Za-z0-9.-]+", "_", site).strip("_") + ".json"


WEBSITE_CHUNKING = "titled-lead"  # change this to re-embed every saved website on the next sync
LEAD_CHARS = 500  # opening of a long page repeated at the top of its later chunks


def page_lead(text: str, limit: int = LEAD_CHARS) -> str:
    """The page's opening lines, up to `limit` characters (whole lines; at least one)."""
    lead: list[str] = []
    for line in text.splitlines():
        if lead and len(" ".join(lead + [line])) > limit:
            break
        lead.append(line.strip())
    return " ".join(part for part in lead if part)[: limit * 2]


def load_website_chunks(path: Path) -> list[Document]:
    """Chunks of a website saved by add_website(). metadata: source = the site's name,
    kind = 'website', url and title of the page.
    Every chunk starts with its page's title: a page split into several chunks would
    otherwise have the question (e.g. "How do I return an item?") in no chunk but the
    first, and that one alone might hold no answer. Later chunks of a long page also repeat
    the page's opening lines (page_lead), which hold what the rest refers to: a table's column
    headings ("Delivery Time, Shipping costs - order value over 200€") or the topic. Without
    them a chunk like "Spain / 3 - 5 working days / 12.99 € / 9.99 €" can't be read alone."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    chunks: list[Document] = []
    for page in saved["pages"]:
        title = (page.get("title") or "").strip()
        text = page["text"].strip()
        if title and text.startswith(title):  # pages saved with the title already in front
            text = text[len(title):].lstrip()
        meta = {"source": saved["site"], "kind": "website", "url": page["url"], "title": title}
        lead = page_lead(text)
        for number, chunk in enumerate(split_documents([Document(page_content=text, metadata=meta)])):
            body = chunk.page_content
            if number > 0 and lead and not body.startswith(lead[:50]):
                body = f"{lead} [...]\n\n{body}"
            chunk.page_content = f"{title}\n\n{body}" if title else body
            chunks.append(chunk)
    return chunks


# --- The knowledge base ---


class ChromaFAQKnowledgeBase:
    """Embeds the FAQ PDF, added files and websites, and stores/searches them in Chroma,
    with the models of the active mode (local or online)."""

    def __init__(
        self,
        persist_directory: Path | str = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        mode: Mode | None = None,
        rerank: bool = True,
        fetch_k: int = DEFAULT_FETCH_K,
        files_directory: Path | str = DEFAULT_FILES_DIR,
        settings_file: Path | str = SETTINGS_FILE,
    ):
        """mode=None follows the saved setting (and later changes to it); a fixed mode ignores it."""
        self.base_collection = collection_name
        self.files_directory = Path(files_directory)
        self.persist_directory = str(persist_directory)
        self.settings_file = Path(settings_file)
        self.follow_setting = mode is None
        self.use_reranker = rerank
        self.fetch_k = fetch_k
        # Written after every change, so other processes (the chat app while the admin app
        # adds files or switches modes) know to reload: Chroma keeps its index in memory.
        self._version_file = Path(self.persist_directory) / ".kb_version"
        self._configure(mode or read_mode(self.settings_file))

    def _configure(self, mode: Mode) -> None:
        """Use the embedding model, re-ranker and collection of this mode."""
        settings = MODES[mode]
        self.mode = mode
        self.embedding_model = settings["embedding_model"]
        self.min_rerank_score: float | None = settings.get("min_rerank_score")
        self.collection_name = self.base_collection + settings["collection_suffix"]
        if mode == "online":
            self.embeddings: Embeddings = OpenRouterEmbeddings(self.embedding_model)
            self.reranker = LLMReranker(settings["rerank_model"]) if self.use_reranker else None
        else:
            self.embeddings = LazyEmbeddings(self.embedding_model)  # loads on first embed
            self.reranker = Qwen3Reranker(settings["rerank_model"]) if self.use_reranker else None
        self._open_store()

    def set_mode(self, mode: Mode) -> int:
        """Switch to a mode: bring its collection up to date (embedding only what it lacks),
        then save the setting so the chat app switches too. Returns the chunks embedded."""
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}.")
        previous = self.mode
        self._configure(mode)
        try:
            added = self.sync()
        except Exception:
            self._configure(previous)  # stay on the working mode if the new one fails
            raise
        save_mode(mode, self.settings_file)
        self._mark_changed()
        return added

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
        self._version_file.write_text(str(time.time_ns()))
        self._loaded_version = self._current_version()

    def _reload_if_changed(self, follow_mode: bool = True) -> None:
        """Follow a mode switch (unless follow_mode=False: set_mode is switching right now),
        and reopen the collection if another process changed it."""
        if follow_mode and self.follow_setting and (mode := read_mode(self.settings_file)) != self.mode:
            self._configure(mode)
        elif self._current_version() != self._loaded_version:
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient.clear_system_cache()  # drop the stale in-memory index
            self._open_store()

    def is_empty(self) -> bool:
        """True if no vectors are stored yet (no model needed for this check)."""
        return not self.store.get(limit=1)["ids"]

    def built_with(self) -> str | None:
        """The embedding model the stored vectors were made with (None for older collections)."""
        return (self.store._collection.metadata or {}).get("embedding_model")

    # --- Sources on disk and syncing them into the collection ---

    def added_files(self) -> list[Path]:
        """Files added with add_file(), kept in files_directory."""
        if not self.files_directory.is_dir():
            return []
        return sorted(p for p in self.files_directory.iterdir() if p.suffix.lower() in SUPPORTED_TYPES)

    @property
    def websites_directory(self) -> Path:
        return self.files_directory / "websites"

    def _website_files(self) -> list[Path]:
        if not self.websites_directory.is_dir():
            return []
        return sorted(self.websites_directory.glob("*.json"))

    def _disk_sources(self, pdf_path: Path = DEFAULT_PDF) -> dict[str, tuple[Path, str]]:
        """Every source that should be in the collection: {name: (path, 'file' or 'website')}."""
        sources = {}
        if pdf_path != DEFAULT_PDF or self.builtin_faq_enabled():
            sources[pdf_path.name] = (pdf_path, "file")
        for path in self.added_files():
            sources[path.name] = (path, "file")
        for path in self._website_files():
            site = json.loads(path.read_text(encoding="utf-8"))["site"]
            sources[site] = (path, "website")
        return sources

    @staticmethod
    def _version_of(path: Path, kind: str = "file") -> str:
        """The file's modification time; websites also carry the chunking format, so a
        change to how pages are chunked re-embeds them on the next sync."""
        version = str(path.stat().st_mtime_ns)
        return f"{version}-{WEBSITE_CHUNKING}" if kind == "website" else version

    def _embed_source(self, name: str, path: Path, kind: str) -> int:
        """(Re-)embed one source: replaces its chunks in the collection."""
        chunks = load_website_chunks(path) if kind == "website" else load_and_split_file(path)
        version = self._version_of(path, kind)
        for chunk in chunks:
            chunk.metadata["source_version"] = version
        self._delete_source(name)
        if chunks:
            self.store.add_documents(chunks)
        return len(chunks)

    def _stored_versions(self) -> dict[str, str | None]:
        """{source name: source_version} of what's in the collection (None for older chunks)."""
        versions: dict[str, str | None] = {}
        for meta in self.store.get(include=["metadatas"])["metadatas"]:
            meta = meta or {}
            versions.setdefault(self._source_name(meta), meta.get("source_version"))
        return versions

    @staticmethod
    def _source_name(meta: dict) -> str:
        """A chunk's source name: the website's name, or the file name (older chunks stored
        the file's full path)."""
        source = str(meta.get("source", ""))
        return source if meta.get("kind") == "website" else Path(source).name

    def sync(self, pdf_path: Path = DEFAULT_PDF) -> int:
        """Bring the active collection up to date with the sources on disk: embed missing or
        changed sources, drop removed ones. Returns the chunks embedded."""
        self._reload_if_changed(follow_mode=False)  # sync the collection of the mode in use
        if not self.is_empty() and self.built_with() != self.embedding_model:
            self.store.reset_collection()  # made with another model: vectors can't be mixed
        wanted = self._disk_sources(pdf_path)
        stored = self._stored_versions()
        added = 0
        for name, (path, kind) in wanted.items():
            version = stored.get(name, "missing")
            # A stored version of None comes from before versions were recorded: keep it.
            if version == "missing" or (version is not None and version != self._version_of(path, kind)):
                added += self._embed_source(name, path, kind)
        for name in stored.keys() - wanted.keys():
            self._delete_source(name)
        if added or stored.keys() - wanted.keys():
            self._mark_changed()
        return added

    def ensure_built(self, pdf_path: Path = DEFAULT_PDF) -> int:
        """Embed whatever the active collection is missing. Returns the chunks embedded now."""
        return self.sync(pdf_path)

    def build(self, pdf_path: Path = DEFAULT_PDF) -> int:
        """Clear the active collection and embed every source again. Returns the chunk count."""
        self.store.reset_collection()
        return self.sync(pdf_path)

    # --- Adding and removing files and websites (used by the admin app) ---

    def sources(self) -> dict[str, int]:
        """Chunk count per file name (or website name) in the collection."""
        self._reload_if_changed()
        counts: dict[str, int] = {}
        for meta in self.store.get(include=["metadatas"])["metadatas"]:
            name = self._source_name(meta or {}) or "unknown"
            counts[name] = counts.get(name, 0) + 1
        return counts

    def _delete_source(self, name: str) -> int:
        """Delete every chunk of one source (including older chunks stored with a full path)."""
        stored = self.store.get(include=["metadatas"])
        ids = [i for i, meta in zip(stored["ids"], stored["metadatas"]) if self._source_name(meta or {}) == name]
        if ids:
            self.store.delete(ids=ids)
        return len(ids)

    def builtin_faq_enabled(self) -> bool:
        return builtin_faq_enabled(self.settings_file)

    def remove_builtin_faq(self) -> int:
        """Take the built-in sample FAQ PDF out of the knowledge base (both modes; the
        other mode's collection drops it on its next sync). The PDF file is kept, so
        restore_builtin_faq() can bring it back. Returns the chunks removed."""
        save_setting("builtin_faq", False, self.settings_file)
        self._reload_if_changed()
        removed = self._delete_source(DEFAULT_PDF.name)
        self._mark_changed()
        return removed

    def restore_builtin_faq(self) -> int:
        """Put the built-in sample FAQ PDF back. Returns the chunks embedded."""
        save_setting("builtin_faq", True, self.settings_file)
        self._reload_if_changed()
        count = self._embed_source(DEFAULT_PDF.name, DEFAULT_PDF, "file")
        self._mark_changed()
        return count

    def add_file(self, filename: str, data: bytes) -> int:
        """Save a PDF/TXT/MD file and append its chunks to the active collection (the other
        mode's collection catches up when it is switched to). A file with the same name
        replaces the earlier one. Returns the chunks added."""
        name = Path(filename).name  # no directories from the uploaded name
        if Path(name).suffix.lower() not in SUPPORTED_TYPES:
            raise ValueError(f"Unsupported file type; use one of {', '.join(SUPPORTED_TYPES)}.")
        if name == DEFAULT_PDF.name:
            raise ValueError(f"{name} is the built-in FAQ; rename the file to add it.")
        self.files_directory.mkdir(parents=True, exist_ok=True)
        path = self.files_directory / name
        path.write_bytes(data)
        try:
            if not load_and_split_file(path):
                raise ValueError(f"No text found in {name} (a scanned PDF needs OCR first).")
            self._reload_if_changed()
            count = self._embed_source(name, path, "file")
        except Exception:
            path.unlink(missing_ok=True)
            self._delete_source(name)
            raise
        self._mark_changed()
        return count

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

    def websites(self) -> dict[str, dict]:
        """Added websites: {site name: {"start_url", "pages"}}."""
        sites = {}
        for path in self._website_files():
            saved = json.loads(path.read_text(encoding="utf-8"))
            sites[saved["site"]] = {"start_url": saved["start_url"], "pages": len(saved["pages"])}
        return sites

    def add_website(self, site: str, start_url: str, pages: list[Document]) -> int:
        """Save a website's pages (Documents with metadata url/title) and append their chunks.
        Adding the same site again replaces it. Returns the chunks added."""
        saved = {
            "site": site,
            "start_url": start_url,
            "pages": [
                {"url": d.metadata["url"], "title": d.metadata.get("title", ""), "text": d.page_content}
                for d in pages
                if d.page_content.strip()
            ],
        }
        if not saved["pages"]:
            raise ValueError(f"No text found on {site}.")
        self.websites_directory.mkdir(parents=True, exist_ok=True)
        path = self.websites_directory / website_file_name(site)
        path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        self._reload_if_changed()
        try:
            count = self._embed_source(site, path, "website")
        except Exception:
            path.unlink(missing_ok=True)
            self._delete_source(site)
            raise
        self._mark_changed()
        return count

    def remove_website(self, site: str) -> int:
        """Delete an added website's chunks and saved pages. Returns the chunks removed."""
        path = self.websites_directory / website_file_name(site)
        if not path.exists():
            raise ValueError(f"{site} is not an added website.")
        self._reload_if_changed()
        removed = self._delete_source(site)
        path.unlink()
        self._mark_changed()
        return removed

    # --- Search ---

    def search(self, query: str, k: int = 4, rerank: bool = True) -> list[Document]:
        """Return up to k chunks that answer the query, best first.

        Two stages: the vector search finds fetch_k candidates, then the active mode's
        re-ranker scores them and the top k are returned, each with metadata["rerank_score"]
        (0-1). Chunks scoring below the mode's min_rerank_score are left out, so fewer than k
        (or none, when nothing answers the query) may come back. If re-ranking failed, the
        vector search order is used, without a cut-off. rerank=False (or no reranker) is plain
        vector search.
        """
        self._reload_if_changed()  # follow mode switches and files added elsewhere
        if not (rerank and self.reranker):
            return self.store.similarity_search(query, k=k)
        fetch_k = max(self.fetch_k, MODES[self.mode].get("min_fetch_k", 0), k)
        candidates = self.store.similarity_search(query, k=fetch_k)
        ranked = self.reranker.rerank(query, candidates)
        if ranked and ranked[0][1] is None:  # re-ranking failed: no scores to cut on
            return [doc for doc, _ in ranked[:k]]
        results = []
        for doc, score in ranked[:k]:
            if self.min_rerank_score is not None and score < self.min_rerank_score:
                break  # sorted best first: the rest score lower
            doc.metadata["rerank_score"] = round(score, 4)
            results.append(doc)
        return results


def main() -> None:
    kb = ChromaFAQKnowledgeBase()
    print(f"Mode: {kb.mode} ({kb.embedding_model}), collection '{kb.collection_name}'")
    count = kb.build() if "--rebuild" in sys.argv else kb.sync()
    print(f"Embedded {count} chunks." if count else "Collection already up to date (use --rebuild to re-embed).")

    query = sys.argv[sys.argv.index("--query") + 1] if "--query" in sys.argv else "How do I reset my device?"
    print(f"\nTest search: {query!r}")
    for doc in kb.search(query, k=2):
        print(f"\n--- {doc.metadata.get('source')} page {doc.metadata.get('page', '?')} ---\n{doc.page_content[:300]}")


if __name__ == "__main__":
    main()
