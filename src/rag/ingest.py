"""Load documents, split them into chunks, embed in batches and persist a FAISS index.

Outputs in the index directory:
- FAISS files (index.faiss, index.pkl) for dense retrieval
- chunks.jsonl, the same chunks as plain JSON, used to rebuild BM25
- manifest.json, the settings the index was built with
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.config import Settings, get_embeddings, load_settings

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}
# Corpus metadata kept next to the documents, not content to answer from.
EXCLUDED_FILES = {"sources.md"}
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"


class IndexNotFoundError(FileNotFoundError):
    """Raised when the persisted index is missing or incomplete."""


class IndexMismatchError(ValueError):
    """Raised when the index was built with a different embedding model."""


def load_documents(raw_dir: Path, max_pages: int | None = None) -> list[Document]:
    """Load PDF, Markdown and text files as one Document per page.

    Metadata: `source` (file name) and `page` (1-based; text files count as page 1).
    Empty pages and EXCLUDED_FILES (e.g. SOURCES.md) are skipped. `max_pages` caps the
    total, for quick trial runs.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")
    files = sorted(
        p
        for p in raw_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_SUFFIXES and p.name.lower() not in EXCLUDED_FILES
    )
    docs: list[Document] = []
    for path in files:
        if path.suffix.lower() == ".pdf":
            # PyPDFLoader's "page" metadata is 0-based; citations use 1-based pages.
            pages = [
                (d.page_content, d.metadata["page"] + 1)
                for d in PyPDFLoader(str(path), mode="page").lazy_load()
            ]
        else:
            pages = [(d.page_content, 1) for d in TextLoader(str(path), encoding="utf-8").load()]
        for text, page in pages:
            if not text.strip():
                continue
            docs.append(Document(page_content=text, metadata={"source": path.name, "page": page}))
            if max_pages is not None and len(docs) >= max_pages:
                return docs
    return docs


def split_documents(
    docs: Iterable[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Split pages into chunks and give each a stable `chunk_id` (source:page:index)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    chunks: list[Document] = []
    for doc in docs:
        for i, chunk in enumerate(splitter.split_documents([doc])):
            chunk.metadata["chunk_id"] = f"{doc.metadata['source']}:{doc.metadata['page']}:{i}"
            chunks.append(chunk)
    return chunks


def embed_in_batches(
    texts: list[str], embeddings: Embeddings, batch_size: int
) -> list[list[float]]:
    """Embed texts in small batches to keep memory use low; logs progress."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embeddings.embed_documents(texts[start : start + batch_size]))
        logger.info("embedded %d/%d chunks", len(vectors), len(texts))
    return vectors


def build_index(chunks: list[Document], embeddings: Embeddings, batch_size: int) -> FAISS:
    """Build an in-memory FAISS index from chunks."""
    if not chunks:
        raise ValueError("No chunks to index: check that the raw data directory has documents")
    texts = [c.page_content for c in chunks]
    vectors = embed_in_batches(texts, embeddings, batch_size)
    return FAISS.from_embeddings(
        list(zip(texts, vectors, strict=True)),
        embedding=embeddings,
        metadatas=[c.metadata for c in chunks],
        ids=[c.metadata["chunk_id"] for c in chunks],
    )


def save_index(store: FAISS, chunks: list[Document], index_dir: Path, manifest: dict) -> None:
    """Persist the FAISS index, chunks.jsonl and manifest.json."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(index_dir))
    with (index_dir / CHUNKS_FILE).open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"text": c.page_content, "metadata": c.metadata}) + "\n")
    (index_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _require_index_files(index_dir: Path) -> None:
    required = ["index.faiss", "index.pkl", CHUNKS_FILE, MANIFEST_FILE]
    missing = [name for name in required if not (index_dir / name).is_file()]
    if missing:
        raise IndexNotFoundError(
            f"Index not found or incomplete in {index_dir} (missing: {', '.join(missing)}). "
            "Run `python -m src.rag.ingest` first."
        )


def index_ready(index_dir: Path) -> bool:
    """True if all index files exist (does not load them)."""
    try:
        _require_index_files(Path(index_dir))
    except IndexNotFoundError:
        return False
    return True


def load_index(index_dir: Path, embeddings: Embeddings, embeddings_model: str) -> FAISS:
    """Load the FAISS index, checking it was built with `embeddings_model`."""
    index_dir = Path(index_dir)
    _require_index_files(index_dir)
    manifest = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest.get("embeddings_model") != embeddings_model:
        raise IndexMismatchError(
            f"Index was built with embeddings {manifest.get('embeddings_model')!r}, "
            f"but EMBEDDINGS_MODEL is {embeddings_model!r}. Re-run ingestion."
        )
    # The docstore is pickled; this is safe only because we build the index ourselves
    # (src.rag.ingest) and never load indexes from untrusted sources.
    return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)


def load_chunks(index_dir: Path) -> list[Document]:
    """Load the chunks written by `save_index` (used to rebuild BM25)."""
    index_dir = Path(index_dir)
    _require_index_files(index_dir)
    with (index_dir / CHUNKS_FILE).open(encoding="utf-8") as f:
        return [
            Document(id=r["metadata"]["chunk_id"], page_content=r["text"], metadata=r["metadata"])
            for r in map(json.loads, f)
        ]


def run_ingestion(
    settings: Settings,
    embeddings: Embeddings | None = None,
    max_pages: int | None = None,
    index_dir: Path | None = None,
) -> dict:
    """Load, split, embed and save. Returns statistics about the run."""
    index_dir = Path(index_dir or settings.index_dir)
    embeddings = embeddings or get_embeddings(settings)
    t0 = time.perf_counter()
    pages = load_documents(settings.data_raw_dir, max_pages=max_pages)
    chunks = split_documents(pages, settings.chunk_size, settings.chunk_overlap)
    t1 = time.perf_counter()
    store = build_index(chunks, embeddings, settings.embed_batch_size)
    t2 = time.perf_counter()
    manifest = {
        "embeddings_provider": settings.embeddings_provider,
        "embeddings_model": settings.embeddings_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "sources": sorted({p.metadata["source"] for p in pages}),
        "pages": len(pages),
        "chunks": len(chunks),
    }
    save_index(store, chunks, index_dir, manifest)
    return {
        **manifest,
        "index_dir": str(index_dir),
        "load_split_seconds": round(t1 - t0, 2),
        "embed_seconds": round(t2 - t1, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the FAISS index from data/raw.")
    parser.add_argument("--max-pages", type=int, default=None, help="only ingest N pages (trial)")
    parser.add_argument("--index-dir", type=Path, default=None, help="override INDEX_DIR")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stats = run_ingestion(load_settings(), max_pages=args.max_pages, index_dir=args.index_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
