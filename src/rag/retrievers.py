"""Dense (FAISS), sparse (BM25) and hybrid (weighted RRF) retrievers over the same chunks."""

from __future__ import annotations

import re
from typing import Literal

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from src.rag.config import Settings, get_embeddings
from src.rag.ingest import load_chunks, load_index

Mode = Literal["dense", "bm25", "hybrid"]
MODES: tuple[str, ...] = ("dense", "bm25", "hybrid")
ID_KEY = "chunk_id"

# Words, numbers and dotted/hyphenated identifiers such as "pr.aa-01" or "800-63b".
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens for BM25; compound IDs also yield their parts ("gv.oc-01" -> gv, oc, 01)."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if "." in tok or "-" in tok:
            tokens.extend(re.split(r"[.\-]", tok))
    return tokens


class TopKRetriever(BaseRetriever):
    """Return only the first `k` documents of another retriever.

    EnsembleRetriever returns the whole fused union (up to one list per retriever),
    so the hybrid result is truncated here to honour RETRIEVER_K.
    """

    retriever: BaseRetriever
    k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        docs = self.retriever.invoke(query, config={"callbacks": run_manager.get_child()})
        return docs[: self.k]


def build_dense_retriever(store: FAISS, k: int) -> BaseRetriever:
    """FAISS similarity search returning the top `k` chunks."""
    return store.as_retriever(search_kwargs={"k": k})


def build_bm25_retriever(chunks: list[Document], k: int) -> BM25Retriever:
    """BM25 over the given chunks (the ones saved in chunks.jsonl)."""
    if not chunks:
        raise ValueError("BM25 needs at least one chunk")
    return BM25Retriever.from_documents(chunks, k=k, preprocess_func=tokenize)


def build_hybrid_retriever(
    dense: BaseRetriever, bm25: BaseRetriever, dense_weight: float, bm25_weight: float, k: int
) -> TopKRetriever:
    """Weighted reciprocal rank fusion of dense and BM25, deduplicated by chunk_id."""
    ensemble = EnsembleRetriever(
        retrievers=[dense, bm25], weights=[dense_weight, bm25_weight], id_key=ID_KEY
    )
    return TopKRetriever(retriever=ensemble, k=k)


def get_retriever(
    mode: str,
    settings: Settings,
    *,
    embeddings: Embeddings | None = None,
    k: int | None = None,
) -> BaseRetriever:
    """Return a retriever for `mode` ("dense", "bm25" or "hybrid") over the persisted index.

    Raises ValueError for an unknown mode, IndexNotFoundError if ingestion has not run.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown retrieval mode {mode!r}; expected one of {', '.join(MODES)}")
    k = k or settings.retriever_k
    if k <= 0:
        raise ValueError("k must be positive")

    bm25 = dense = None
    if mode in ("bm25", "hybrid"):
        bm25 = build_bm25_retriever(load_chunks(settings.index_dir), k)
    if mode in ("dense", "hybrid"):
        embeddings = embeddings or get_embeddings(settings)
        store = load_index(settings.index_dir, embeddings, settings.embeddings_model)
        dense = build_dense_retriever(store, k)

    if mode == "dense":
        return dense
    if mode == "bm25":
        return bm25
    return build_hybrid_retriever(dense, bm25, settings.dense_weight, settings.bm25_weight, k)
