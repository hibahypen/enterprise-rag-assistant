from pathlib import Path

import pytest
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.rag.config import Settings
from src.rag.ingest import IndexNotFoundError, run_ingestion
from src.rag.retrievers import (
    TopKRetriever,
    build_hybrid_retriever,
    get_retriever,
    tokenize,
)

TEXTS = {
    "access.txt": "Identity management and access control for users. Control PR.AA-01 applies.",
    "govern.txt": "Organizational context is understood. See GV.OC-01 for mission alignment.",
    "passwords.txt": "Passwords shall be at least fifteen characters long.",
    "mfa.txt": "Multi-factor authentication protects remote access to systems.",
    "risk.txt": "Risk tolerance is set by leadership and reviewed every year.",
    "incident.txt": "Incidents are reported to the security team within 24 hours.",
    "backup.txt": "Backups are tested quarterly and stored offline.",
    "training.txt": "Staff complete security awareness training each year.",
}


@pytest.fixture
def settings(tmp_path: Path, fake_embeddings) -> Settings:
    raw = tmp_path / "raw"
    raw.mkdir()
    for name, text in TEXTS.items():
        (raw / name).write_text(text, encoding="utf-8")
    s = Settings(data_raw_dir=raw, index_dir=tmp_path / "index", retriever_k=3)
    run_ingestion(s, embeddings=fake_embeddings)
    return s


class StaticRetriever(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.docs


def _doc(cid: str) -> Document:
    return Document(page_content=f"text {cid}", metadata={"chunk_id": cid, "source": cid})


def _ids(docs: list[Document]) -> list[str]:
    return [d.metadata["chunk_id"] for d in docs]


def test_tokenize_keeps_ids_and_parts():
    assert tokenize("See PR.AA-01, passwords.") == [
        "see",
        "pr.aa-01",
        "pr",
        "aa",
        "01",
        "passwords",
    ]


def test_bm25_finds_exact_keyword(settings, fake_embeddings):
    retriever = get_retriever("bm25", settings, embeddings=fake_embeddings)
    assert isinstance(retriever, BM25Retriever)
    top = retriever.invoke("pr.aa-01")[0]
    assert top.metadata["source"] == "access.txt"
    assert top.metadata["page"] == 1
    assert retriever.invoke("GV.OC-01")[0].metadata["source"] == "govern.txt"


def test_dense_mode_uses_faiss(settings, fake_embeddings):
    retriever = get_retriever("dense", settings, embeddings=fake_embeddings)
    # Fake embeddings are hash-based: the exact text maps to its own vector.
    assert retriever.invoke(TEXTS["mfa.txt"])[0].metadata["source"] == "mfa.txt"


def test_fusion_order_and_dedup_with_static_retrievers():
    dense = StaticRetriever(docs=[_doc("A"), _doc("B"), _doc("C")])
    bm25 = StaticRetriever(docs=[_doc("C"), _doc("D"), _doc("A")])
    hybrid = build_hybrid_retriever(dense, bm25, 0.5, 0.5, k=3)
    # A and C are in both lists (equal RRF, A first by appearance); B and D in one each.
    assert _ids(hybrid.invoke("q")) == ["A", "C", "B"]


def test_fusion_weights_change_order():
    dense = StaticRetriever(docs=[_doc("A"), _doc("B")])
    bm25 = StaticRetriever(docs=[_doc("C"), _doc("D")])
    # RRF score = weight / (rank + 60): with 0.2/0.8, BM25's rank-2 (0.8/62) beats dense's
    # rank-1 (0.2/61), so the heavier retriever fills the top-k.
    assert _ids(build_hybrid_retriever(dense, bm25, 0.2, 0.8, k=2).invoke("q")) == ["C", "D"]
    assert _ids(build_hybrid_retriever(dense, bm25, 0.8, 0.2, k=2).invoke("q")) == ["A", "B"]
    assert _ids(build_hybrid_retriever(dense, bm25, 0.5, 0.5, k=4).invoke("q")) == [
        "A",
        "C",
        "B",
        "D",
    ]


def test_hybrid_real_index_no_duplicates_and_k(settings, fake_embeddings):
    retriever = get_retriever("hybrid", settings, embeddings=fake_embeddings)
    assert isinstance(retriever, TopKRetriever)
    assert isinstance(retriever.retriever, EnsembleRetriever)
    # The exact text is top-1 for dense and contains the keyword for BM25.
    docs = retriever.invoke(TEXTS["access.txt"])
    ids = _ids(docs)
    assert len(ids) == 3
    assert len(set(ids)) == len(ids)
    assert docs[0].metadata["source"] == "access.txt"


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
@pytest.mark.parametrize("k", [1, 2, 5])
def test_k_is_respected(settings, fake_embeddings, mode, k):
    docs = get_retriever(mode, settings, embeddings=fake_embeddings, k=k).invoke("access control")
    assert len(docs) == k


def test_default_k_comes_from_settings(settings, fake_embeddings):
    for mode in ("dense", "bm25", "hybrid"):
        docs = get_retriever(mode, settings, embeddings=fake_embeddings).invoke("security")
        assert len(docs) == settings.retriever_k


def test_invalid_mode_raises_clear_error(settings):
    with pytest.raises(ValueError, match="Unknown retrieval mode 'sparse'.*dense, bm25, hybrid"):
        get_retriever("sparse", settings)


def test_missing_index_raises(tmp_path, fake_embeddings):
    s = Settings(index_dir=tmp_path / "none")
    with pytest.raises(IndexNotFoundError):
        get_retriever("bm25", s, embeddings=fake_embeddings)
