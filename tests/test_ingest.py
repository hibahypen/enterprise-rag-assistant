import json
from pathlib import Path

import pytest

from src.rag.config import Settings
from src.rag.ingest import (
    IndexMismatchError,
    IndexNotFoundError,
    build_index,
    embed_in_batches,
    load_chunks,
    load_documents,
    load_index,
    run_ingestion,
    split_documents,
)

MODEL = "nomic-embed-text"


def test_load_documents_pages_and_metadata(raw_dir: Path):
    docs = load_documents(raw_dir)
    meta = sorted((d.metadata["source"], d.metadata["page"]) for d in docs)
    # Empty and unsupported files are skipped; PDF pages are 1-based.
    assert meta == [("faq.txt", 1), ("notes.md", 1), ("policy.pdf", 1), ("policy.pdf", 2)]
    pdf_page2 = next(d for d in docs if d.metadata == {"source": "policy.pdf", "page": 2})
    assert "Multi-factor authentication" in pdf_page2.page_content


def test_load_documents_max_pages(raw_dir: Path):
    assert len(load_documents(raw_dir, max_pages=2)) == 2


def test_load_documents_missing_dir(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")


def test_split_keeps_metadata_and_ids_are_unique(raw_dir: Path):
    chunks = split_documents(load_documents(raw_dir), chunk_size=30, chunk_overlap=5)
    assert len(chunks) > 4
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert {"source", "page", "chunk_id", "start_index"} <= c.metadata.keys()
        assert len(c.page_content) <= 30
    assert split_documents(load_documents(raw_dir), 30, 5) == chunks  # deterministic


def test_embed_in_batches_respects_batch_size(fake_embeddings):
    vectors = embed_in_batches([f"t{i}" for i in range(7)], fake_embeddings, batch_size=3)
    assert len(vectors) == 7
    assert fake_embeddings.batches == [3, 3, 1]


def test_build_index_rejects_empty(fake_embeddings):
    with pytest.raises(ValueError):
        build_index([], fake_embeddings, batch_size=4)


def test_run_ingestion_save_and_reload(raw_dir: Path, tmp_path: Path, fake_embeddings):
    settings = Settings(data_raw_dir=raw_dir, chunk_size=200, chunk_overlap=20, embed_batch_size=2)
    index_dir = tmp_path / "index"
    stats = run_ingestion(settings, embeddings=fake_embeddings, index_dir=index_dir)

    assert stats["pages"] == 4
    assert stats["chunks"] == 4
    assert stats["sources"] == ["faq.txt", "notes.md", "policy.pdf"]
    assert fake_embeddings.batches == [2, 2]
    for name in ["index.faiss", "index.pkl", "chunks.jsonl", "manifest.json"]:
        assert (index_dir / name).is_file()

    store = load_index(index_dir, fake_embeddings, MODEL)
    assert store.index.ntotal == 4
    # Same text embeds to the same vector, so an exact query returns its own chunk.
    text = "Incidents are reported within 24 hours."
    hit = store.similarity_search(text, k=1)[0]
    assert hit.metadata["source"] == "faq.txt"
    assert hit.metadata["page"] == 1

    chunks = load_chunks(index_dir)
    assert {c.metadata["chunk_id"] for c in chunks} == set(store.index_to_docstore_id.values())
    manifest = json.loads((index_dir / "manifest.json").read_text("utf-8"))
    assert manifest["embeddings_model"] == MODEL


def test_load_index_missing_gives_clear_error(tmp_path: Path, fake_embeddings):
    with pytest.raises(IndexNotFoundError, match="python -m src.rag.ingest"):
        load_index(tmp_path / "missing", fake_embeddings, MODEL)
    with pytest.raises(IndexNotFoundError):
        load_chunks(tmp_path / "missing")


def test_load_index_model_mismatch(raw_dir: Path, tmp_path: Path, fake_embeddings):
    settings = Settings(data_raw_dir=raw_dir)
    run_ingestion(settings, embeddings=fake_embeddings, index_dir=tmp_path / "idx")
    with pytest.raises(IndexMismatchError):
        load_index(tmp_path / "idx", fake_embeddings, "other-model")


def test_load_documents_skips_sources_file(raw_dir: Path):
    (raw_dir / "SOURCES.md").write_text("# Corpus sources\n\nLicence notes.\n", "utf-8")
    assert "SOURCES.md" not in {d.metadata["source"] for d in load_documents(raw_dir)}
