import logging

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.api.warmup import warm_up
from src.rag.config import Settings
from src.rag.ingest import run_ingestion
from src.rag.pipeline import RAGPipeline


class FakeModel:
    """Stands in for ChatOllama / OllamaEmbeddings; records how it was built and used."""

    def __init__(self, calls: list, fail: Exception | None = None, **kwargs) -> None:
        self.calls, self.fail, self.kwargs = calls, fail, kwargs

    def _use(self, what: str) -> str:
        self.calls.append((what, self.kwargs))
        if self.fail:
            raise self.fail
        return "ok"

    def embed_query(self, text: str) -> str:
        return self._use("embed")

    def invoke(self, prompt: str) -> str:
        return self._use("llm")


def setup(raw_dir, tmp_path, fake_embeddings, **settings_kw):
    s = Settings(data_raw_dir=raw_dir, index_dir=tmp_path / "idx", **settings_kw)
    run_ingestion(s, embeddings=fake_embeddings)
    pipe = RAGPipeline(s, llm=FakeListChatModel(responses=["x"]), embeddings=fake_embeddings)
    return s, pipe


def test_warmup_loads_index_and_both_models(raw_dir, tmp_path, fake_embeddings, caplog):
    s, pipe = setup(raw_dir, tmp_path, fake_embeddings, warmup_timeout_s=7)
    calls: list = []
    with caplog.at_level(logging.INFO):
        result = warm_up(
            s,
            lambda: pipe,
            make_llm=lambda st, **kw: FakeModel(calls, **kw),
            make_embeddings=lambda st, **kw: FakeModel(calls, **kw),
        )
    assert result == "done"
    assert [what for what, _ in calls] == ["embed", "llm"]
    assert calls[0][1] == {"client_kwargs": {"timeout": 7}}
    assert calls[1][1] == {"num_predict": 1, "client_kwargs": {"timeout": 7}}
    assert set(pipe._retrievers) == {("dense", 4), ("bm25", 4), ("hybrid", 4)}
    assert "warm-up done in" in caplog.text and "index" in caplog.text


def test_warmup_never_raises_when_ollama_is_down(raw_dir, tmp_path, fake_embeddings, caplog):
    s, pipe = setup(raw_dir, tmp_path, fake_embeddings)
    calls: list = []

    def down(st, **kw):
        return FakeModel(calls, fail=ConnectionError("Failed to connect to Ollama"), **kw)

    with caplog.at_level(logging.WARNING):
        result = warm_up(s, lambda: pipe, make_llm=down, make_embeddings=down)
    assert result == "failed" and [what for what, _ in calls] == ["embed"]
    assert "warm-up failed" in caplog.text and "ConnectionError" in caplog.text


def test_warmup_skips_when_index_missing(tmp_path, fake_embeddings, caplog):
    s = Settings(index_dir=tmp_path / "none")
    pipe = RAGPipeline(s, llm=FakeListChatModel(responses=["x"]), embeddings=fake_embeddings)
    with caplog.at_level(logging.WARNING):
        assert warm_up(s, lambda: pipe) == "skipped"
    assert "index is not built" in caplog.text


def test_warmup_does_not_call_hosted_models(raw_dir, tmp_path, fake_embeddings, caplog):
    s, pipe = setup(raw_dir, tmp_path, fake_embeddings)
    hosted = Settings(
        data_raw_dir=s.data_raw_dir,
        index_dir=s.index_dir,
        llm_provider="openai",
        embeddings_provider="openai",
    )
    calls: list = []
    with caplog.at_level(logging.INFO):
        result = warm_up(
            hosted,
            lambda: pipe,
            make_llm=lambda st, **kw: FakeModel(calls, **kw),
            make_embeddings=lambda st, **kw: FakeModel(calls, **kw),
        )
    assert result == "done" and calls == []  # no paid calls at startup
    assert "not loaded (hosted provider): embeddings, llm" in caplog.text
