import json
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.api.main import INDEX_MISSING, MODEL_DOWN, create_app
from src.api.schemas import MAX_QUESTION_CHARS
from src.rag.config import Settings
from src.rag.ingest import run_ingestion
from src.rag.pipeline import NOT_FOUND, RAGPipeline

MODELS = {"granite4.1:3b", "nomic-embed-text:latest"}


@pytest.fixture
def settings(raw_dir, tmp_path, fake_embeddings) -> Settings:
    s = Settings(data_raw_dir=raw_dir, index_dir=tmp_path / "idx", retriever_k=2)
    run_ingestion(s, embeddings=fake_embeddings)
    return s


def client(settings, responses=("Reported within 24 hours [1].",), fake_embeddings=None, **kw):
    def factory(s: Settings) -> RAGPipeline:
        llm = FakeListChatModel(responses=list(responses))
        return RAGPipeline(s, llm=llm, embeddings=fake_embeddings)

    app = create_app(
        settings, pipeline_factory=factory, list_models=kw.pop("models", lambda url: set(MODELS))
    )
    return TestClient(app, **kw)


def test_ask_returns_grounded_answer(settings, fake_embeddings):
    c = client(settings, fake_embeddings=fake_embeddings)
    r = c.post("/ask", json={"question": "When are incidents reported?", "mode": "bm25", "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert sorted(body) == ["answer", "grounded", "latency_ms", "mode", "sources"]
    assert body["grounded"] is True and body["mode"] == "bm25"
    assert body["answer"] == "Reported within 24 hours [1]."
    assert sorted(body["sources"][0]) == ["chunk_id", "file", "page", "ref"]
    assert set(body["latency_ms"]) == {"retrieval", "generation"}


def test_ask_defaults_to_hybrid(settings, fake_embeddings):
    c = client(settings, fake_embeddings=fake_embeddings)
    assert c.post("/ask", json={"question": "incidents"}).json()["mode"] == "hybrid"


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("Within a day.", "Within a day."),
        ("Within a day [9].", "Within a day."),
        (NOT_FOUND, NOT_FOUND),
    ],
)
def test_ask_ungrounded_answers_are_flagged(settings, fake_embeddings, reply, answer):
    c = client(settings, responses=[reply], fake_embeddings=fake_embeddings)
    body = c.post("/ask", json={"question": "incidents", "mode": "bm25"}).json()
    assert body["grounded"] is False and body["sources"] == [] and body["answer"] == answer


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * (MAX_QUESTION_CHARS + 1)},
        {"question": "ok", "mode": "sparse"},
        {"question": "ok", "k": 0},
        {"question": "ok", "k": 11},
    ],
)
def test_ask_rejects_invalid_input(settings, payload):
    assert client(settings).post("/ask", json=payload).status_code == 422


def test_ask_without_index_is_503_without_path(tmp_path):
    s = Settings(index_dir=tmp_path / "missing")
    r = client(s).post("/ask", json={"question": "anything"})
    assert r.status_code == 503 and r.json() == {"detail": INDEX_MISSING}
    assert str(tmp_path) not in r.text


class Broken:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def ask(self, *args, **kwargs):
        raise self.exc


def test_model_failure_is_503(settings):
    app = create_app(settings, pipeline_factory=lambda s: Broken(ConnectionError("refused")))
    r = TestClient(app).post("/ask", json={"question": "anything"})
    assert r.status_code == 503 and r.json() == {"detail": MODEL_DOWN}


def test_unexpected_error_is_500_without_trace_or_path(settings):
    secret = RuntimeError(r"boom in C:\Users\someone\secret.py")
    app = create_app(settings, pipeline_factory=lambda s: Broken(secret))
    r = TestClient(app, raise_server_exceptions=False).post("/ask", json={"question": "x"})
    assert r.status_code == 500 and r.json() == {"detail": "Internal error."}
    assert "secret" not in r.text and "Traceback" not in r.text


def test_health_ok(settings):
    r = client(settings).get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "index_ready": True,
        "ollama_reachable": True,
        "models": {"granite4.1:3b": True, "nomic-embed-text": True},
        "warmup": "disabled",
    }


def test_health_degraded_when_ollama_down_or_model_missing(settings, tmp_path):
    down = client(settings, models=lambda url: None).get("/health").json()
    assert down["status"] == "degraded" and down["ollama_reachable"] is False
    assert down["models"] == {"granite4.1:3b": False, "nomic-embed-text": False}

    partial = client(settings, models=lambda url: {"nomic-embed-text:latest"}).get("/health")
    assert partial.json()["models"] == {"granite4.1:3b": False, "nomic-embed-text": True}

    no_index = client(Settings(index_dir=tmp_path / "none")).get("/health").json()
    assert no_index["status"] == "degraded" and no_index["index_ready"] is False


def test_health_skips_ollama_for_other_providers(settings):
    s = Settings(index_dir=settings.index_dir, llm_provider="openai", embeddings_provider="openai")
    body = client(s, models=lambda url: pytest.fail("should not be called")).get("/health").json()
    assert body["ollama_reachable"] is None and body["models"] == {} and body["status"] == "ok"


def test_module_app_attribute_builds_an_app():
    from src.api import main

    assert main.app.title == "Enterprise RAG Assistant"


def sse_events(text: str) -> list[tuple[str, dict]]:
    """Parse a Server-Sent Events body into (event, data) pairs."""
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_ask_stream_sends_tokens_then_final(settings, fake_embeddings):
    c = client(settings, responses=["Within 24 hours [1][7]."], fake_embeddings=fake_embeddings)
    r = c.post("/ask/stream", json={"question": "When are incidents reported?", "mode": "bm25"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "retrieved" and kinds[-1] == "final" and set(kinds[1:-1]) == {"token"}
    assert events[0][1]["chunks"] == 2  # retriever_k=2 in the fixture
    assert "".join(d["text"] for e, d in events if e == "token") == "Within 24 hours [1][7]."
    final = events[-1][1]
    assert final["answer"] == "Within 24 hours [1]."  # validated on the complete text
    assert final["grounded"] is True and final["mode"] == "bm25"
    src = final["sources"][0]
    assert sorted(src) == ["chunk_id", "file", "page", "ref", "text"]
    assert "24 hours" in src["text"]
    assert set(final["latency_ms"]) == {"retrieval", "generation", "first_token"}


def test_ask_stream_ungrounded_and_ask_unchanged(settings, fake_embeddings):
    c = client(
        settings, responses=["No citation.", "No citation."], fake_embeddings=fake_embeddings
    )
    final = sse_events(c.post("/ask/stream", json={"question": "q", "mode": "bm25"}).text)[-1][1]
    assert final["grounded"] is False and final["sources"] == []
    body = c.post("/ask", json={"question": "q", "mode": "bm25"}).json()
    assert sorted(body) == ["answer", "grounded", "latency_ms", "mode", "sources"]
    assert set(body["latency_ms"]) == {"retrieval", "generation"}


def test_ask_stream_validation_and_missing_index(settings, tmp_path):
    assert client(settings).post("/ask/stream", json={"question": " "}).status_code == 422
    r = client(Settings(index_dir=tmp_path / "none")).post("/ask/stream", json={"question": "q"})
    assert r.status_code == 503 and r.json() == {"detail": INDEX_MISSING}


class StreamBroken:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def retriever(self, *args, **kwargs):
        return None

    def stream(self, *args, **kwargs):
        yield "token", "Partial "
        raise self.exc


@pytest.mark.parametrize(
    ("exc", "detail"),
    [
        (ConnectionError("refused"), MODEL_DOWN),
        (RuntimeError(r"C:\secret\x.py"), "Internal error."),
    ],
)
def test_ask_stream_failure_mid_stream_is_an_error_event(settings, exc, detail):
    app = create_app(settings, pipeline_factory=lambda s: StreamBroken(exc))
    r = TestClient(app).post("/ask/stream", json={"question": "q"})
    assert r.status_code == 200
    assert sse_events(r.text) == [("token", {"text": "Partial "}), ("error", {"detail": detail})]
    assert "secret" not in r.text


def test_startup_runs_warmup_in_background(settings, fake_embeddings):
    calls = []

    def fake_warmup(s, get_pipeline):
        calls.append(get_pipeline())
        return "done"

    def factory(s):
        return RAGPipeline(s, llm=FakeListChatModel(responses=["x"]), embeddings=fake_embeddings)

    app = create_app(
        settings, pipeline_factory=factory, list_models=lambda u: set(MODELS), warmup=fake_warmup
    )
    with TestClient(app) as c:
        for _ in range(50):
            if c.get("/health").json()["warmup"] == "done":
                break
            time.sleep(0.05)
        assert c.get("/health").json()["warmup"] == "done"
    assert len(calls) == 1 and isinstance(calls[0], RAGPipeline)


def test_warmup_can_be_disabled(settings):
    off = Settings(index_dir=settings.index_dir, warmup=False)
    app = create_app(off, list_models=lambda u: set(MODELS), warmup=lambda s, g: pytest.fail("ran"))
    with TestClient(app) as c:
        assert c.get("/health").json()["warmup"] == "disabled"
