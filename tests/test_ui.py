import json
from pathlib import Path

import httpx
import pytest

from ui import client

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://api.test"

ANSWER = {
    "answer": "Fifteen characters [1].",
    "sources": [
        {"ref": 1, "file": "a.pdf", "page": 25, "chunk_id": "a.pdf:25:0"},
        {"ref": 2, "file": "a.pdf", "page": 25, "chunk_id": "a.pdf:25:1"},
        {"ref": 3, "file": "b.pdf", "page": 7, "chunk_id": "b.pdf:7:0"},
    ],
    "grounded": True,
    "latency_ms": {"retrieval": 2100.0, "generation": 4400.0},
    "mode": "hybrid",
}
HEALTH_OK = {
    "status": "ok",
    "index_ready": True,
    "ollama_reachable": True,
    "models": {"granite4.1:3b": True, "nomic-embed-text": True},
}


def mock_http(monkeypatch, handler) -> list[httpx.Request]:
    """Route every client.make_client() call to `handler`; return the requests seen."""
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def factory(timeout: float) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(record), timeout=timeout)

    monkeypatch.setattr(client, "make_client", factory)
    return seen


def test_api_base_url():
    assert client.api_base_url({}) == "http://127.0.0.1:8000"
    assert client.api_base_url({"UI_API_BASE_URL": " http://h:9/ "}) == "http://h:9"


def test_build_ask_payload():
    assert client.build_ask_payload("  Why?  ", "bm25", 3) == {
        "question": "Why?",
        "mode": "bm25",
        "k": 3,
    }


@pytest.mark.parametrize(
    ("question", "mode", "k", "message"),
    [
        ("   ", "hybrid", 4, "Type a question"),
        ("x" * 1001, "hybrid", 4, "too long"),
        ("ok", "sparse", 4, "Unknown mode"),
        ("ok", "hybrid", 0, "between 1 and 10"),
        ("ok", "hybrid", 11, "between 1 and 10"),
    ],
)
def test_build_ask_payload_rejects(question, mode, k, message):
    with pytest.raises(client.ApiError, match=message):
        client.build_ask_payload(question, mode, k)


def test_parse_answer_and_formatting():
    ans = client.parse_answer(ANSWER)
    assert ans.text == "Fifteen characters [1]." and ans.grounded and ans.mode == "hybrid"
    assert client.format_sources(ans.sources) == ["a.pdf p.25", "b.pdf p.7"]
    assert client.format_sources([]) == []
    assert client.format_latency(ans.latency_ms) == "6.5 s (retrieval 2.1 s, generation 4.4 s)"


@pytest.mark.parametrize("bad", [{}, {"answer": "x"}, [], {**ANSWER, "sources": [{"file": 1}]}])
def test_parse_answer_rejects_unexpected_shape(bad):
    with pytest.raises(client.ApiError, match="unexpected response"):
        client.parse_answer(bad)


def test_ask_posts_payload_and_parses(monkeypatch):
    seen = mock_http(monkeypatch, lambda r: httpx.Response(200, json=ANSWER))
    ans = client.ask(BASE, {"question": "q", "mode": "hybrid", "k": 4})
    assert ans.sources[0] == {"file": "a.pdf", "page": 25}
    assert seen[0].method == "POST" and str(seen[0].url) == f"{BASE}/ask"
    assert json.loads(seen[0].content) == {"question": "q", "mode": "hybrid", "k": 4}


def _raise(exc):
    def handler(request):
        raise exc

    return handler


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (
            lambda r: httpx.Response(503, json={"detail": "Index missing."}),
            "The service is unavailable: Index missing.",
        ),
        (
            lambda r: httpx.Response(422, json={"detail": [{"msg": "too long"}]}),
            "The request was rejected: too long.",
        ),
        (lambda r: httpx.Response(500, json={"detail": "Internal error."}), "HTTP 500"),
        (lambda r: httpx.Response(502, text="<html>proxy</html>"), "HTTP 502"),
        (lambda r: httpx.Response(200, text="not json"), "unexpected response"),
        (_raise(httpx.ConnectError("refused")), "not reachable at http://api.test"),
        (_raise(httpx.ReadTimeout("slow")), "within 180 s"),
    ],
)
def test_ask_errors_are_short_messages(monkeypatch, handler, expected):
    mock_http(monkeypatch, handler)
    with pytest.raises(client.ApiError) as info:
        client.ask(BASE, {"question": "q", "mode": "hybrid", "k": 4})
    assert expected in str(info.value)
    assert "Traceback" not in str(info.value)


def test_check_health(monkeypatch):
    mock_http(monkeypatch, lambda r: httpx.Response(200, json=HEALTH_OK))
    assert client.check_health(BASE) == client.Health(ok=True, message="API ready")

    degraded = HEALTH_OK | {
        "status": "degraded",
        "index_ready": False,
        "models": {"granite4.1:3b": False, "nomic-embed-text": True},
    }
    mock_http(monkeypatch, lambda r: httpx.Response(200, json=degraded))
    h = client.check_health(BASE)
    assert not h.ok and h.problems == ["index not built", "model granite4.1:3b not available"]
    assert h.message == "API degraded: index not built, model granite4.1:3b not available"

    mock_http(monkeypatch, _raise(httpx.ConnectError("refused")))
    assert client.check_health(BASE).message == "API not reachable at http://api.test"


# App-level tests: the real ui/app.py run by Streamlit's AppTest, HTTP mocked.


def api_handler(answer: dict):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json=HEALTH_OK)
        body = json.loads(request.content)
        return httpx.Response(200, json=answer | {"mode": body["mode"]})

    return handler


@pytest.fixture
def app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("UI_API_BASE_URL", raising=False)
    return AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=10)


def test_app_question_answer_and_clear(app, monkeypatch):
    ungrounded = ANSWER | {"answer": "<b>Within a day.</b>", "sources": [], "grounded": False}
    seen = mock_http(monkeypatch, api_handler(ungrounded))
    app.run()
    assert not app.exception
    assert app.success[0].value == "API ready (http://127.0.0.1:8000)"
    assert app.selectbox[0].value == "hybrid" and app.slider[0].value == 4
    assert (app.slider[0].min, app.slider[0].max) == (1, 10)

    app.chat_input[0].set_value("How fast?").run()
    texts = [t.value for t in app.text]
    assert texts[:3] == ["How fast?", "<b>Within a day.</b>", "Sources: none"]  # plain text
    assert [w.value for w in app.warning] == [client.NOT_VERIFIED]
    asks = [r for r in seen if r.url.path == "/ask"]
    assert json.loads(asks[0].content) == {"question": "How fast?", "mode": "hybrid", "k": 4}

    app.sidebar.button[0].click().run()  # Clear chat
    assert not app.text and not app.warning


def test_app_compare_runs_modes_one_after_another(app, monkeypatch):
    seen = mock_http(monkeypatch, api_handler(ANSWER))
    app.run()
    assert app.sidebar.button[1].disabled  # nothing to compare yet
    app.chat_input[0].set_value("Q?").run()
    app.sidebar.button[1].click().run()
    modes = [json.loads(r.content)["mode"] for r in seen if r.url.path == "/ask"]
    assert modes == ["hybrid", "dense", "bm25", "hybrid"]
    assert "3 times longer" in app.warning[0].value
    assert [c.value for c in app.caption if c.value.startswith("Comparison")] == [
        "Comparison: dense",
        "Comparison: bm25",
        "Comparison: hybrid",
    ]


def test_app_shows_api_down(app, monkeypatch):
    mock_http(monkeypatch, _raise(httpx.ConnectError("refused")))
    app.run()
    assert app.error[0].value == "API not reachable at http://127.0.0.1:8000"
    app.chat_input[0].set_value("Anything?").run()
    assert app.error[1].value == "The API is not reachable at http://127.0.0.1:8000. Is it running?"
    assert not app.exception
