import json
from pathlib import Path

import httpx
import pytest

from ui import client

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://api.test"
PASSAGE = "Verifiers SHALL require passwords to be a minimum of 15 characters <b>long</b>."

FINAL = {
    "answer": "Fifteen characters [1].",
    "sources": [
        {"ref": 1, "file": "a.pdf", "page": 25, "chunk_id": "a.pdf:25:0", "text": PASSAGE},
        {"ref": 1, "file": "a.pdf", "page": 25, "chunk_id": "a.pdf:25:0", "text": PASSAGE},
        {"ref": 3, "file": "b.pdf", "page": 7, "chunk_id": "b.pdf:7:0", "text": "Other."},
    ],
    "grounded": True,
    "latency_ms": {"retrieval": 2100.0, "generation": 4400.0, "first_token": 3000.0},
    "mode": "hybrid",
}
HEALTH_OK = {
    "status": "ok",
    "index_ready": True,
    "ollama_reachable": True,
    "models": {"granite4.1:3b": True, "nomic-embed-text": True},
    "warmup": "done",
}


def sse(*events: tuple[str, dict]) -> str:
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events)


def stream_body(final: dict, tokens=("Fifteen ", "characters [1].")) -> str:
    return sse(
        ("retrieved", {"chunks": 4, "retrieval_ms": 2100.0}),
        *(("token", {"text": t}) for t in tokens),
        ("final", final),
    )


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


def _raise(exc):
    def handler(request):
        raise exc

    return handler


# Helpers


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


def test_parse_final_and_formatting():
    final = client.parse_final(FINAL)
    assert final.grounded and final.mode == "hybrid" and final.sources[0].text == PASSAGE
    assert client.source_cards(final.sources) == [
        ("a.pdf, page 25", PASSAGE),
        ("b.pdf, page 7", "Other."),
    ]
    assert client.format_sources(final.sources) == ["a.pdf p.25", "b.pdf p.7"]
    assert client.format_latency(final.latency_ms) == "6.5 s (first token 3.0 s)"
    assert client.format_latency({"retrieval": 500.0, "generation": 0.0}) == "0.5 s"


@pytest.mark.parametrize("bad", [{}, {"answer": "x"}, [], FINAL | {"sources": [{"file": 1}]}])
def test_parse_final_rejects_unexpected_shape(bad):
    with pytest.raises(client.ApiError, match="unexpected response"):
        client.parse_final(bad)


@pytest.mark.parametrize(
    ("answer", "grounded", "expected"),
    [
        ("Fifteen [1].", True, client.GROUNDED),
        ("Fifteen.", False, client.NOT_VERIFIED),
        ("This cannot be determined from the documents.", False, client.NOT_FOUND),
    ],
)
def test_answer_status(answer, grounded, expected):
    final = client.parse_final(FINAL | {"answer": answer, "grounded": grounded})
    assert client.answer_status(final) == expected


def test_parse_sse_handles_blank_lines_and_missing_trailer():
    lines = ["event: token", 'data: {"text": "a"}', "", "", "event: final", "data: {}"]
    assert list(client.parse_sse(iter(lines))) == [("token", {"text": "a"}), ("final", {})]


def test_stream_ask_yields_events_and_posts_payload(monkeypatch):
    seen = mock_http(monkeypatch, lambda r: httpx.Response(200, text=stream_body(FINAL)))
    events = list(client.stream_ask(BASE, {"question": "q", "mode": "hybrid", "k": 4}))
    assert [e for e, _ in events] == ["retrieved", "token", "token", "final"]
    assert events[-1][1].answer == "Fifteen characters [1]."
    assert str(seen[0].url) == f"{BASE}/ask/stream"
    assert json.loads(seen[0].content) == {"question": "q", "mode": "hybrid", "k": 4}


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
        (
            lambda r: httpx.Response(200, text=sse(("error", {"detail": "Model down."}))),
            "The answer failed: Model down.",
        ),
        (
            lambda r: httpx.Response(200, text=sse(("token", {"text": "a"}))),
            "ended early",
        ),
        (lambda r: httpx.Response(200, text="event: final\ndata: {oops\n\n"), "unexpected"),
        (_raise(httpx.ConnectError("refused")), "not reachable at http://api.test"),
        (_raise(httpx.ReadTimeout("slow")), "within 180 s"),
    ],
)
def test_stream_ask_errors_are_short_messages(monkeypatch, handler, expected):
    mock_http(monkeypatch, handler)
    with pytest.raises(client.ApiError) as info:
        list(client.stream_ask(BASE, {"question": "q", "mode": "hybrid", "k": 4}))
    assert expected in str(info.value) and "Traceback" not in str(info.value)


def test_check_health(monkeypatch):
    mock_http(monkeypatch, lambda r: httpx.Response(200, json=HEALTH_OK))
    assert client.check_health(BASE) == client.Health(ok=True, message="API ready")

    mock_http(monkeypatch, lambda r: httpx.Response(200, json=HEALTH_OK | {"warmup": "running"}))
    h = client.check_health(BASE)
    assert h.ok and h.warming_up and h.message == "API ready, loading models"

    degraded = HEALTH_OK | {
        "status": "degraded",
        "index_ready": False,
        "models": {"granite4.1:3b": False, "nomic-embed-text": True},
    }
    mock_http(monkeypatch, lambda r: httpx.Response(200, json=degraded))
    h = client.check_health(BASE)
    assert not h.ok and h.message == (
        "API degraded: index not built, model granite4.1:3b not available"
    )

    mock_http(monkeypatch, _raise(httpx.ConnectError("refused")))
    assert client.check_health(BASE).message == "API not reachable at http://api.test"


# App-level tests: the real ui/app.py run by Streamlit's AppTest, HTTP mocked.


def api_handler(final: dict, seen_modes: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json=HEALTH_OK)
        mode = json.loads(request.content)["mode"]
        if seen_modes is not None:
            seen_modes.append(mode)
        return httpx.Response(200, text=stream_body(final | {"mode": mode}))

    return handler


@pytest.fixture
def app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("UI_API_BASE_URL", raising=False)
    return AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=10)


def badges(app) -> list[str]:
    return [m.value for m in app.markdown if "-badge[" in m.value]


def test_app_layout_and_examples(app, monkeypatch):
    mock_http(monkeypatch, api_handler(FINAL))
    app.run()
    assert not app.exception
    assert app.title[0].value == "Enterprise RAG Assistant"
    captions = [c.value for c in app.caption]
    assert "Answers grounded in three NIST documents, with page citations." in captions
    assert "The documents are in English; questions work best in English." in captions
    assert badges(app) == [":green-badge[API ready]"]
    assert app.button_group[0].value == "hybrid" and app.slider[0].value == 4
    assert (app.slider[0].min, app.slider[0].max) == (1, 10)
    buttons = [b for b in app.button if b.key and b.key.startswith("example-")]
    # Two columns: the tree lists them column by column; keys keep the defined order.
    examples = [b.label for b in sorted(buttons, key=lambda b: b.key)]
    assert examples == list(client.EXAMPLE_QUESTIONS)


def test_app_example_button_streams_a_grounded_answer(app, monkeypatch):
    seen = mock_http(monkeypatch, api_handler(FINAL))
    app.run()
    app.button(key="example-2").click().run()
    assert not app.exception
    asks = [r for r in seen if r.url.path == "/ask/stream"]
    assert json.loads(asks[0].content)["question"] == client.EXAMPLE_QUESTIONS[2]
    texts = [t.value for t in app.text]
    assert texts[:2] == [client.EXAMPLE_QUESTIONS[2], "Fifteen characters [1]."]
    assert ":green-badge[Grounded]" in badges(app)
    assert [e.label for e in app.expander] == ["a.pdf, page 25", "b.pdf, page 7"]
    assert PASSAGE in texts  # passage shown as plain text, HTML not rendered
    assert any(c.value.startswith("Mode: hybrid | answered in") for c in app.caption)
    assert not [b for b in app.button if b.key and b.key.startswith("example-")]


@pytest.mark.parametrize(
    ("final", "badge"),
    [
        (FINAL | {"answer": "Within a day.", "sources": [], "grounded": False}, "orange"),
        (
            FINAL
            | {
                "answer": "This cannot be determined from the documents.",
                "sources": [],
                "grounded": False,
            },
            "gray",
        ),
    ],
)
def test_app_badges_for_ungrounded_answers(app, monkeypatch, final, badge):
    mock_http(monkeypatch, api_handler(final))
    app.run()
    app.chat_input[0].set_value("Anything?").run()
    label = client.NOT_VERIFIED[0] if badge == "orange" else client.NOT_FOUND[0]
    assert f":{badge}-badge[{label}]" in badges(app)
    assert not app.expander


def test_app_compare_runs_modes_side_by_side_and_clear(app, monkeypatch):
    modes: list = []
    mock_http(monkeypatch, api_handler(FINAL, modes))
    app.run()
    assert app.sidebar.button[1].disabled  # nothing to compare yet
    app.chat_input[0].set_value("Q?").run()
    app.sidebar.button[1].click().run()
    assert not app.exception
    assert modes == ["hybrid", "dense", "bm25", "hybrid"]
    assert [s.value for s in app.main.subheader] == ["dense", "bm25", "hybrid"]
    assert "Sources: a.pdf p.25; b.pdf p.7" in [t.value for t in app.text]
    app.sidebar.button[0].click().run()  # Clear chat
    assert not app.text and not app.expander


def test_app_shows_api_down(app, monkeypatch):
    mock_http(monkeypatch, _raise(httpx.ConnectError("refused")))
    app.run()
    assert badges(app) == [":red-badge[API not reachable at http://127.0.0.1:8000]"]
    app.chat_input[0].set_value("Anything?").run()
    assert app.error[0].value == "The API is not reachable at http://127.0.0.1:8000. Is it running?"
    assert not app.exception
