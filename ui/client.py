"""HTTP helpers for the chat interface: build requests, read the answer stream, format results.

No Streamlit import here, so these functions are tested on their own.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import httpx

from src.api.schemas import MAX_K, MAX_QUESTION_CHARS

MODES = ("dense", "bm25", "hybrid")
DEFAULT_MODE = "hybrid"
DEFAULT_K = 4
DEFAULT_API_URL = "http://127.0.0.1:8000"
# Generation takes 25-30 s on the 8 GB target machine; a cold model load takes longer.
ASK_TIMEOUT_S = 180.0
HEALTH_TIMEOUT_S = 5.0
NOT_FOUND_MARKER = "cannot be determined from the documents"

# Badge label and colour (st.badge colours) for the three answer states.
GROUNDED = ("Grounded", "green")
NOT_VERIFIED = ("Not verified: no valid citation", "orange")
NOT_FOUND = ("Not found in the documents", "gray")

EXAMPLE_QUESTIONS = (
    "What are the four core functions of the AI Risk Management Framework?",
    "What are the six Functions of the CSF 2.0 Core?",
    "What are the four CSF Tiers?",
    "What is the minimum length of a password chosen by the user in SP 800-63B-4?",
)


@dataclass
class Source:
    file: str
    page: int
    text: str


@dataclass
class Final:
    """The validated answer from the last event of POST /ask/stream."""

    answer: str
    sources: list[Source]
    grounded: bool
    latency_ms: dict[str, float]
    mode: str


@dataclass
class Health:
    """Summary of GET /health for the indicator at the top of the page."""

    ok: bool
    message: str
    problems: list[str] = field(default_factory=list)
    warming_up: bool = False


class ApiError(Exception):
    """A short message that is safe to show to the user."""


def api_base_url(env: Mapping[str, str]) -> str:
    """API base URL from UI_API_BASE_URL, without a trailing slash."""
    return (env.get("UI_API_BASE_URL") or DEFAULT_API_URL).strip().rstrip("/")


def make_client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout)


def build_ask_payload(question: str, mode: str, k: int) -> dict:
    """Request body for POST /ask/stream, checked against the API's own limits."""
    question = question.strip()
    if not question:
        raise ApiError("Type a question first.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ApiError(f"The question is too long (maximum {MAX_QUESTION_CHARS} characters).")
    if mode not in MODES:
        raise ApiError(f"Unknown mode {mode!r}.")
    if not 1 <= k <= MAX_K:
        raise ApiError(f"k must be between 1 and {MAX_K}.")
    return {"question": question, "mode": mode, "k": k}


def parse_final(data: object) -> Final:
    """Turn the `final` event data into a Final; raise ApiError if the shape is unexpected."""
    try:
        return Final(
            answer=str(data["answer"]),
            sources=[
                Source(file=str(s["file"]), page=int(s["page"]), text=str(s.get("text", "")))
                for s in data["sources"]
            ],
            grounded=bool(data["grounded"]),
            latency_ms={str(k): float(v) for k, v in data["latency_ms"].items()},
            mode=str(data["mode"]),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ApiError("The API returned an unexpected response.") from exc


def answer_status(final: Final) -> tuple[str, str]:
    """(label, colour) of the badge: grounded, not verified, or not found."""
    if NOT_FOUND_MARKER in final.answer.lower():
        return NOT_FOUND
    return GROUNDED if final.grounded else NOT_VERIFIED


def source_cards(sources: list[Source]) -> list[tuple[str, str]]:
    """(title, passage) per distinct cited block, in order of first citation."""
    seen: dict[tuple[str, int, str], None] = {}
    for s in sources:
        seen.setdefault((s.file, s.page, s.text), None)
    return [(f"{file}, page {page}", text) for file, page, text in seen]


def format_sources(sources: list[Source]) -> list[str]:
    """'file p.N' for each distinct page, in order of first citation."""
    return list(dict.fromkeys(f"{s.file} p.{s.page}" for s in sources))


def format_latency(latency_ms: Mapping[str, float]) -> str:
    """'6.3 s (first token 2.4 s)', using retrieval + generation as the total."""
    total = (latency_ms.get("retrieval", 0.0) + latency_ms.get("generation", 0.0)) / 1000
    if "first_token" in latency_ms:
        return f"{total:.1f} s (first token {latency_ms['first_token'] / 1000:.1f} s)"
    return f"{total:.1f} s"


def _error_message(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail")
    except ValueError:
        detail = None
    if resp.status_code == 503 and isinstance(detail, str):
        return f"The service is unavailable: {detail}"
    if resp.status_code == 422:
        msgs = detail if isinstance(detail, list) else []
        reasons = "; ".join(str(d.get("msg", "")) for d in msgs if isinstance(d, dict))
        return f"The request was rejected: {reasons or 'invalid input'}."
    return f"The API returned an error (HTTP {resp.status_code})."


def parse_sse(lines: Iterator[str]) -> Iterator[tuple[str, dict]]:
    """Yield (event, data) from Server-Sent Event lines; data is JSON."""
    event, data = None, []
    for line in lines:
        if line == "":
            if event is not None:
                yield event, json.loads("\n".join(data) or "{}")
            event, data = None, []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
    if event is not None:
        yield event, json.loads("\n".join(data) or "{}")


def stream_ask(
    base_url: str, payload: dict, timeout: float = ASK_TIMEOUT_S
) -> Iterator[tuple[str, object]]:
    """POST /ask/stream. Yields ("retrieved", dict), ("token", str) and ("final", Final).

    Every failure, including an `error` event, becomes an ApiError with a short,
    path-free message.
    """
    try:
        with (
            make_client(timeout) as client,
            client.stream("POST", f"{base_url}/ask/stream", json=payload) as resp,
        ):
            if resp.status_code != 200:
                resp.read()
                raise ApiError(_error_message(resp))
            got_final = False
            for event, data in parse_sse(resp.iter_lines()):
                if event == "token":
                    yield "token", str(data.get("text", ""))
                elif event == "retrieved":
                    yield "retrieved", data
                elif event == "final":
                    got_final = True
                    yield "final", parse_final(data)
                elif event == "error":
                    raise ApiError(f"The answer failed: {data.get('detail', 'unknown error')}")
            if not got_final:
                raise ApiError("The answer stream ended early. Try again.")
    except httpx.TimeoutException as exc:
        raise ApiError(f"No answer from the API within {timeout:.0f} s. Try again.") from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"The API is not reachable at {base_url}. Is it running?") from exc
    except json.JSONDecodeError as exc:
        raise ApiError("The API returned an unexpected response.") from exc


def check_health(base_url: str, timeout: float = HEALTH_TIMEOUT_S) -> Health:
    """GET /health, summarised in one line plus the list of problems."""
    try:
        with make_client(timeout) as client:
            data = client.get(f"{base_url}/health").json()
        ok = data["status"] == "ok"
        problems = []
        if not data["index_ready"]:
            problems.append("index not built")
        if data["ollama_reachable"] is False:
            problems.append("Ollama not reachable")
        problems += [f"model {m} not available" for m, up in data["models"].items() if not up]
        warming = data.get("warmup") == "running"
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        return Health(ok=False, message=f"API not reachable at {base_url}")
    if ok:
        message = "API ready, loading models" if warming else "API ready"
        return Health(ok=True, message=message, warming_up=warming)
    return Health(ok=False, message="API degraded: " + ", ".join(problems), problems=problems)
