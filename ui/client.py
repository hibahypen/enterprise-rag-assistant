"""HTTP helpers for the chat interface: build requests, call the API, format results.

No Streamlit import here, so these functions are tested on their own.
"""

from __future__ import annotations

from collections.abc import Mapping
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
NOT_VERIFIED = "Not verified: no valid citation"


@dataclass
class Answer:
    """A successful /ask response."""

    text: str
    sources: list[dict]
    grounded: bool
    latency_ms: dict[str, float]
    mode: str


@dataclass
class Health:
    """Summary of GET /health for the indicator at the top of the page."""

    ok: bool
    message: str
    problems: list[str] = field(default_factory=list)


class ApiError(Exception):
    """A short message that is safe to show to the user."""


def api_base_url(env: Mapping[str, str]) -> str:
    """API base URL from UI_API_BASE_URL, without a trailing slash."""
    return (env.get("UI_API_BASE_URL") or DEFAULT_API_URL).strip().rstrip("/")


def make_client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout)


def build_ask_payload(question: str, mode: str, k: int) -> dict:
    """Request body for POST /ask, checked against the API's own limits."""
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


def parse_answer(data: object) -> Answer:
    """Turn the /ask JSON into an Answer; raise ApiError if the shape is unexpected."""
    try:
        return Answer(
            text=str(data["answer"]),
            sources=[{"file": str(s["file"]), "page": int(s["page"])} for s in data["sources"]],
            grounded=bool(data["grounded"]),
            latency_ms={str(k): float(v) for k, v in data["latency_ms"].items()},
            mode=str(data["mode"]),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ApiError("The API returned an unexpected response.") from exc


def format_sources(sources: list[dict]) -> list[str]:
    """'file p.N' for each distinct source, in order of first citation."""
    return list(dict.fromkeys(f"{s['file']} p.{s['page']}" for s in sources))


def format_latency(latency_ms: Mapping[str, float]) -> str:
    total = sum(latency_ms.values()) / 1000
    parts = ", ".join(f"{name} {ms / 1000:.1f} s" for name, ms in latency_ms.items())
    return f"{total:.1f} s ({parts})" if parts else f"{total:.1f} s"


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


def ask(base_url: str, payload: dict, timeout: float = ASK_TIMEOUT_S) -> Answer:
    """POST /ask. Every failure becomes an ApiError with a short, path-free message."""
    try:
        with make_client(timeout) as client:
            resp = client.post(f"{base_url}/ask", json=payload)
    except httpx.TimeoutException as exc:
        raise ApiError(f"No answer from the API within {timeout:.0f} s. Try again.") from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"The API is not reachable at {base_url}. Is it running?") from exc
    if resp.status_code != 200:
        raise ApiError(_error_message(resp))
    try:
        data = resp.json()
    except ValueError as exc:
        raise ApiError("The API returned an unexpected response.") from exc
    return parse_answer(data)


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
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        return Health(ok=False, message=f"API not reachable at {base_url}")
    if ok:
        return Health(ok=True, message="API ready")
    return Health(ok=False, message="API degraded: " + ", ".join(problems), problems=problems)
