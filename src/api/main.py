"""HTTP API: POST /ask answers a question from the indexed documents, GET /health checks setup.

No authentication: bind to 127.0.0.1 (the default) unless the network is trusted.
Run with `python -m src.api.main` or `uvicorn src.api.main:app`.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.api.schemas import AskRequest, AskResponse, ErrorResponse, HealthResponse, SourceOut
from src.rag.config import ConfigError, Settings, load_settings
from src.rag.ingest import IndexMismatchError, IndexNotFoundError, index_ready
from src.rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

INDEX_MISSING = "The document index is not available. Run `python -m src.rag.ingest` first."
INDEX_MISMATCH = (
    "The document index was built with a different embedding model. Rebuild it with "
    "`python -m src.rag.ingest`."
)
MODEL_DOWN = "The model server is not reachable or failed. Check that Ollama is running."


class ServiceUnavailable(Exception):
    """Mapped to a 503 with a fixed, path-free message."""


def ollama_models(base_url: str, timeout: float = 2.0) -> set[str] | None:
    """Names of the models pulled in Ollama, or None if the server is unreachable."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        return {m["name"] for m in resp.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def _model_pulled(name: str, pulled: set[str]) -> bool:
    return name in pulled or f"{name}:latest" in pulled


def _model_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [ConnectionError, httpx.HTTPError]
    try:
        from ollama import ResponseError

        errors.append(ResponseError)
    except ImportError:
        pass
    return tuple(errors)


def create_app(
    settings: Settings | None = None,
    pipeline_factory: Callable[[Settings], RAGPipeline] | None = None,
    list_models: Callable[[str], set[str] | None] = ollama_models,
) -> FastAPI:
    """Build the app. Factories are injectable so tests can use fakes."""
    settings = settings or load_settings()
    pipeline_factory = pipeline_factory or RAGPipeline
    app = FastAPI(
        title="Enterprise RAG Assistant",
        description="Answers questions from the indexed documents, with page citations.",
        version="0.1.0",
    )
    state: dict[str, RAGPipeline] = {}
    # One request at a time: the target machine (8 GB RAM) runs the models locally.
    lock = threading.Lock()
    model_errors = _model_errors()

    def pipeline() -> RAGPipeline:
        if "pipe" not in state:
            state["pipe"] = pipeline_factory(settings)
        return state["pipe"]

    @app.exception_handler(ServiceUnavailable)
    async def unavailable(_: Request, exc: ServiceUnavailable) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error")  # full trace in the server log only
        return JSONResponse(status_code=500, content={"detail": "Internal error."})

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Whether the index exists and the configured Ollama models are available."""
        ready = index_ready(settings.index_dir)
        wanted = [
            name
            for provider, name in (
                (settings.llm_provider, settings.llm_model),
                (settings.embeddings_provider, settings.embeddings_model),
            )
            if provider.lower() == "ollama"
        ]
        reachable: bool | None = None
        models: dict[str, bool] = {}
        if wanted:
            pulled = list_models(settings.ollama_base_url)
            reachable = pulled is not None
            models = {name: bool(pulled) and _model_pulled(name, pulled) for name in wanted}
        ok = ready and reachable is not False and all(models.values())
        return HealthResponse(
            status="ok" if ok else "degraded",
            index_ready=ready,
            ollama_reachable=reachable,
            models=models,
        )

    @app.post(
        "/ask",
        response_model=AskResponse,
        responses={503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    def ask(req: AskRequest) -> AskResponse:
        """Answer from the retrieved chunks only; sources are validated citations."""
        if not index_ready(settings.index_dir):
            raise ServiceUnavailable(INDEX_MISSING)
        try:
            with lock:
                result = pipeline().ask(req.question, mode=req.mode, k=req.k)
        except IndexNotFoundError as exc:
            raise ServiceUnavailable(INDEX_MISSING) from exc
        except IndexMismatchError as exc:
            raise ServiceUnavailable(INDEX_MISMATCH) from exc
        except ConfigError as exc:
            logger.error("configuration error: %s", exc)
            raise ServiceUnavailable("The server is misconfigured; see its log.") from exc
        except model_errors as exc:
            logger.error("model call failed: %s", exc)
            raise ServiceUnavailable(MODEL_DOWN) from exc
        return AskResponse(
            answer=result.answer,
            sources=[SourceOut(**s.model_dump()) for s in result.sources],
            grounded=result.grounded,
            latency_ms=result.latency_ms,
            mode=result.mode,
        )

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    settings = load_settings()  # also loads .env, which may set API_HOST / API_PORT
    host = os.environ.get("API_HOST", "127.0.0.1")
    port = int(os.environ.get("API_PORT", "8000"))
    uvicorn.run(create_app(settings), host=host, port=port)


def __getattr__(name: str):
    # `uvicorn src.api.main:app` builds the app on first access, not at import (tests).
    if name == "app":
        return create_app()
    raise AttributeError(name)


if __name__ == "__main__":
    main()
