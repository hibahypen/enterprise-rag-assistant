"""Load the index and both models before the first question, without blocking the API."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from src.rag.config import Settings, get_embeddings, get_llm
from src.rag.ingest import IndexNotFoundError
from src.rag.pipeline import RAGPipeline
from src.rag.retrievers import MODES

logger = logging.getLogger(__name__)


def warm_up(
    settings: Settings,
    get_pipeline: Callable[[], RAGPipeline],
    make_llm: Callable[..., object] = get_llm,
    make_embeddings: Callable[..., object] = get_embeddings,
) -> str:
    """Build the retrievers and load both Ollama models. Never raises.

    Model calls use separate instances with a client timeout (WARMUP_TIMEOUT_S), so a
    stuck Ollama cannot hold the API for long. Returns "done", "skipped" or "failed".
    """
    t0 = time.perf_counter()
    steps: dict[str, float] = {}

    def step(name: str, fn: Callable[[], object]) -> None:
        start = time.perf_counter()
        fn()
        steps[name] = time.perf_counter() - start

    try:
        pipe = get_pipeline()
        step("index", lambda: [pipe.retriever(mode) for mode in MODES])
        ollama = {
            "embeddings": settings.embeddings_provider.lower() == "ollama",
            "llm": settings.llm_provider.lower() == "ollama",
        }
        opts = {"client_kwargs": {"timeout": settings.warmup_timeout_s}}
        if ollama["embeddings"]:
            step("embeddings", lambda: make_embeddings(settings, **opts).embed_query("warm-up"))
        if ollama["llm"]:
            # One generated token is enough to load the model.
            step("llm", lambda: make_llm(settings, num_predict=1, **opts).invoke("Say OK."))
    except IndexNotFoundError:
        logger.warning("warm-up skipped: the index is not built (run python -m src.rag.ingest)")
        return "skipped"
    except Exception as exc:  # warm-up must never stop the API
        logger.warning(
            "warm-up failed after %.1f s (%s: %s); the first question will load the models",
            time.perf_counter() - t0,
            type(exc).__name__,
            exc,
        )
        return "failed"
    detail = ", ".join(f"{name} {secs:.1f} s" for name, secs in steps.items())
    skipped = [name for name, on in ollama.items() if not on]
    logger.info(
        "warm-up done in %.1f s (%s)%s",
        time.perf_counter() - t0,
        detail,
        f"; not loaded (hosted provider): {', '.join(skipped)}" if skipped else "",
    )
    return "done"
