"""Settings loaded from environment variables, plus LLM and embeddings factories."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel


class ConfigError(ValueError):
    """Raised when a setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Runtime settings. API keys are deliberately not stored here."""

    llm_provider: str = "ollama"
    llm_model: str = "granite4.1:3b"
    llm_temperature: float = 0.0
    llm_num_ctx: int = 4096
    embeddings_provider: str = "ollama"
    embeddings_model: str = "nomic-embed-text"
    embed_batch_size: int = 16
    ollama_base_url: str = "http://localhost:11434"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retriever_k: int = 4
    dense_weight: float = 0.5
    bm25_weight: float = 0.5
    data_raw_dir: Path = Path("data/raw")
    index_dir: Path = Path("data/index")
    eval_questions_path: Path = Path("data/eval/questions.jsonl")
    eval_dev_path: Path = Path("data/eval/dev.jsonl")
    results_dir: Path = Path("results")
    random_seed: int = 42
    strict_citations: bool = False
    # Seconds Ollama keeps a model loaded after a request ("" = Ollama's default, 5 min;
    # -1 = until Ollama stops). Applies only to this project's requests.
    ollama_keep_alive: str = ""
    query_cache_size: int = 256
    warmup: bool = True
    warmup_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        for name in ("llm_provider", "llm_model", "embeddings_provider", "embeddings_model"):
            if not getattr(self, name).strip():
                raise ConfigError(f"{name.upper()} must not be empty")
        if self.chunk_size <= 0:
            raise ConfigError("CHUNK_SIZE must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        if self.embed_batch_size <= 0:
            raise ConfigError("EMBED_BATCH_SIZE must be positive")
        if self.llm_num_ctx <= 0:
            raise ConfigError("LLM_NUM_CTX must be positive")
        if self.retriever_k <= 0:
            raise ConfigError("RETRIEVER_K must be positive")
        if self.dense_weight < 0 or self.bm25_weight < 0:
            raise ConfigError("DENSE_WEIGHT and BM25_WEIGHT must be >= 0")
        if self.dense_weight + self.bm25_weight == 0:
            raise ConfigError("DENSE_WEIGHT and BM25_WEIGHT cannot both be 0")
        if self.ollama_keep_alive.strip():
            try:
                int(self.ollama_keep_alive)
            except ValueError as exc:
                raise ConfigError("OLLAMA_KEEP_ALIVE must be a number of seconds") from exc
        if self.query_cache_size < 0:
            raise ConfigError("QUERY_CACHE_SIZE must be >= 0")
        if self.warmup_timeout_s <= 0:
            raise ConfigError("WARMUP_TIMEOUT_S must be positive")

    def keep_alive(self) -> int | None:
        """OLLAMA_KEEP_ALIVE as seconds, or None to use Ollama's default."""
        return int(self.ollama_keep_alive) if self.ollama_keep_alive.strip() else None


def _parse_bool(raw: str) -> bool:
    # bool("false") is True, so booleans need explicit parsing.
    value = raw.lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(raw)


def _get(env: Mapping[str, str], key: str, default: object, cast: type) -> object:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    if cast is bool:
        cast = _parse_bool
    try:
        return cast(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{key} has an invalid value: {raw!r}") from exc


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from `env`, or from os.environ after loading `.env` if present."""
    if env is None:
        load_dotenv(override=False)
        env = os.environ
    values = {
        f.name: _get(env, f.name.upper(), f.default, type(f.default)) for f in fields(Settings)
    }
    return Settings(**values)


def _provider_kwargs(provider: str, settings: Settings) -> dict[str, object]:
    # Provider-specific options; hosted providers read their API keys from env themselves.
    if provider == "ollama":
        kwargs: dict[str, object] = {"base_url": settings.ollama_base_url}
        if settings.keep_alive() is not None:
            kwargs["keep_alive"] = settings.keep_alive()
        return kwargs
    return {}


def get_llm(settings: Settings, **overrides: object) -> BaseChatModel:
    """Return the chat model selected by LLM_PROVIDER and LLM_MODEL.

    `overrides` are extra provider options (e.g. a client timeout for the warm-up).
    """
    from langchain.chat_models import init_chat_model

    provider = settings.llm_provider.lower()
    kwargs = _provider_kwargs(provider, settings)
    if provider == "ollama":
        kwargs["seed"] = settings.random_seed
        kwargs["num_ctx"] = settings.llm_num_ctx
    kwargs.update(overrides)
    try:
        return init_chat_model(
            settings.llm_model,
            model_provider=provider,
            temperature=settings.llm_temperature,
            **kwargs,
        )
    except (ValueError, ImportError) as exc:
        raise ConfigError(f"Cannot create LLM for provider {provider!r}: {exc}") from exc


def get_embeddings(settings: Settings, **overrides: object) -> Embeddings:
    """Return the embedding model selected by EMBEDDINGS_PROVIDER and EMBEDDINGS_MODEL."""
    from langchain.embeddings import init_embeddings

    provider = settings.embeddings_provider.lower()
    try:
        return init_embeddings(
            settings.embeddings_model,
            provider=provider,
            **(_provider_kwargs(provider, settings) | overrides),
        )
    except (ValueError, ImportError) as exc:
        raise ConfigError(f"Cannot create embeddings for provider {provider!r}: {exc}") from exc
