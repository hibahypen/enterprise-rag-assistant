"""Request and response models for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_QUESTION_CHARS = 1000
MAX_K = 10


class AskRequest(BaseModel):
    """A question and the retrieval mode to answer it with."""

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    k: int | None = Field(
        None, ge=1, le=MAX_K, description="Chunks to retrieve; default from RETRIEVER_K"
    )

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class SourceOut(BaseModel):
    """A retrieved chunk cited in the answer. `page` is the physical PDF page, 1-based."""

    ref: int
    file: str
    page: int
    chunk_id: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    grounded: bool = Field(description="True if the answer cites at least one retrieved chunk")
    latency_ms: dict[str, float]
    mode: str


class StreamSource(SourceOut):
    """A cited source in the final stream event, with the retrieved passage (plain text)."""

    text: str


class StreamFinal(BaseModel):
    """Last event of POST /ask/stream."""

    answer: str
    sources: list[StreamSource]
    grounded: bool
    latency_ms: dict[str, float] = Field(
        description="retrieval, generation and, when the model wrote text, first_token"
    )
    mode: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    index_ready: bool
    ollama_reachable: bool | None = Field(description="None when no Ollama provider is configured")
    models: dict[str, bool] = Field(description="Configured Ollama models and whether pulled")
    warmup: Literal["disabled", "running", "done", "skipped", "failed"] = Field(
        "disabled", description="State of the startup warm-up"
    )


class ErrorResponse(BaseModel):
    detail: str
