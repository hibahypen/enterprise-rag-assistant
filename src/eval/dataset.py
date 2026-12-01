"""Evaluation questions: loading, validation and conversion to RAGAS samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src.rag.pipeline import RAGAnswer


class EvalQuestion(BaseModel):
    """One question with its reference answer and where that answer is in the corpus."""

    id: str
    kind: Literal["keyword", "semantic", "mixed"]
    question: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    file: str
    page: int = Field(ge=1, description="Physical PDF page, 1-based")


def load_questions(path: Path) -> list[EvalQuestion]:
    """Read a JSONL question file; fail with the line number on bad or duplicate entries."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Question file not found: {path}")
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            q = EvalQuestion.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"{path}:{n}: invalid question: {exc}") from exc
        if q.id in seen:
            raise ValueError(f"{path}:{n}: duplicate id {q.id!r}")
        seen.add(q.id)
        questions.append(q)
    if not questions:
        raise ValueError(f"{path}: no questions")
    return questions


def check_disjoint(eval_set: list[EvalQuestion], dev_set: list[EvalQuestion]) -> None:
    """Raise if the dev set shares an id or a question with the eval set."""
    shared_ids = {q.id for q in eval_set} & {q.id for q in dev_set}
    norm = {q.question.strip().lower() for q in eval_set}
    shared_q = [q.id for q in dev_set if q.question.strip().lower() in norm]
    if shared_ids or shared_q:
        raise ValueError(
            f"Dev and eval sets overlap: ids {sorted(shared_ids)}, questions {shared_q}"
        )


def to_sample_dict(q: EvalQuestion, result: RAGAnswer) -> dict:
    """Fields expected by ragas.SingleTurnSample."""
    return {
        "user_input": q.question,
        "retrieved_contexts": list(result.contexts),
        "response": result.answer,
        "reference": q.reference,
    }
