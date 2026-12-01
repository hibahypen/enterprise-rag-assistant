"""Evaluate dense, BM25 and hybrid retrieval with RAGAS and write a comparison table.

Runs one question at a time (the target machine has 8 GB RAM) and appends each scored
question to a partial JSONL file, so an interrupted run resumes where it stopped.
Outputs: results/ragas_results[_dev].csv and results/ragas_results[_dev].md.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import statistics
import time
import warnings
from pathlib import Path

# ragas posts usage statistics to its own server unless this is set.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from src.eval.dataset import EvalQuestion, check_disjoint, load_questions, to_sample_dict  # noqa: E402
from src.rag.config import Settings, load_settings  # noqa: E402

logger = logging.getLogger(__name__)

MODES = ("dense", "bm25", "hybrid")
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
HITS = ("retrieval_hit", "citation_hit")
# ragas default; with Ollama each generated question is a separate LLM call.
ANSWER_RELEVANCY_STRICTNESS = 3
DEFAULT_SECONDS_PER_CALL = 25.0


def llm_calls_per_question(k: int, strictness: int = ANSWER_RELEVANCY_STRICTNESS) -> dict[str, int]:
    """LLM calls for one question in one mode, assuming no output-format retries."""
    return {
        "answer": 1,
        "faithfulness": 2,  # extract statements, then verify them
        "answer_relevancy": strictness,
        "context_precision": k,  # one verdict per retrieved chunk
        "context_recall": 1,
    }


def estimate(
    n_questions: int, modes: list[str], k: int, done: int, seconds_per_call: float
) -> dict:
    """Number of runs and LLM calls left, and the time they should take."""
    per_question = llm_calls_per_question(k)
    runs = n_questions * len(modes) - done
    calls = runs * sum(per_question.values())
    return {
        "runs": runs,
        "done": done,
        "per_question": per_question,
        "calls": calls,
        "seconds": calls * seconds_per_call,
    }


def _hms(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min"


def format_estimate(est: dict, settings: Settings, split: str, modes: list[str], spc: float) -> str:
    per = est["per_question"]
    parts = " + ".join(f"{v} {k}" for k, v in per.items())
    lines = [
        f"split {split}: {est['runs'] + est['done']} runs ({', '.join(modes)}), "
        f"{est['done']} already done, {est['runs']} to go",
        f"LLM calls per run: {sum(per.values())} = {parts} (k={settings.retriever_k})",
        f"Total LLM calls: {est['calls']} (plus one per judge output that fails to parse "
        "and is retried)",
        f"Generator and judge: {settings.llm_provider} {settings.llm_model}; "
        f"embeddings: {settings.embeddings_provider} {settings.embeddings_model}",
        f"Estimated time at {spc:g} s/call: {_hms(est['seconds'])} "
        f"(range at 15-40 s/call: {_hms(est['calls'] * 15)} - {_hms(est['calls'] * 40)})",
    ]
    if (
        settings.llm_provider.lower() != "ollama"
        or settings.embeddings_provider.lower() != "ollama"
    ):
        lines.append("WARNING: a hosted provider is configured; these calls may be billed.")
    return "\n".join(lines)


def _clean(value: object) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def page_hit(q: EvalQuestion, sources) -> bool:
    """True if any source is the reference file and page (physical page, exact match)."""
    return any(s.file == q.file and s.page == q.page for s in sources)


def build_record(q: EvalQuestion, mode: str, result, scores: dict[str, float | None]) -> dict:
    """Flat record for one question in one mode: answer metadata plus metric scores.

    Page hits need no LLM: retrieval_hit if the reference page is among the retrieved
    chunks, citation_hit if the answer cites it.
    """
    return {
        "id": q.id,
        "kind": q.kind,
        "mode": mode,
        "question": q.question,
        "answer": result.answer,
        "answered": result.answered,
        "grounded": result.grounded,
        "invalid_citations": len(result.invalid_citations),
        "sources": "; ".join(f"{s.file} p.{s.page}" for s in result.sources),
        "expected_source": f"{q.file} p.{q.page}",
        "retrieved_pages": "; ".join(f"{s.file} p.{s.page}" for s in result.retrieved),
        "retrieval_hit": page_hit(q, result.retrieved),
        "citation_hit": page_hit(q, result.sources),
        "retrieval_ms": result.latency_ms.get("retrieval", 0.0),
        "generation_ms": result.latency_ms.get("generation", 0.0),
        **{m: _clean(scores.get(m)) for m in METRICS},
    }


def load_records(path: Path) -> list[dict]:
    """Records already scored; a truncated last line from a crash is ignored."""
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("ignoring a truncated line in %s", path)
    return records


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def summarize(records: list[dict], modes: list[str]) -> list[dict]:
    """Per-mode means (ignoring failed metrics), failure counts, citation validity, latency.

    Citation validity: share of answered questions that cite at least one retrieved block
    and make no invalid citation. Page-hit rates are over all questions of the mode; records
    written before page hits existed are left out and counted in `<hit>_missing`.
    """
    rows = []
    for mode in modes:
        recs = [r for r in records if r["mode"] == mode]
        if not recs:
            continue
        row: dict = {"mode": mode, "n": len(recs)}
        for m in METRICS:
            vals = [r[m] for r in recs if r[m] is not None]
            row[m] = statistics.fmean(vals) if vals else None
            row[f"{m}_failed"] = len(recs) - len(vals)
        answered = [r for r in recs if r["answered"]]
        valid = [r for r in answered if r["grounded"] and r["invalid_citations"] == 0]
        row["answered"] = len(answered)
        row["citation_validity"] = len(valid) / len(answered) if answered else None
        for hit in HITS:
            vals = [r[hit] for r in recs if r.get(hit) is not None]
            row[hit] = sum(vals) / len(vals) if vals else None
            row[f"{hit}_missing"] = len(recs) - len(vals)
        row["median_latency_s"] = (
            statistics.median(r["retrieval_ms"] + r["generation_ms"] for r in recs) / 1000
        )
        rows.append(row)
    return rows


def _fmt(value: float | None, failed: int | None = None, label: str = "failed") -> str:
    text = "n/a" if value is None else f"{value:.3f}"
    return f"{text} ({failed} {label})" if failed else text


def format_table(summary: list[dict]) -> str:
    """Markdown comparison table; failed metric computations are shown, not hidden."""
    header = [
        "Mode",
        "n",
        *METRICS,
        "Answered",
        "Citation validity",
        "Page hit (retrieved)",
        "Page hit (cited)",
        "Median latency (s)",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in summary:
        cells = [row["mode"], str(row["n"])]
        cells += [_fmt(row[m], row[f"{m}_failed"]) for m in METRICS]
        cells += [
            f"{row['answered']}/{row['n']}",
            _fmt(row["citation_validity"]),
            *(_fmt(row[hit], row[f"{hit}_missing"], "not recorded") for hit in HITS),
            f"{row['median_latency_s']:.1f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    failed = sum(row[f"{m}_failed"] for row in summary for m in METRICS)
    total = sum(row["n"] for row in summary) * len(METRICS)
    lines += [
        "",
        f"Failed (NaN) metric computations: {failed} of {total}. Means exclude them.",
        "Citation validity: answered questions citing at least one retrieved block and no "
        "invalid one.",
        "Page hit: the reference file and physical page are among the retrieved chunks / the "
        "cited sources (exact page, no LLM involved).",
        "Latency: retrieval + generation of the answer, without RAGAS scoring.",
    ]
    return "\n".join(lines) + "\n"


def write_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        # Older records may lack newer fields; use the union of keys in first-seen order.
        fields = list(dict.fromkeys(k for r in records for k in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def make_metrics() -> list:
    """Legacy ragas metrics: they work with evaluate() and LangChain models (see api-notes)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness, ResponseRelevancy

    return [
        Faithfulness(),
        ResponseRelevancy(strictness=ANSWER_RELEVANCY_STRICTNESS),
        ContextPrecision(),
        ContextRecall(),
    ]


def score_sample(sample: dict, metrics: list, llm, embeddings, run_config) -> dict:
    """Score one sample. llm and embeddings are always passed: ragas falls back to OpenAI."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate

    dataset = EvaluationDataset(samples=[SingleTurnSample(**sample)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = evaluate(
            dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=False,
        )
    return {m: _clean(result.scores[0].get(m)) for m in METRICS}


def _ask(pipe, question: str, mode: str, attempts: int = 3):
    # The local Ollama runner can crash under memory pressure; it restarts on the next call.
    for attempt in range(1, attempts + 1):
        try:
            return pipe.ask(question, mode=mode)
        except Exception as exc:  # provider errors vary by backend
            logger.warning("answer failed (%s, attempt %d/%d): %s", mode, attempt, attempts, exc)
            time.sleep(10)
    return None


def run(settings: Settings, questions: list[EvalQuestion], modes: list[str], partial: Path) -> int:
    """Answer and score every (mode, question) not yet in `partial`. Returns skipped count."""
    from ragas import RunConfig

    from src.rag.config import get_embeddings
    from src.rag.pipeline import RAGPipeline

    embeddings = get_embeddings(settings)
    pipe = RAGPipeline(settings, embeddings=embeddings)
    metrics = make_metrics()
    run_config = RunConfig(timeout=600, max_retries=2, max_workers=1, seed=settings.random_seed)
    done = {(r["mode"], r["id"]) for r in load_records(partial)}
    skipped = 0
    for mode in modes:
        for i, q in enumerate(questions, start=1):
            if (mode, q.id) in done:
                continue
            t0 = time.perf_counter()
            result = _ask(pipe, q.question, mode)
            if result is None:
                skipped += 1
                continue
            scores = score_sample(
                to_sample_dict(q, result), metrics, pipe.llm, embeddings, run_config
            )
            append_record(partial, build_record(q, mode, result, scores))
            logger.info(
                "%s %d/%d %s done in %.0f s: %s",
                mode,
                i,
                len(questions),
                q.id,
                time.perf_counter() - t0,
                scores,
            )
    return skipped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("eval", "dev"), default="eval")
    parser.add_argument("--modes", default=",".join(MODES), help="comma-separated subset")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--dry-run", action="store_true", help="print call and time estimates")
    parser.add_argument("--seconds-per-call", type=float, default=DEFAULT_SECONDS_PER_CALL)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = load_settings()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = set(modes) - set(MODES)
    if unknown:
        parser.error(f"unknown modes: {sorted(unknown)}")

    eval_set = load_questions(settings.eval_questions_path)
    dev_set = load_questions(settings.eval_dev_path) if settings.eval_dev_path.is_file() else []
    check_disjoint(eval_set, dev_set)
    questions = (eval_set if args.split == "eval" else dev_set)[: args.limit]
    if not questions:
        parser.error(f"no questions for split {args.split!r}")

    suffix = "" if args.split == "eval" else "_dev"
    partial = settings.results_dir / f"ragas_partial{suffix}.jsonl"
    ids = {q.id for q in questions}
    done = [r for r in load_records(partial) if r["mode"] in modes and r["id"] in ids]

    est = estimate(len(questions), modes, settings.retriever_k, len(done), args.seconds_per_call)
    print(format_estimate(est, settings, args.split, modes, args.seconds_per_call))
    if args.dry_run:
        return

    skipped = run(settings, questions, modes, partial)
    records = [r for r in load_records(partial) if r["mode"] in modes and r["id"] in ids]
    if not records:
        raise SystemExit("No question was scored.")
    write_csv(records, settings.results_dir / f"ragas_results{suffix}.csv")
    table = format_table(summarize(records, modes))
    (settings.results_dir / f"ragas_results{suffix}.md").write_text(table, encoding="utf-8")
    print(table)
    if skipped:
        print(f"{skipped} question(s) could not be answered; run again to resume them.")


if __name__ == "__main__":
    main()
