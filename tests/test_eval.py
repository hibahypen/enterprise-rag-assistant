import json
import math
from pathlib import Path

import pytest
from pypdf import PdfReader

from src.eval.dataset import EvalQuestion, check_disjoint, load_questions, to_sample_dict
from src.eval.run_ragas import (
    METRICS,
    append_record,
    build_record,
    estimate,
    format_table,
    llm_calls_per_question,
    load_records,
    main,
    page_hit,
    summarize,
    write_csv,
)
from src.rag.pipeline import RAGAnswer, Source

ROOT = Path(__file__).resolve().parents[1]


def q(id_: str = "q1", **kw) -> dict:
    base = {
        "id": id_,
        "kind": "keyword",
        "question": f"Question {id_}?",
        "reference": "Ref.",
        "file": "a.pdf",
        "page": 3,
    }
    return base | kw


def write_jsonl(path: Path, rows: list) -> Path:
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows), "utf-8")
    return path


def answer(**kw) -> RAGAnswer:
    src = Source(ref=1, file="a.pdf", page=3, chunk_id="a.pdf:3:0")
    base = dict(
        question="Question q1?",
        mode="dense",
        answer="Ref [1].",
        sources=[src],
        contexts=["ctx one", "ctx two"],
        retrieved=[src],
        answered=True,
        grounded=True,
        latency_ms={"retrieval": 100.0, "generation": 900.0},
    )
    return RAGAnswer(**(base | kw))


def test_load_questions_and_blank_lines(tmp_path):
    path = write_jsonl(tmp_path / "q.jsonl", [q("q1"), "", q("q2", kind="semantic")])
    qs = load_questions(path)
    assert [x.id for x in qs] == ["q1", "q2"] and qs[1].kind == "semantic"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([q("q1"), q("q1")], "q.jsonl:2: duplicate id"),
        ([q("q1"), "{not json"], "q.jsonl:2: invalid"),
        ([q("q1", kind="vague")], "q.jsonl:1: invalid"),
        ([q("q1", page=0)], "q.jsonl:1: invalid"),
        ([q("q1", reference="")], "q.jsonl:1: invalid"),
    ],
)
def test_load_questions_rejects_bad_rows(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        load_questions(write_jsonl(tmp_path / "q.jsonl", rows))


def test_load_questions_missing_or_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_questions(tmp_path / "nope.jsonl")
    with pytest.raises(ValueError, match="no questions"):
        load_questions(write_jsonl(tmp_path / "e.jsonl", [""]))


def test_check_disjoint():
    a = [EvalQuestion(**q("q1"))]
    check_disjoint(a, [EvalQuestion(**q("d1", question="Other?"))])
    with pytest.raises(ValueError, match="overlap"):
        check_disjoint(a, [EvalQuestion(**q("d1", question=" question Q1? "))])
    with pytest.raises(ValueError, match="overlap"):
        check_disjoint(a, [EvalQuestion(**q("q1", question="Other?"))])


def test_project_question_sets_are_valid():
    eval_set = load_questions(ROOT / "data/eval/questions.jsonl")
    dev_set = load_questions(ROOT / "data/eval/dev.jsonl")
    assert len(eval_set) == 15 and len(dev_set) == 5
    check_disjoint(eval_set, dev_set)
    assert {x.kind for x in eval_set} == {"keyword", "semantic", "mixed"}
    pages = {}
    for x in eval_set + dev_set:
        pdf = ROOT / "data/raw" / x.file
        assert pdf.is_file(), x.file
        pages.setdefault(x.file, len(PdfReader(pdf).pages))
        assert x.page <= pages[x.file], (x.id, x.page)


def test_to_sample_dict_builds_a_ragas_sample():
    from ragas import SingleTurnSample

    sample = SingleTurnSample(**to_sample_dict(EvalQuestion(**q("q1")), answer()))
    assert sample.user_input == "Question q1?"
    assert sample.retrieved_contexts == ["ctx one", "ctx two"]
    assert sample.response == "Ref [1]." and sample.reference == "Ref."


def test_build_record_turns_nan_into_none():
    scores = {"faithfulness": 1.0, "answer_relevancy": math.nan, "context_precision": None}
    rec = build_record(EvalQuestion(**q("q1")), "bm25", answer(), scores)
    assert rec["faithfulness"] == 1.0
    assert rec["answer_relevancy"] is None and rec["context_precision"] is None
    assert rec["context_recall"] is None
    assert rec["sources"] == "a.pdf p.3" and rec["expected_source"] == "a.pdf p.3"
    assert rec["invalid_citations"] == 0 and rec["mode"] == "bm25"
    json.dumps(rec)  # must be serialisable for the partial file


def _rec(mode, faith, *, answered=True, grounded=True, invalid=0, latency=1000.0):
    return {
        "mode": mode,
        "answered": answered,
        "grounded": grounded,
        "invalid_citations": invalid,
        "retrieval_ms": 0.0,
        "generation_ms": latency,
        "faithfulness": faith,
        "answer_relevancy": 0.5,
        "context_precision": 1.0,
        "context_recall": None,
    }


def test_summarize_counts_failures_and_citation_validity():
    records = [
        _rec("dense", 1.0, latency=1000),
        _rec("dense", None, latency=3000),
        _rec("dense", 0.5, grounded=False, latency=2000),
        _rec("dense", 0.0, answered=False, grounded=False, latency=9000),
        _rec("hybrid", 1.0, invalid=1),
    ]
    dense, hybrid = summarize(records, ["dense", "bm25", "hybrid"])
    assert dense["mode"] == "dense" and dense["n"] == 4
    assert dense["faithfulness"] == pytest.approx(0.5) and dense["faithfulness_failed"] == 1
    assert dense["context_recall"] is None and dense["context_recall_failed"] == 4
    assert dense["answered"] == 3 and dense["citation_validity"] == pytest.approx(2 / 3)
    assert dense["median_latency_s"] == pytest.approx(2.5)
    assert hybrid["citation_validity"] == 0.0


def test_format_table_shows_failures():
    table = format_table(summarize([_rec("dense", None), _rec("dense", 0.8)], ["dense"]))
    lines = table.splitlines()
    assert lines[0].startswith("| Mode | n | faithfulness | answer_relevancy")
    assert lines[1] == "|" + "---|" * 11
    assert "| Page hit (retrieved) | Page hit (cited) |" in lines[0]
    assert lines[2].endswith("| n/a (2 not recorded) | n/a (2 not recorded) | 1.0 |")
    assert lines[2].startswith("| dense | 2 | 0.800 (1 failed) | 0.500 | 1.000 | n/a (2 failed)")
    assert "Failed (NaN) metric computations: 3 of 8" in table


def test_estimate_counts_calls():
    assert sum(llm_calls_per_question(k=4).values()) == 11
    est = estimate(15, ["dense", "bm25", "hybrid"], k=4, done=5, seconds_per_call=20)
    assert est["runs"] == 40 and est["calls"] == 440 and est["seconds"] == 8800


def test_partial_file_round_trip_ignores_truncated_line(tmp_path):
    path = tmp_path / "out" / "partial.jsonl"
    append_record(path, {"mode": "dense", "id": "q1"})
    with path.open("a", encoding="utf-8") as f:
        f.write('{"mode": "bm25", "id"')  # crash mid-write
    assert load_records(path) == [{"mode": "dense", "id": "q1"}]
    assert load_records(tmp_path / "missing.jsonl") == []


def test_dry_run_counts_resumed_records(tmp_path, monkeypatch, capsys):
    eval_path = write_jsonl(tmp_path / "q.jsonl", [q("q1"), q("q2"), q("q3")])
    dev_path = write_jsonl(tmp_path / "d.jsonl", [q("d1", question="Dev?")])
    results = tmp_path / "results"
    append_record(results / "ragas_partial.jsonl", {"mode": "dense", "id": "q1"})
    append_record(results / "ragas_partial.jsonl", {"mode": "dense", "id": "gone"})
    monkeypatch.setenv("EVAL_QUESTIONS_PATH", str(eval_path))
    monkeypatch.setenv("EVAL_DEV_PATH", str(dev_path))
    monkeypatch.setenv("RESULTS_DIR", str(results))
    monkeypatch.setenv("RETRIEVER_K", "4")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "ollama")

    main(["--dry-run", "--modes", "dense,bm25"])
    out = capsys.readouterr().out
    assert "6 runs (dense, bm25), 1 already done, 5 to go" in out
    assert "Total LLM calls: 55" in out
    assert "WARNING" not in out
    assert not (results / "ragas_results.csv").exists()

    main(["--dry-run", "--split", "dev"])
    assert "3 runs (dense, bm25, hybrid), 0 already done" in capsys.readouterr().out


def test_dry_run_warns_for_hosted_provider(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EVAL_QUESTIONS_PATH", str(write_jsonl(tmp_path / "q.jsonl", [q()])))
    monkeypatch.setenv("EVAL_DEV_PATH", str(tmp_path / "none.jsonl"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "r"))
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    main(["--dry-run"])
    assert "WARNING: a hosted provider" in capsys.readouterr().out


def test_unknown_mode_is_rejected():
    with pytest.raises(SystemExit):
        main(["--dry-run", "--modes", "dense,sparse"])


def test_metric_names_match_ragas():
    from src.eval.run_ragas import make_metrics

    assert tuple(m.name for m in make_metrics()) == METRICS


def test_page_hit_needs_exact_file_and_page():
    question = EvalQuestion(**q("q1"))  # a.pdf p.3
    hit = Source(ref=1, file="a.pdf", page=3, chunk_id="a.pdf:3:0")
    other_page = Source(ref=2, file="a.pdf", page=4, chunk_id="a.pdf:4:0")
    other_file = Source(ref=3, file="b.pdf", page=3, chunk_id="b.pdf:3:0")
    assert page_hit(question, [other_page, hit])
    assert not page_hit(question, [other_page, other_file])
    assert not page_hit(question, [])


def test_build_record_page_hits():
    question = EvalQuestion(**q("q1"))
    hit = Source(ref=1, file="a.pdf", page=3, chunk_id="a.pdf:3:0")
    miss = Source(ref=2, file="a.pdf", page=9, chunk_id="a.pdf:9:0")
    rec = build_record(question, "dense", answer(sources=[miss], retrieved=[miss, hit]), {})
    assert rec["retrieval_hit"] is True and rec["citation_hit"] is False
    assert rec["retrieved_pages"] == "a.pdf p.9; a.pdf p.3"


def test_summarize_page_hits_skip_old_records():
    new = [
        _rec("bm25", 1.0) | {"retrieval_hit": h, "citation_hit": c}
        for h, c in [(True, True), (True, False), (False, False)]
    ]
    old = _rec("bm25", 1.0)  # written before page hits existed
    (row,) = summarize([*new, old], ["bm25"])
    assert row["retrieval_hit"] == pytest.approx(2 / 3) and row["retrieval_hit_missing"] == 1
    assert row["citation_hit"] == pytest.approx(1 / 3) and row["citation_hit_missing"] == 1
    assert "0.667 (1 not recorded) | 0.333 (1 not recorded)" in format_table([row])


def test_write_csv_handles_records_with_different_fields(tmp_path):
    path = tmp_path / "out.csv"
    write_csv([{"id": "a", "x": 1}, {"id": "b", "x": 2, "retrieval_hit": True}], path)
    assert path.read_text("utf-8").splitlines() == ["id,x,retrieval_hit", "a,1,", "b,2,True"]
