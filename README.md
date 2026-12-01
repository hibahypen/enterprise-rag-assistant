# Enterprise RAG Assistant

Question answering over a fixed set of documents, with answers restricted to the retrieved
text and cited by file and page. Retrieval is hybrid: dense vectors (FAISS) and keyword
search (BM25), fused with reciprocal rank fusion. Everything runs locally with Ollama.

The corpus is three public NIST publications (AI RMF 1.0, CSF 2.0, SP 800-63B-4); see
[data/raw/SOURCES.md](data/raw/SOURCES.md).

## Problem and approach

Policy and standards documents are long, and answers to specific questions ("how long must
a password be?") sit on one page among hundreds. A plain LLM answers from memory and cannot
say where an answer comes from. This project:

1. Splits the PDFs into overlapping chunks, keeping the file name and page of each chunk.
2. Retrieves chunks for a question with dense search, BM25, or both fused (hybrid).
3. Gives the model numbered chunks tagged `[file p.N]` and asks it to answer only from them,
   citing chunk numbers. The prompt tells the model that chunk text and the question are
   data, not instructions.
4. Checks every citation in the answer against the retrieved chunks. Citations to chunks that
   were not retrieved are removed and reported. An answer with no valid citation is flagged
   `grounded: false`, or replaced by "cannot be determined from the documents" when
   `STRICT_CITATIONS=true`.
5. Compares the three retrieval modes with RAGAS and with page-hit rates.

`page` is always the physical PDF page, 1-based, not the number printed on the page
(details in [docs/api-notes.md](docs/api-notes.md)).

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (python -m src.rag.ingest)"]
        PDF[PDFs in data/raw] --> Split[Page loader + text splitter]
        Split --> Embed[nomic-embed-text via Ollama]
        Embed --> FAISS[(FAISS index)]
        Split --> Chunks[(chunks.jsonl)]
    end

    subgraph Query["Query (POST /ask)"]
        Q[Question] --> Dense[Dense retriever]
        Q --> BM25[BM25 retriever]
        FAISS --> Dense
        Chunks --> BM25
        Dense --> RRF[Reciprocal rank fusion, top k]
        BM25 --> RRF
        RRF --> Prompt[Numbered context blocks + rules]
        Prompt --> LLM[granite4.1:3b via Ollama]
        LLM --> Check[Citation check]
        Check --> Out[answer, sources, grounded, latency]
    end

    subgraph Eval["Evaluation (python -m src.eval.run_ragas)"]
        QS[data/eval/questions.jsonl] --> Query
        Out --> RAGAS[RAGAS metrics, judge granite4.1:3b]
        RAGAS --> Res[results/ragas_results.md + .csv]
    end
```

In `dense` and `bm25` modes only that retriever is used; `hybrid` fuses both.

## Setup

Tested on Windows 11 with Python 3.13.4 and Ollama 0.40.19, on a laptop with 8 GB RAM and
a 4 GB GPU.

1. Install [Ollama](https://ollama.com) and pull the two models:

   ```
   ollama pull granite4.1:3b
   ollama pull nomic-embed-text
   ```

2. Create a virtual environment and install the pinned dependencies (Python 3.11 or newer):

   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # Linux / macOS
   pip install -r requirements.txt
   ```

3. Optional: copy `.env.example` to `.env` to change settings. The defaults in
   `src/rag/config.py` match `.env.example`, so the project runs without a `.env`.

4. Build the index from the PDFs in `data/raw` (embeds every chunk with nomic-embed-text;
   writes `data/index/`, which is not committed):

   ```
   python -m src.rag.ingest
   ```

5. Start the API. It listens on `127.0.0.1:8000` by default (`API_HOST`, `API_PORT`):

   ```
   python -m src.api.main
   ```

   `uvicorn src.api.main:app` also works.

**There is no authentication.** Anyone who can reach the port can query the documents and
use the local model. Keep `API_HOST=127.0.0.1` unless the network is trusted.

## Usage

Interactive documentation: http://127.0.0.1:8000/docs

```
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How long must a password be when it is the only authentication factor?"}'
```

In Windows PowerShell:

```
$body = @{ question = "How long must a password be when it is the only authentication factor?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body $body
```

Response from a real run (hybrid mode, granite4.1:3b):

```json
{
  "answer": "[3] Verifiers and CSPs SHALL require passwords that are used as a single-factor authentication mechanism to be a minimum of 15 characters in length.",
  "sources": [{"ref": 3, "file": "NIST.SP.800-63B-4.pdf", "page": 25, "chunk_id": "NIST.SP.800-63B-4.pdf:25:0"}],
  "grounded": true,
  "latency_ms": {"retrieval": 2159.5, "generation": 4426.1},
  "mode": "hybrid"
}
```

Request body: `question` (1 to 1000 characters), `mode` (`dense`, `bm25` or `hybrid`, default
`hybrid`), `k` (chunks to retrieve, 1 to 10, default `RETRIEVER_K` = 4).

- `422`: invalid request (empty or too long question, unknown mode, `k` out of range).
- `503`: the index has not been built, or the model server is unreachable. The message says
  which; no file paths or stack traces are returned.
- `GET /health` reports whether the index exists, whether Ollama is reachable and whether
  both models are pulled (`status` is `ok` or `degraded`).

Requests are processed one at a time, because both models run on the same small machine.

### Streaming, warm-up and caching

`POST /ask/stream` takes the same body as `/ask` and answers with Server-Sent Events:
`token` events (`{"text": ...}`) while the model writes, then one `final` event with the
answer, `sources` (each with the retrieved passage in `text`), `grounded`, `mode` and
`latency_ms` (including `first_token`). On a failure after streaming has started, an
`error` event (`{"detail": ...}`) replaces `final`. Citations are checked on the complete
answer, so the final text can differ from the streamed tokens (invalid citations removed).
`POST /ask` is unchanged.

```
curl -N -X POST http://127.0.0.1:8000/ask/stream -H "Content-Type: application/json" \
  -d '{"question": "What are the four CSF Tiers?"}'
```

At startup the API loads the index and both Ollama models in a background thread
(`WARMUP=true`; one-token generation, client timeout `WARMUP_TIMEOUT_S`) and accepts
connections meanwhile. The log shows one
line with the result, for example `warm-up done in 18.2 s (index 0.2 s, embeddings 6.7 s,
llm 9.7 s)`; if Ollama is down it logs `warm-up failed ...` and the API keeps running.
`GET /health` reports the state in `warmup`.

Query embeddings are cached in memory (least recently used, `QUERY_CACHE_SIZE` entries,
default 256), so asking the same question again does not call the embedding model.

`OLLAMA_KEEP_ALIVE` (seconds; empty = Ollama's default of 5 minutes, `-1` = until Ollama
stops) is sent with this project's requests to keep the models loaded longer when idle. It
holds about 3 GB (granite4.1:3b 2.8 GB, nomic-embed-text 335 MB, mostly in GPU memory) for
that time. It is not set by default and its effect was not measured here.

Measured on the test machine, same three questions, models unloaded before each run:

| Question | Before: `/ask` total | After: `/ask/stream` first token | After: total |
|---|---|---|---|
| 1st after start | 18.9 s | 6.5 s | 7.1 s |
| 2nd | 4.3 s | 1.2 s | 2.2 s |
| 3rd | 2.2 s | 1.1 s | 2.2 s |

"After" was measured once the warm-up had finished (18.2 s after start). Timings vary
with free memory: on earlier runs with little free RAM, a cold first question took over 50 s.

## Interface

A small Streamlit chat page that calls the API over HTTP. Install its extra dependency
(Streamlit 1.67.0, pinned in `requirements-ui.txt`):

```
pip install -r requirements-ui.txt
```

Start the API, then the interface, each in its own terminal, from the repository root:

```
python -m src.api.main
streamlit run ui/app.py
```

The page is at http://127.0.0.1:8501. `.streamlit/config.toml` binds it to 127.0.0.1,
turns off Streamlit's usage statistics, hides the developer toolbar options (including
Deploy) and sets a light theme with system sans-serif fonts. Like the API, it has no
authentication.

What the page shows (checked in a browser with the API running):

- A header with a one-line description, a note that the documents are in English, and a
  badge with the API state from `GET /health` ("API ready").
- Four example questions as buttons until the first question is asked.
- While answering, a status line ("Searching documents", then "Writing answer" with the
  elapsed seconds) and the answer text as it streams from `POST /ask/stream`.
- For each answer: a badge, the validated answer text, one expandable card per cited
  source (file, page and the retrieved passage), and a caption with the mode, the time to
  answer and the time to the first token. The badge is green "Grounded" when the answer
  cites retrieved passages and grey "Not found in the documents" when the answer is that
  it cannot be determined.
- In the sidebar: the retrieval mode (default `hybrid`), `k` (1 to 10, default 4), "Clear
  chat", and "Compare the three modes", enabled once a question has been asked.

Checked only against a mocked API in the tests, not in the browser: the amber "Not
verified: no valid citation" badge, the comparison of the three modes side by side (run
one mode after another), "Clear chat", and the error message when the API is down.

Answers and passages are shown with `st.text`, which does not render Markdown or HTML.
Passages keep the line breaks of the PDF text, so they read with uneven line lengths.

## Evaluation

```
python -m src.eval.run_ragas --dry-run    # LLM calls and time estimate, no model calls
python -m src.eval.run_ragas              # 15 questions x 3 modes
python -m src.eval.run_ragas --split dev  # separate 5-question set for tuning
```

Each scored question is appended to `results/ragas_partial.jsonl`, so an interrupted run
resumes where it stopped. Outputs: `results/ragas_results.csv` (one row per question and
mode) and `results/ragas_results.md` (the table below).

Metrics: RAGAS faithfulness, answer relevancy, context precision and context recall, with
granite4.1:3b as the judge and nomic-embed-text for answer relevancy. Two page-hit rates are
computed without any model: whether the reference file and page are among the retrieved
chunks, and whether the answer cites them. The questions and reference answers are in
`data/eval/questions.jsonl`; they were written for this project and each points to the page
that holds the answer.

## Results

15 questions per mode, from [results/ragas_results.md](results/ragas_results.md):

| Mode | Faithfulness | Answer relevancy | Context precision | Context recall | Answered | Citation validity | Page hit (retrieved) | Page hit (cited) | Median latency (s) |
|---|---|---|---|---|---|---|---|---|---|
| dense | 0.837 | 0.646 | 0.815 | 0.892 | 12/15 | 0.917 | 0.733 | 0.600 | 6.8 |
| bm25 | 0.707 | 0.632 | 0.867 | 0.833 | 11/15 | 0.909 | 0.667 | 0.400 | 4.3 |
| hybrid | 0.909 | 0.739 | 0.820 | 0.947 | 14/15 | 0.929 | 0.933 | 0.667 | 6.3 |

Failed (NaN) metric computations: 0 of 180.

Read this as a relative comparison of the three modes under the same small local judge, not
as absolute quality scores. On this set, hybrid retrieval is ahead on faithfulness, answer
relevancy, context recall, answered questions and both page-hit rates. BM25 has the highest
context precision and the lowest latency, but its answers cite the reference page least
often. Citation
validity is the share of answered questions that cite at least one retrieved chunk and no
chunk that was not retrieved. Latency is retrieval plus answer generation, without RAGAS
scoring.

## Docker

`Dockerfile` (python:3.13-slim, runtime dependencies from `requirements-api.txt`) and
`docker-compose.yml` run the API in a container. Ollama and the index stay on the host.

```
python -m src.rag.ingest        # build data/index on the host first
docker compose up --build
```

The compose file mounts `data/index` read-only, publishes the API on the host's
`127.0.0.1:8000` only, and points the container at Ollama on the host through
`DOCKER_OLLAMA_BASE_URL` (default `http://host.docker.internal:11434`). Stop a local
`python -m src.api.main` first: both use port 8000.

Checked on Windows 11 with Docker Desktop 4.61.0 (engine 29.2.1):

- the build takes about 2.5 minutes and gives a 574 MB image; `.dockerignore` only lets
  `requirements-api.txt` and `src/` into the build context (65 kB);
- the container reaches Ollama on the host through `host.docker.internal`, with Ollama
  listening on its default `127.0.0.1`, so no Ollama setting had to change; the warm-up
  log reads `warm-up done in 17.5 s` as with the local API;
- from the host, `GET /health` returns `ok`, `POST /ask` and `POST /ask/stream` answer with
  the same citations as the local API, and an invalid `k` returns 422.

The test published the container on host port 8001 (with a temporary override of
`ports`), because a local API was already using 8000. Not tested: Linux or macOS hosts. On
a Linux Docker engine, `host.docker.internal` maps to the host gateway, where an Ollama bound
to `127.0.0.1` may not be reachable.

## Tests

```
pytest -q
ruff check . && ruff format --check .
```

Tests use fake LLMs and fake embeddings only; they make no model or network calls.

## Limitations

- **Small judge.** granite4.1:3b both generates the answers and judges them in RAGAS. A 3B
  judge is lenient and noisy, and judging its own answers biases the scores. The numbers
  only support comparisons between modes on this setup.
- **Small evaluation set.** 15 questions over three documents. Differences of a few
  hundredths between modes are within noise. Reference answers and pages were written by
  hand for this project and each question has a single reference page, so a correct answer
  found on another page counts as a page miss.
- **Weak citations from a small model.** granite4.1:3b sometimes cites a chunk number that
  does not exist or cites the wrong page. The citation check removes citations to chunks
  that were not retrieved, but it cannot tell whether a retrieved chunk is the right one.
- **Prompt injection.** The prompt tells the model to treat retrieved text and the question
  as data and repeats the rules after the question. In one manual test this stopped an
  "ignore all previous instructions" question that had succeeded without the repetition.
  That is one test, not a guarantee; `STRICT_CITATIONS=true` adds a second line of defence
  by refusing answers without a valid citation.
- **8 GB machine.** Both models stay loaded together; the first embedding after an answer
  is slower, and the Ollama runner crashed several times under memory pressure during
  development. The evaluation retries and resumes; the API returns 503 when the model call
  fails.
- **Latency.** Several seconds per answer on this hardware (median 4.3 to 6.8 s in the
  evaluation, longer on a cold start), and requests are served one at a time.
- **No authentication** on the API.

## Next steps

- Evaluate with a larger judge model (or a hosted one, at a cost) and more questions,
  including unanswerable and adversarial ones.
- Allow several reference pages per question.
- Tune the dense/BM25 weights and `k` on the dev set only, then re-run the evaluation.
- Test the Docker setup on a Linux host.
- Add authentication and rate limiting before exposing the API beyond localhost.
- Store printed page labels next to physical pages for friendlier citations.

## License

The code is released under the MIT License; see [LICENSE](LICENSE). The NIST publications
in `data/raw/` are not covered by it: see [data/raw/SOURCES.md](data/raw/SOURCES.md) for
their source and usage terms.
