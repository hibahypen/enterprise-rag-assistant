# Library API notes

Checked against the installed packages (source in `.venv/Lib/site-packages`), not against
memory or blog posts. Update this file when a pinned version changes.

## Versions

langchain 1.5.2, langchain-core 1.8.5, langchain-community 0.4.2, langchain-classic 1.1.0,
langchain-text-splitters 1.2.0, langchain-ollama 1.2.0, faiss-cpu 1.16.0, rank-bm25 0.2.2,
ragas 0.4.4 (with instructor 1.18.0, openai 3.61.0, langchain-openai 1.8.5).

## Provider factories (`langchain/chat_models/base.py`, `langchain/embeddings/base.py`)

- `init_chat_model(model, *, model_provider=None, **kwargs)`: kwargs go to the provider class.
  Pass `model_provider` explicitly: Ollama tags contain `:` (e.g. `granite4.1:3b`).
- `init_embeddings(model, *, provider=None, **kwargs)`.
- Unknown provider -> `ValueError`; missing integration package -> `ImportError`.
- `"ollama"` maps to `langchain_ollama.ChatOllama` / `OllamaEmbeddings`.
- `ChatOllama` fields used: `model`, `base_url`, `temperature`, `seed`, `num_ctx`,
  `reasoning` (bool | str | None). `OllamaEmbeddings`: `model`, `base_url`.

## Retrieval

- `langchain_classic.retrievers.EnsembleRetriever(retrievers=[...], weights=[...], c=60,
  id_key=None)`: weighted reciprocal rank fusion. `id_key` dedups by a metadata key instead
  of page content.
  It returns the whole fused union (no `k`), sorted by score; ties keep first-appearance
  order, so the first retriever wins ties. We truncate with `TopKRetriever`.
- `langchain_community.retrievers.BM25Retriever.from_documents(documents, *, bm25_params=None,
  preprocess_func=default_preprocessing_func, **kwargs)`; field `k: int = 4`.
  The default preprocessing is `text.split()` (case-sensitive, punctuation kept), so we pass
  our own tokenizer. `rank_bm25.get_top_n` always returns `n` docs, even with zero score.
- `langchain_community.vectorstores.FAISS`:
  - `save_local(folder_path, index_name="index")`
  - `load_local(folder_path, embeddings, index_name="index", *,
    allow_dangerous_deserialization=False, ...)`: the docstore is pickled, so only load
    indexes we built ourselves.

## Loading and splitting

- `langchain_community.document_loaders.PyPDFLoader(file_path, mode="page")`: one Document per
  page with `page` 0-based and `page_label`. We store `page` 1-based (physical PDF page).
- `TextLoader(file_path, encoding=None, autodetect_encoding=False)`.
- `RecursiveCharacterTextSplitter(chunk_size, chunk_overlap, add_start_index=False, ...)`.
- `FAISS.from_embeddings(text_embeddings, embedding, metadatas=None, ids=None)`: takes
  precomputed vectors, so embedding can be batched by our code.
- `langchain_community` 0.4.2 emits a `DeprecationWarning` on import ("being sunset"). It is
  still the documented home of FAISS, BM25Retriever and PyPDFLoader for our pinned versions.

## Test fakes (`langchain_core`)

- `langchain_core.embeddings.fake.DeterministicFakeEmbedding(size=...)`: hash-based, stable.
- `langchain_core.language_models.fake_chat_models.FakeListChatModel(responses=[...])`,
  `GenericFakeChatModel`, `ParrotFakeChatModel`.

## RAGAS 0.4.4

- Samples: `ragas.SingleTurnSample(user_input, retrieved_contexts, response, reference)`,
  dataset `ragas.EvaluationDataset(samples=[...])`.
- `ragas.evaluate(dataset, metrics, llm, embeddings, run_config, raise_exceptions, ...)` still
  works but emits a `DeprecationWarning` (replacement: `@experiment`).
- Two metric families:
  - Legacy: `ragas.metrics.Faithfulness`, `AnswerRelevancy`/`ResponseRelevancy`,
    `ContextPrecision`/`LLMContextPrecisionWithReference`, `ContextRecall`/`LLMContextRecall`.
    Importing them from `ragas.metrics` is deprecated (removal planned for v1.0). They work
    with `evaluate()` and accept LangChain models through a wrapper.
  - New: `ragas.metrics.collections.*` (e.g. `Faithfulness(llm=...)`, `await metric.ascore(...)`).
    These require an instructor-based LLM from `ragas.llms.base.llm_factory(model,
    provider="openai", client=...)` and reject legacy wrappers.
- Decision deferred to step 5: pick one family after a smoke test against Ollama.
