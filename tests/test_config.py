from pathlib import Path

import pytest
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.rag.config import ConfigError, Settings, get_embeddings, get_llm, load_settings


def test_defaults_when_env_empty():
    s = load_settings({})
    assert s == Settings()
    assert s.llm_provider == "ollama"
    assert s.embeddings_model == "nomic-embed-text"
    assert s.index_dir == Path("data/index")


def test_env_overrides_and_casts():
    s = load_settings(
        {
            "LLM_PROVIDER": "openai",
            "LLM_MODEL": "some-model",
            "LLM_TEMPERATURE": "0.2",
            "CHUNK_SIZE": "500",
            "CHUNK_OVERLAP": "50",
            "RETRIEVER_K": "6",
            "INDEX_DIR": "tmp/idx",
        }
    )
    assert s.llm_provider == "openai"
    assert s.llm_temperature == 0.2
    assert s.chunk_size == 500
    assert s.retriever_k == 6
    assert s.index_dir == Path("tmp/idx")


@pytest.mark.parametrize(
    "env",
    [
        {"CHUNK_SIZE": "abc"},
        {"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "100"},
        {"RETRIEVER_K": "0"},
        {"LLM_NUM_CTX": "0"},
        {"EMBED_BATCH_SIZE": "0"},
        {"DENSE_WEIGHT": "0", "BM25_WEIGHT": "0"},
        {"BM25_WEIGHT": "-1"},
    ],
)
def test_invalid_values_raise(env):
    with pytest.raises(ConfigError):
        load_settings(env)


def test_blank_env_value_uses_default_but_blank_setting_is_rejected():
    assert load_settings({"LLM_MODEL": " "}).llm_model == Settings().llm_model
    with pytest.raises(ConfigError):
        Settings(llm_model=" ")


def test_ollama_factories_do_not_call_server():
    s = load_settings({"OLLAMA_BASE_URL": "http://example:11434"})
    llm = get_llm(s)
    emb = get_embeddings(s)
    assert isinstance(llm, ChatOllama)
    assert llm.model == "granite4.1:3b"
    assert llm.base_url == "http://example:11434"
    assert llm.seed == 42
    assert llm.num_ctx == 4096
    assert isinstance(emb, OllamaEmbeddings)
    assert emb.model == "nomic-embed-text"


def test_unknown_provider_raises_config_error():
    s = load_settings({"LLM_PROVIDER": "nope", "EMBEDDINGS_PROVIDER": "nope"})
    with pytest.raises(ConfigError):
        get_llm(s)
    with pytest.raises(ConfigError):
        get_embeddings(s)


@pytest.mark.parametrize(
    ("raw", "expected"), [("true", True), ("1", True), ("False", False), ("no", False)]
)
def test_strict_citations_parses_booleans(raw, expected):
    assert load_settings({"STRICT_CITATIONS": raw}).strict_citations is expected
    assert load_settings({}).strict_citations is False


def test_strict_citations_rejects_garbage():
    with pytest.raises(ConfigError):
        load_settings({"STRICT_CITATIONS": "maybe"})


def test_keep_alive_reaches_both_ollama_models():
    s = load_settings({"OLLAMA_KEEP_ALIVE": "1800"})
    assert s.keep_alive() == 1800
    assert get_llm(s).keep_alive == 1800 and get_embeddings(s).keep_alive == 1800
    default = load_settings({})
    assert default.keep_alive() is None and get_llm(default).keep_alive is None


def test_keep_alive_must_be_seconds():
    with pytest.raises(ConfigError, match="OLLAMA_KEEP_ALIVE"):
        load_settings({"OLLAMA_KEEP_ALIVE": "30m"})


def test_overrides_are_passed_to_the_model():
    llm = get_llm(Settings(), num_predict=1, client_kwargs={"timeout": 5})
    assert llm.num_predict == 1 and llm.client_kwargs == {"timeout": 5}
