from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from src.rag.embed_cache import CachedQueryEmbeddings


class Counting(Embeddings):
    def __init__(self) -> None:
        self.inner = DeterministicFakeEmbedding(size=8)
        self.queries: list[str] = []
        self.documents = 0

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self.inner.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents += len(texts)
        return self.inner.embed_documents(texts)


def test_repeated_query_is_not_re_embedded():
    inner = Counting()
    cache = CachedQueryEmbeddings(inner, maxsize=4)
    first = cache.embed_query("same question")
    second = cache.embed_query("same question")
    assert first == second and inner.queries == ["same question"]
    assert (cache.hits, cache.misses, cache.size) == (1, 1, 1)
    second.append(99.0)  # callers cannot corrupt the cached vector
    assert cache.embed_query("same question") == first


def test_cache_is_bounded_and_least_recently_used_goes_first():
    inner = Counting()
    cache = CachedQueryEmbeddings(inner, maxsize=2)
    for q in ["a", "b", "a", "c", "b"]:  # "b" was evicted by "c"
        cache.embed_query(q)
    assert inner.queries == ["a", "b", "c", "b"]
    assert cache.size == 2


def test_zero_size_disables_cache():
    inner = Counting()
    cache = CachedQueryEmbeddings(inner, maxsize=0)
    cache.embed_query("x")
    cache.embed_query("x")
    assert inner.queries == ["x", "x"] and cache.size == 0


def test_documents_pass_through_and_empty_cache_is_truthy():
    inner = Counting()
    cache = CachedQueryEmbeddings(inner)
    assert cache  # `embeddings or default` must keep an empty cache
    assert len(cache.embed_documents(["a", "b"])) == 2 and inner.documents == 2
    assert cache.size == 0
