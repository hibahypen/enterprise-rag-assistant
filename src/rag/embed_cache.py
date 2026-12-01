"""Bounded in-memory cache for query embeddings, so a repeated question is not re-embedded."""

from __future__ import annotations

import threading
from collections import OrderedDict

from langchain_core.embeddings import Embeddings


class CachedQueryEmbeddings(Embeddings):
    """Wrap an Embeddings; cache `embed_query` results (LRU, at most `maxsize` entries).

    `embed_documents` is passed through unchanged: it is only used at ingestion.
    `maxsize=0` disables the cache.
    """

    def __init__(self, inner: Embeddings, maxsize: int = 256) -> None:
        self.inner = inner
        self.maxsize = maxsize
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            if text in self._cache:
                self._cache.move_to_end(text)
                self.hits += 1
                return list(self._cache[text])
        vector = self.inner.embed_query(text)
        with self._lock:
            self.misses += 1
            if self.maxsize > 0:
                self._cache[text] = list(vector)
                self._cache.move_to_end(text)
                while len(self._cache) > self.maxsize:
                    self._cache.popitem(last=False)
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents(texts)

    @property
    def size(self) -> int:
        # Not __len__: an empty cache would be falsy, and `embeddings or default` would
        # silently replace it.
        return len(self._cache)
